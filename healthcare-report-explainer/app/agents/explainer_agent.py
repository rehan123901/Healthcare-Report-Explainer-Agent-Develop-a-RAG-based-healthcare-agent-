"""Agent 1: RAG-based Healthcare Report Explainer Agent."""

from __future__ import annotations

import json
import re
from typing import Any

from app.config import settings
from app.models import (
    ExplainedFinding,
    ExplainerReport,
    FindingStatus,
    ParsedLabResult,
    ParsedReport,
    ReferenceChunk,
)
from app.rag.retriever import TrustedMedicalRAG


# Default adult reference bounds used when the uploaded report omits a reference range
DEFAULT_ADULT_BOUNDS: dict[str, tuple[float | None, float | None, str]] = {
    "White Blood Cell Count (WBC)": (4.5, 11.0, "4.5 - 11.0 x10^3/uL"),
    "Red Blood Cell Count (RBC)": (4.2, 5.9, "4.2 - 5.9 x10^6/uL"),
    "Hemoglobin (Hgb)": (12.0, 17.5, "12.0 - 17.5 g/dL"),
    "Hematocrit (Hct)": (36.0, 50.0, "36 - 50%"),
    "Mean Corpuscular Volume (MCV)": (80.0, 100.0, "80 - 100 fL"),
    "Platelet Count (PLT)": (150.0, 450.0, "150 - 450 x10^3/uL"),
    "Fasting Blood Glucose": (70.0, 99.0, "70 - 99 mg/dL"),
    "Hemoglobin A1c (HbA1c)": (None, 5.6, "< 5.7%"),
    "Serum Creatinine": (0.6, 1.3, "0.6 - 1.3 mg/dL"),
    "eGFR (Kidney Filtration)": (60.0, None, ">= 60 mL/min/1.73m2"),
    "Blood Urea Nitrogen (BUN)": (7.0, 20.0, "7 - 20 mg/dL"),
    "Serum Sodium (Na)": (136.0, 145.0, "136 - 145 mEq/L"),
    "Serum Potassium (K)": (3.5, 5.0, "3.5 - 5.0 mEq/L"),
    "Serum Calcium (Ca)": (8.5, 10.2, "8.5 - 10.2 mg/dL"),
    "ALT (Liver Enzyme)": (7.0, 55.0, "7 - 55 U/L"),
    "AST (Liver Enzyme)": (8.0, 48.0, "8 - 48 U/L"),
    "Alkaline Phosphatase (ALP)": (40.0, 129.0, "40 - 129 U/L"),
    "Total Bilirubin": (0.1, 1.2, "0.1 - 1.2 mg/dL"),
    "Serum Albumin": (3.5, 5.0, "3.5 - 5.0 g/dL"),
    "Total Cholesterol": (None, 199.9, "< 200 mg/dL"),
    "LDL Cholesterol": (None, 99.9, "< 100 mg/dL (Optimal)"),
    "HDL Cholesterol": (40.0, None, ">= 40 mg/dL (Male) / >= 50 mg/dL (Female)"),
    "Triglycerides": (None, 149.9, "< 150 mg/dL"),
    "Cardiac Troponin": (None, 0.04, "< 0.04 ng/mL (conventional)"),
    "BNP / NT-proBNP": (None, 100.0, "< 100 pg/mL (BNP)"),
    "High-Sensitivity CRP (hs-CRP)": (None, 3.0, "< 3.0 mg/L"),
    "Thyroid-Stimulating Hormone (TSH)": (0.4, 4.5, "0.4 - 4.5 mIU/L"),
    "Free T4 (Free Thyroxine)": (0.8, 1.8, "0.8 - 1.8 ng/dL"),
    "Vitamin D (25-OH)": (30.0, 100.0, "30 - 100 ng/mL"),
    "Vitamin B12": (200.0, 900.0, "200 - 900 pg/mL"),
    "Ferritin": (30.0, 300.0, "30 - 300 ng/mL"),
    "Serum Iron": (60.0, 170.0, "60 - 170 ug/dL"),
    "Urinalysis: Albumin-to-Creatinine Ratio (uACR)": (None, 29.9, "< 30 mg/g"),
}


def _extract_field(content: str, label: str) -> str:
    """Extract a named field from a trusted reference markdown chunk."""
    pattern = rf"^{re.escape(label)}:\s*(.+?)(?=\n[A-Z][A-Za-z0-9 /&()-]+:|\Z)"
    m = re.search(pattern, content, re.MULTILINE | re.DOTALL)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return ""


def _normalize_count_unit(value: float, unit: str, canonical: str) -> float:
    """Handle raw cell counts reported in /uL (e.g. 180000 /uL vs 180 x10^3/uL)."""
    u = unit.lower()
    if canonical in ("Platelet Count (PLT)", "White Blood Cell Count (WBC)"):
        if ("10^3" not in u and "k/" not in u and "k/ul" not in u and "thousand" not in u) and value > 1000:
            return value / 1000.0
    return value


def classify_lab_status(lab: ParsedLabResult) -> FindingStatus:
    """Determine clinical status of a lab result from bounds, unit context, and flags."""
    flag = lab.lab_flag.upper()
    if "CRITICAL" in flag or "PANIC" in flag or flag in ("HH", "LL"):
        if "LOW" in flag or flag == "LL":
            return FindingStatus.CRITICAL_LOW
        return FindingStatus.CRITICAL_HIGH

    # Qualitative tests (e.g., Urinalysis Positive/Negative)
    if lab.value is None:
        val_l = lab.value_text.lower()
        if any(w in val_l for w in ("positive", "reactive", "detected", "small", "moderate", "large", "abnormal", "present")):
            if "non-reactive" in val_l or "not detected" in val_l:
                return FindingStatus.NORMAL
            return FindingStatus.ABNORMAL_QUALITATIVE
        if any(w in val_l for w in ("negative", "normal", "absent")):
            return FindingStatus.NORMAL
        if "trace" in val_l:
            return FindingStatus.BORDERLINE
        return FindingStatus.INDETERMINATE

    val = _normalize_count_unit(lab.value, lab.unit, lab.canonical_name)

    # Check specific borderline ranges first for key preventive markers
    cname = lab.canonical_name
    if cname == "Fasting Blood Glucose" and 100.0 <= val <= 125.0:
        return FindingStatus.BORDERLINE
    if cname == "Hemoglobin A1c (HbA1c)" and 5.7 <= val <= 6.4:
        return FindingStatus.BORDERLINE
    if cname == "Total Cholesterol" and 200.0 <= val <= 239.0:
        return FindingStatus.BORDERLINE
    if cname == "LDL Cholesterol" and 100.0 <= val <= 159.0:
        return FindingStatus.BORDERLINE
    if cname == "Triglycerides" and 150.0 <= val <= 199.0:
        return FindingStatus.BORDERLINE
    if cname == "Vitamin D (25-OH)" and 20.0 <= val < 30.0:
        return FindingStatus.BORDERLINE

    # Critical numeric check before standard bounds
    if cname == "Serum Potassium (K)":
        if val >= 6.0:
            return FindingStatus.CRITICAL_HIGH
        if val <= 2.5:
            return FindingStatus.CRITICAL_LOW
    elif cname == "Serum Sodium (Na)":
        if val >= 155.0:
            return FindingStatus.CRITICAL_HIGH
        if val < 125.0:
            return FindingStatus.CRITICAL_LOW
    elif cname == "Fasting Blood Glucose":
        if val >= 400.0:
            return FindingStatus.CRITICAL_HIGH
        if val < 54.0:
            return FindingStatus.CRITICAL_LOW
    elif cname == "Hemoglobin (Hgb)" and val < 7.0:
        return FindingStatus.CRITICAL_LOW
    elif cname == "Platelet Count (PLT)":
        if val < 20.0:
            return FindingStatus.CRITICAL_LOW
        if val > 1000.0:
            return FindingStatus.CRITICAL_HIGH
    elif cname == "Cardiac Troponin":
        unit_l = lab.unit.lower()
        ref_high = lab.reference_high
        if ref_high is not None and val > ref_high:
            return FindingStatus.CRITICAL_HIGH
        if "ng/l" in unit_l or "pg/ml" in unit_l:
            if val > 22.0:
                return FindingStatus.CRITICAL_HIGH
        elif val > 0.04:
            return FindingStatus.CRITICAL_HIGH

    # Compare against report-provided reference bounds, or fallback defaults
    low = lab.reference_low
    high = lab.reference_high
    if low is None and high is None and cname in DEFAULT_ADULT_BOUNDS:
        low, high, _ = DEFAULT_ADULT_BOUNDS[cname]
    else:
        if low is not None:
            low = _normalize_count_unit(low, lab.unit, cname)
        if high is not None:
            high = _normalize_count_unit(high, lab.unit, cname)

    # Handle `< 0.04` when value_text is `< 0.04` (meaning below threshold = normal)
    if lab.value_text.startswith("<") and high is not None and val <= high:
        return FindingStatus.NORMAL
    if lab.value_text.startswith(">") and low is not None and val >= low:
        return FindingStatus.NORMAL

    if low is not None and val < low:
        return FindingStatus.ABNORMAL_LOW
    if high is not None and val > high:
        return FindingStatus.ABNORMAL_HIGH

    if flag in ("H", "HIGH"):
        return FindingStatus.ABNORMAL_HIGH
    if flag in ("L", "LOW"):
        return FindingStatus.ABNORMAL_LOW
    if flag == "BORDERLINE":
        return FindingStatus.BORDERLINE
    if flag == "ABNORMAL":
        return FindingStatus.ABNORMAL_HIGH

    if low is not None or high is not None:
        return FindingStatus.NORMAL
    return FindingStatus.INDETERMINATE


class ReportExplainerAgent:
    """Agent 1: Analyzes uploaded report contents and explains them using trusted RAG sources."""

    def __init__(self, rag: TrustedMedicalRAG) -> None:
        self.rag = rag

    def _detect_report_type(self, report: ParsedReport) -> str:
        names = " ".join(lab.canonical_name.lower() for lab in report.lab_results)
        raw_l = report.raw_text.lower()
        parts: list[str] = []
        if any(k in names for k in ("hemoglobin (hgb)", "white blood cell", "platelet")):
            parts.append("Complete Blood Count (CBC)")
        if any(k in names for k in ("glucose", "creatinine", "potassium", "sodium", "alt", "ast")):
            parts.append("Metabolic / Organ Function Panel")
        if any(k in names for k in ("ldl", "hdl", "triglycerides", "cholesterol")):
            parts.append("Lipid Panel")
        if "troponin" in names or "bnp" in names:
            parts.append("Cardiac Biomarkers")
        if "tsh" in names or "free t4" in names:
            parts.append("Thyroid Panel")
        if "urinalysis" in names or "urinalysis" in raw_l:
            parts.append("Urinalysis")
        if report.narrative_findings or any(h in report.report_sections for h in ("IMPRESSION", "FINDINGS")):
            parts.append("Clinical / Imaging Report")
        return " + ".join(parts) if parts else "General Medical Report"

    def _explain_single_lab(self, lab: ParsedLabResult) -> ExplainedFinding:
        citations = self.rag.retrieve_for_biomarker(lab.canonical_name, lab.raw_name, top_k=2)
        primary_chunk = citations[0] if citations else None
        status = classify_lab_status(lab)

        ref_display = lab.reference_range_text
        if not ref_display:
            if lab.canonical_name in DEFAULT_ADULT_BOUNDS:
                ref_display = f"{DEFAULT_ADULT_BOUNDS[lab.canonical_name][2]} (general adult ref)"
            elif primary_chunk and primary_chunk.typical_range:
                ref_display = f"{primary_chunk.typical_range} (trusted ref)"
            else:
                ref_display = "Not specified in report"

        what_it_measures = (
            _extract_field(primary_chunk.content, "What It Measures")
            if primary_chunk
            else f"{lab.canonical_name} is a clinical laboratory measurement included in your report."
        )
        if not what_it_measures:
            what_it_measures = f"{lab.canonical_name} evaluates a specific aspect of organ, blood, or metabolic function."

        low_meaning = _extract_field(primary_chunk.content, "Low Result Meaning") if primary_chunk else ""
        high_meaning = (
            _extract_field(primary_chunk.content, "High Result Meaning")
            or _extract_field(primary_chunk.content, "High Creatinine / Low eGFR Meaning")
            or _extract_field(primary_chunk.content, "Abnormal Result Meaning")
            if primary_chunk
            else ""
        )
        abnormal_meaning = _extract_field(primary_chunk.content, "Abnormal Result Meaning") if primary_chunk else ""

        cite_tag = (
            f"[{primary_chunk.source_name} — {primary_chunk.section_title}]"
            if primary_chunk
            else "[General Clinical Reference]"
        )

        val_str = f"{lab.value_text} {lab.unit}".strip()
        considerations: list[str] = []

        if status == FindingStatus.NORMAL:
            meaning = (
                f"Your measured value ({val_str}) falls within the expected reference range ({ref_display}). "
                f"This suggests normal function for this marker at the time of testing. {cite_tag}"
            )
        elif status == FindingStatus.BORDERLINE:
            detail = high_meaning or abnormal_meaning or "Slightly outside optimal targets."
            meaning = (
                f"Your result ({val_str}) is in a borderline range relative to {ref_display}. "
                f"{detail} {cite_tag}"
            )
            considerations.append("Borderline values often respond well to targeted lifestyle steps or repeat monitoring.")
        elif status in (FindingStatus.ABNORMAL_LOW, FindingStatus.CRITICAL_LOW):
            detail = low_meaning or abnormal_meaning or "This result is below the reference range."
            prefix = "CRITICAL LOW: " if status == FindingStatus.CRITICAL_LOW else "Below reference range: "
            meaning = f"{prefix}Your result ({val_str}) is lower than {ref_display}. {detail} {cite_tag}"
            considerations.append("Lab interpretation depends on your medical history, medications, and hydration/nutrition.")
        elif status in (FindingStatus.ABNORMAL_HIGH, FindingStatus.CRITICAL_HIGH):
            detail = high_meaning or abnormal_meaning or "This result is above the reference range."
            prefix = "CRITICAL HIGH: " if status == FindingStatus.CRITICAL_HIGH else "Above reference range: "
            meaning = f"{prefix}Your result ({val_str}) is higher than {ref_display}. {detail} {cite_tag}"
            considerations.append("Single elevated readings are often interpreted alongside trends and related markers.")
        elif status == FindingStatus.ABNORMAL_QUALITATIVE:
            detail = abnormal_meaning or "A positive or reactive qualitative finding was noted."
            meaning = f"Abnormal qualitative result ({val_str}): {detail} {cite_tag}"
        else:
            meaning = (
                f"Recorded value is {val_str}. Compare with your laboratory's specific reference range "
                f"({ref_display}) with your ordering clinician. {cite_tag}"
            )

        return ExplainedFinding(
            name=lab.canonical_name,
            raw_name=lab.raw_name,
            measured_value=lab.value_text,
            unit=lab.unit,
            reference_range=ref_display,
            status=status,
            what_it_measures=what_it_measures,
            what_your_result_means=meaning,
            common_considerations=considerations,
            citations=citations,
        )

    def _explain_narrative(self, report: ParsedReport) -> list[dict[str, Any]]:
        explained: list[dict[str, Any]] = []
        if not report.narrative_findings:
            return explained

        rad_chunks = self.rag.retrieve("Radiology Imaging Red-Flag Terms", top_k=2)
        for nf in report.narrative_findings:
            if nf.negated:
                explanation = (
                    f"Your report explicitly notes the absence of '{nf.term}' (reassuring negative finding in context: \"{nf.sentence}\")."
                )
                status = "reassuring_negative"
            else:
                if nf.category == "imaging_critical":
                    explanation = (
                        f"'{nf.term}' is an acute critical clinical/imaging term documented in: \"{nf.sentence}\". "
                        "This finding typically requires immediate medical attention."
                    )
                    status = "critical_finding"
                elif nf.category == "imaging_urgent":
                    explanation = (
                        f"'{nf.term}' is a clinically significant finding documented in: \"{nf.sentence}\" "
                        "that warrants prompt physician review and possible follow-up testing or treatment."
                    )
                    status = "significant_finding"
                else:
                    explanation = (
                        f"'{nf.term}' is frequently an incidental or chronic finding documented in: \"{nf.sentence}\". "
                        "Discuss with your clinician at a routine visit to confirm clinical relevance."
                    )
                    status = "incidental_or_chronic"

            explained.append(
                {
                    "term": nf.term,
                    "category": nf.category,
                    "negated": nf.negated,
                    "status": status,
                    "source_sentence": nf.sentence,
                    "explanation": explanation,
                    "citations": [c.model_dump() for c in rad_chunks],
                }
            )
        return explained

    def _maybe_llm_polish(
        self,
        report: ParsedReport,
        explained_labs: list[ExplainedFinding],
        explained_narrative: list[dict[str, Any]],
        provider_override: str | None = None,
        api_key_override: str | None = None,
    ) -> tuple[str, list[str], str] | None:
        """Optionally enhance summary/takeaways using an LLM strictly grounded in RAG facts."""
        provider = (provider_override or settings.llm_provider).lower()
        if provider == "deterministic":
            return None

        openai_key = api_key_override if provider == "openai" else settings.openai_api_key
        anthropic_key = api_key_override if provider == "anthropic" else settings.anthropic_api_key
        if provider == "auto":
            if openai_key:
                provider = "openai"
            elif anthropic_key:
                provider = "anthropic"
            else:
                return None

        grounded_facts = {
            "report_type": self._detect_report_type(report),
            "labs": [
                {
                    "name": f.name,
                    "value": f"{f.measured_value} {f.unit}".strip(),
                    "reference_range": f.reference_range,
                    "status": f.status.value,
                    "rag_explanation": f.what_your_result_means,
                }
                for f in explained_labs
            ],
            "narrative_findings": [
                {"term": n["term"], "negated": n["negated"], "explanation": n["explanation"]}
                for n in explained_narrative
            ],
        }

        system_prompt = (
            "You are a careful Healthcare Report Explainer Agent. Summarize ONLY the provided lab results, "
            "narrative findings, and trusted RAG explanations in clear, compassionate plain English for a patient. "
            "Do NOT invent values, diagnoses, or reference ranges not present in the JSON. "
            "Respond strictly as JSON with keys: 'overall_summary' (2-4 sentences) and 'key_takeaways' (list of 3-5 short bullet strings)."
        )
        user_prompt = json.dumps(grounded_facts, indent=2)

        try:
            if provider == "openai" and openai_key:
                from openai import OpenAI

                client = OpenAI(api_key=openai_key)
                resp = client.chat.completions.create(
                    model=settings.openai_model,
                    temperature=0.1,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                data = json.loads(resp.choices[0].message.content or "{}")
                if data.get("overall_summary") and isinstance(data.get("key_takeaways"), list):
                    return str(data["overall_summary"]), [str(x) for x in data["key_takeaways"]], f"llm_rag_{provider}"

            if provider == "anthropic" and anthropic_key:
                from anthropic import Anthropic

                client = Anthropic(api_key=anthropic_key)
                resp = client.messages.create(
                    model=settings.anthropic_model,
                    max_tokens=600,
                    temperature=0.1,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                raw = "".join(block.text for block in resp.content if hasattr(block, "text"))
                json_match = re.search(r"\{.*\}", raw, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group(0))
                    if data.get("overall_summary") and isinstance(data.get("key_takeaways"), list):
                        return str(data["overall_summary"]), [str(x) for x in data["key_takeaways"]], f"llm_rag_{provider}"
        except Exception:
            return None

        return None

    def run(
        self,
        report: ParsedReport,
        provider_override: str | None = None,
        api_key_override: str | None = None,
    ) -> ExplainerReport:
        """Analyze parsed report and produce RAG-grounded explanations."""
        report_type = self._detect_report_type(report)
        explained_labs = [self._explain_single_lab(lab) for lab in report.lab_results]
        explained_narrative = self._explain_narrative(report)

        # Deduplicate all retrieved reference chunks for transparency
        seen_ids: set[str] = set()
        all_refs: list[ReferenceChunk] = []
        for item in explained_labs:
            for cite in item.citations:
                if cite.chunk_id not in seen_ids:
                    seen_ids.add(cite.chunk_id)
                    all_refs.append(cite)

        if not explained_labs and report.raw_text.strip():
            for cite in self.rag.retrieve(report.raw_text[:1000], top_k=3):
                if cite.chunk_id not in seen_ids:
                    seen_ids.add(cite.chunk_id)
                    all_refs.append(cite)

        abnormal_count = sum(
            1
            for f in explained_labs
            if f.status
            not in (FindingStatus.NORMAL, FindingStatus.INDETERMINATE)
        )
        normal_count = sum(1 for f in explained_labs if f.status == FindingStatus.NORMAL)
        active_narrative = [n for n in explained_narrative if not n["negated"]]

        # Default grounded deterministic summary
        summary_parts: list[str] = [f"This report covers {report_type}."]
        if explained_labs:
            summary_parts.append(
                f"We analyzed {len(explained_labs)} laboratory measurement(s): {normal_count} within reference range and {abnormal_count} flagged as borderline, abnormal, or critical."
            )
        if active_narrative:
            terms = ", ".join(n["term"] for n in active_narrative)
            summary_parts.append(f"Narrative clinical findings noted: {terms}.")
        elif explained_narrative:
            summary_parts.append("Mentioned imaging/clinical red-flag terms were explicitly negated (normal/absent).")
        if not explained_labs and not explained_narrative:
            summary_parts.append(
                "No standardized numeric lab rows were detected automatically; review the extracted text and consult your clinician for full interpretation."
            )

        takeaways: list[str] = []
        for f in explained_labs:
            if f.status != FindingStatus.NORMAL:
                takeaways.append(
                    f"{f.name}: {f.measured_value} {f.unit} ({f.status.value.replace('_', ' ')}; ref {f.reference_range})."
                )
        for n in active_narrative:
            takeaways.append(f"Narrative finding: {n['term']} — see explanation and doctor consultation panel.")
        if not takeaways and explained_labs:
            takeaways.append("All parsed laboratory markers appear within standard adult reference ranges.")

        synthesis_mode = "grounded_rag_deterministic"
        overall_summary = " ".join(summary_parts)

        llm_result = self._maybe_llm_polish(
            report,
            explained_labs,
            explained_narrative,
            provider_override=provider_override,
            api_key_override=api_key_override,
        )
        if llm_result:
            overall_summary, takeaways, synthesis_mode = llm_result

        return ExplainerReport(
            synthesis_mode=synthesis_mode,
            overall_summary=overall_summary,
            report_type_detected=report_type,
            explained_labs=explained_labs,
            explained_narrative_findings=explained_narrative,
            key_takeaways=takeaways[:6],
            retrieved_references=all_refs,
        )

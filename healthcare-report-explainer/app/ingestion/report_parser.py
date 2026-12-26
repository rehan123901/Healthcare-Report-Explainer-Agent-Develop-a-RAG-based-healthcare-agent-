"""Parses uploaded medical reports (PDF, TXT, CSV, JSON) into structured labs and clinical findings."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

from app.models import ClinicalNarrativeFinding, ParsedLabResult, ParsedReport


# Maps lowercase aliases -> Canonical biomarker name
BIOMARKER_ALIASES: dict[str, str] = {
    "wbc": "White Blood Cell Count (WBC)",
    "white blood cell": "White Blood Cell Count (WBC)",
    "white blood cells": "White Blood Cell Count (WBC)",
    "white blood cell count": "White Blood Cell Count (WBC)",
    "leukocytes": "White Blood Cell Count (WBC)",
    "leukocyte count": "White Blood Cell Count (WBC)",
    "rbc": "Red Blood Cell Count (RBC)",
    "red blood cell": "Red Blood Cell Count (RBC)",
    "red blood cells": "Red Blood Cell Count (RBC)",
    "red blood cell count": "Red Blood Cell Count (RBC)",
    "erythrocytes": "Red Blood Cell Count (RBC)",
    "hemoglobin": "Hemoglobin (Hgb)",
    "hgb": "Hemoglobin (Hgb)",
    "hb": "Hemoglobin (Hgb)",
    "hematocrit": "Hematocrit (Hct)",
    "hct": "Hematocrit (Hct)",
    "pcv": "Hematocrit (Hct)",
    "mcv": "Mean Corpuscular Volume (MCV)",
    "mean corpuscular volume": "Mean Corpuscular Volume (MCV)",
    "platelets": "Platelet Count (PLT)",
    "platelet count": "Platelet Count (PLT)",
    "plt": "Platelet Count (PLT)",
    "thrombocytes": "Platelet Count (PLT)",
    "glucose": "Fasting Blood Glucose",
    "fasting glucose": "Fasting Blood Glucose",
    "fasting blood glucose": "Fasting Blood Glucose",
    "blood sugar": "Fasting Blood Glucose",
    "serum glucose": "Fasting Blood Glucose",
    "hba1c": "Hemoglobin A1c (HbA1c)",
    "a1c": "Hemoglobin A1c (HbA1c)",
    "hemoglobin a1c": "Hemoglobin A1c (HbA1c)",
    "glycated hemoglobin": "Hemoglobin A1c (HbA1c)",
    "creatinine": "Serum Creatinine",
    "serum creatinine": "Serum Creatinine",
    "egfr": "eGFR (Kidney Filtration)",
    "estimated gfr": "eGFR (Kidney Filtration)",
    "gfr": "eGFR (Kidney Filtration)",
    "bun": "Blood Urea Nitrogen (BUN)",
    "blood urea nitrogen": "Blood Urea Nitrogen (BUN)",
    "urea nitrogen": "Blood Urea Nitrogen (BUN)",
    "sodium": "Serum Sodium (Na)",
    "na": "Serum Sodium (Na)",
    "serum sodium": "Serum Sodium (Na)",
    "potassium": "Serum Potassium (K)",
    "k": "Serum Potassium (K)",
    "serum potassium": "Serum Potassium (K)",
    "calcium": "Serum Calcium (Ca)",
    "ca": "Serum Calcium (Ca)",
    "serum calcium": "Serum Calcium (Ca)",
    "alt": "ALT (Liver Enzyme)",
    "sgpt": "ALT (Liver Enzyme)",
    "alt (sgpt)": "ALT (Liver Enzyme)",
    "alanine aminotransferase": "ALT (Liver Enzyme)",
    "ast": "AST (Liver Enzyme)",
    "sgot": "AST (Liver Enzyme)",
    "ast (sgot)": "AST (Liver Enzyme)",
    "aspartate aminotransferase": "AST (Liver Enzyme)",
    "alp": "Alkaline Phosphatase (ALP)",
    "alkaline phosphatase": "Alkaline Phosphatase (ALP)",
    "bilirubin": "Total Bilirubin",
    "total bilirubin": "Total Bilirubin",
    "albumin": "Serum Albumin",
    "serum albumin": "Serum Albumin",
    "total cholesterol": "Total Cholesterol",
    "cholesterol": "Total Cholesterol",
    "cholesterol, total": "Total Cholesterol",
    "ldl": "LDL Cholesterol",
    "ldl-c": "LDL Cholesterol",
    "ldl cholesterol": "LDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "hdl-c": "HDL Cholesterol",
    "hdl cholesterol": "HDL Cholesterol",
    "triglycerides": "Triglycerides",
    "tg": "Triglycerides",
    "troponin": "Cardiac Troponin",
    "troponin i": "Cardiac Troponin",
    "troponin t": "Cardiac Troponin",
    "hs-troponin": "Cardiac Troponin",
    "cardiac troponin": "Cardiac Troponin",
    "bnp": "BNP / NT-proBNP",
    "nt-probnp": "BNP / NT-proBNP",
    "crp": "High-Sensitivity CRP (hs-CRP)",
    "hs-crp": "High-Sensitivity CRP (hs-CRP)",
    "c-reactive protein": "High-Sensitivity CRP (hs-CRP)",
    "tsh": "Thyroid-Stimulating Hormone (TSH)",
    "thyroid stimulating hormone": "Thyroid-Stimulating Hormone (TSH)",
    "thyroid-stimulating hormone": "Thyroid-Stimulating Hormone (TSH)",
    "free t4": "Free T4 (Free Thyroxine)",
    "ft4": "Free T4 (Free Thyroxine)",
    "vitamin d": "Vitamin D (25-OH)",
    "25-oh vitamin d": "Vitamin D (25-OH)",
    "25-hydroxyvitamin d": "Vitamin D (25-OH)",
    "vitamin b12": "Vitamin B12",
    "b12": "Vitamin B12",
    "cobalamin": "Vitamin B12",
    "ferritin": "Ferritin",
    "serum ferritin": "Ferritin",
    "iron": "Serum Iron",
    "serum iron": "Serum Iron",
    "leukocyte esterase": "Urinalysis: Leukocyte Esterase",
    "nitrites": "Urinalysis: Nitrites",
    "urine protein": "Urinalysis: Urine Protein",
    "uacr": "Urinalysis: Albumin-to-Creatinine Ratio (uACR)",
    "microalbumin": "Urinalysis: Albumin-to-Creatinine Ratio (uACR)",
    "urine glucose": "Urinalysis: Urine Glucose",
    "urine ketones": "Urinalysis: Urine Ketones",
    "urine blood": "Urinalysis: Urine Blood",
}

# Clinical / radiology narrative patterns and urgency categorization
NARRATIVE_PATTERNS: list[tuple[str, str]] = [
    (r"\bpneumothorax\b", "imaging_critical"),
    (r"\bpulmonary embolism\b", "imaging_critical"),
    (r"\bintracranial hemorrhage\b|\bsubdural hematoma\b|\bsubarachnoid hemorrhage\b", "imaging_critical"),
    (r"\baortic dissection\b", "imaging_critical"),
    (r"\bpneumoperitoneum\b|\bfree (?:intraperitoneal )?air\b|\bbowel perforation\b", "imaging_critical"),
    (r"\bacute infarct\b|\bacute ischemia\b|\bacute stroke\b", "imaging_critical"),
    (r"\btension pneumothorax\b|\bcardiac tamponade\b", "imaging_critical"),
    (r"\bsuspicious (?:mass|lesion|nodule)\b|\bspiculated (?:pulmonary )?nodule\b|\bconcerning for malignancy\b|\bmetastatic\b", "imaging_urgent"),
    (r"\bdeep vein thrombosis\b|\bdvt\b", "imaging_urgent"),
    (r"\bpneumonia\b|\bpulmonary consolidation\b|\bconsolidation\b", "imaging_urgent"),
    (r"\bpleural effusion\b", "imaging_urgent"),
    (r"\bacute fracture\b|\bdisplaced fracture\b|\bfracture\b", "imaging_urgent"),
    (r"\bhydronephrosis\b|\bappendicitis\b|\bbowel obstruction\b", "imaging_urgent"),
    (r"\bdegenerative changes\b|\bmild spondylosis\b|\bsimple (?:renal|hepatic )?cyst\b|\bhepatic steatosis\b|\bfatty liver\b", "benign_incidental"),
]

NEGATION_PREFIXES = (
    "no ",
    "no acute ",
    "no evidence of ",
    "without ",
    "negative for ",
    "absent ",
    "absence of ",
    "rules out ",
    "ruled out ",
    "free of ",
    "unremarkable for ",
)

QUALITATIVE_WORDS = {
    "positive",
    "negative",
    "trace",
    "small",
    "moderate",
    "large",
    "reactive",
    "non-reactive",
    "nonreactive",
    "detected",
    "not detected",
    "normal",
    "abnormal",
    "present",
    "absent",
}

SECTION_HEADER_RE = re.compile(
    r"^\s*(IMPRESSION|FINDINGS|ASSESSMENT|CLINICAL NOTES?|SUMMARY|DIAGNOSIS|RECOMMENDATIONS?|INDICATION|HISTORY)\s*:?\s*$",
    re.IGNORECASE,
)


def normalize_test_name(raw_name: str) -> str:
    """Normalize a raw lab test name to a canonical biomarker label if recognized."""
    cleaned = re.sub(r"\s+", " ", raw_name).strip(" :-*\t")
    # Strip parenthetical alias if the outer name already matches, or try inside parens
    lower = cleaned.lower()
    if lower in BIOMARKER_ALIASES:
        return BIOMARKER_ALIASES[lower]

    # Try stripping trailing parentheticals e.g., "Hemoglobin (Hgb)" -> "hemoglobin"
    without_parens = re.sub(r"\s*\([^)]*\)\s*", " ", lower).strip()
    if without_parens in BIOMARKER_ALIASES:
        return BIOMARKER_ALIASES[without_parens]

    # Try matching inside parentheses e.g., "Thyroid Stimulating Hormone (TSH)"
    paren_matches = re.findall(r"\(([^)]+)\)", lower)
    for pm in paren_matches:
        pm_clean = pm.strip()
        if pm_clean in BIOMARKER_ALIASES:
            return BIOMARKER_ALIASES[pm_clean]

    # Substring check for longest alias match (only for descriptive multi-char aliases)
    for alias, canonical in sorted(BIOMARKER_ALIASES.items(), key=lambda x: -len(x[0])):
        if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", lower):
            return canonical

    return cleaned


def _parse_reference_bounds(ref_text: str) -> tuple[float | None, float | None]:
    """Extract numeric low and high bounds from strings like '12.0 - 15.5', '< 100', '>= 60'."""
    if not ref_text:
        return None, None
    clean = ref_text.replace(",", "")
    range_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(-?\d+(?:\.\d+)?)", clean, re.IGNORECASE)
    if range_match:
        return float(range_match.group(1)), float(range_match.group(2))

    upper_match = re.search(r"(?:<=|<|up to|below)\s*(-?\d+(?:\.\d+)?)", clean, re.IGNORECASE)
    if upper_match:
        return None, float(upper_match.group(1))

    lower_match = re.search(r"(?:>=|>|above)\s*(-?\d+(?:\.\d+)?)", clean, re.IGNORECASE)
    if lower_match:
        return float(lower_match.group(1)), None

    return None, None


def _extract_patient_context(text: str) -> dict[str, str]:
    context: dict[str, str] = {}
    patterns = {
        "patient_age": r"(?:Age|Age/Sex)\s*[:\-]\s*([0-9]{1,3}\s*(?:years?|yrs?|yo|y)?)",
        "patient_sex": r"(?:Sex|Gender)\s*[:\-]\s*(Male|Female|M|F|Other)\b",
        "report_date": r"(?:Report Date|Collection Date|Date)\s*[:\-]\s*([A-Za-z0-9,\-\/\s]{4,24})",
        "report_title": r"(?:Report Type|Panel|Study|Examination)\s*[:\-]\s*(.+)",
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if m:
            context[key] = m.group(1).strip().splitlines()[0][:80]
    return context


def _extract_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current_header: str | None = None
    for line in text.splitlines():
        header_match = SECTION_HEADER_RE.match(line)
        if header_match:
            current_header = header_match.group(1).upper()
            sections.setdefault(current_header, [])
            continue
        if current_header is not None:
            if line.strip() == "" and sections[current_header]:
                # Keep paragraphs together unless another major header starts
                sections[current_header].append("")
            else:
                sections[current_header].append(line.strip())
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def _is_negated(sentence: str, match_start: int) -> bool:
    """Check whether a matched clinical term is negated in its local clause (preserving comma lists)."""
    prefix = sentence[:match_start].lower()
    clause = re.split(r"[.;\n]|\bbut\b|\bhowever\b|\bexcept\b|\bwhereas\b", prefix)[-1]
    return any(neg in clause for neg in NEGATION_PREFIXES)


def _extract_narrative_findings(text: str) -> list[ClinicalNarrativeFinding]:
    """Scan clinical sentences for important radiology/clinical terms with negation awareness."""
    findings: list[ClinicalNarrativeFinding] = []
    seen: set[tuple[str, bool]] = set()
    # Split into sentences cleanly
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    for sentence in sentences:
        clean_sentence = sentence.strip()
        if len(clean_sentence) < 4:
            continue
        for pattern, category in NARRATIVE_PATTERNS:
            for m in re.finditer(pattern, clean_sentence, re.IGNORECASE):
                term = m.group(0).strip()
                negated = _is_negated(clean_sentence, m.start())
                key = (term.lower(), negated)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        ClinicalNarrativeFinding(
                            term=term,
                            category=category,
                            sentence=clean_sentence,
                            negated=negated,
                        )
                    )
    return findings


def _parse_lab_line(line: str) -> ParsedLabResult | None:
    """Attempt to parse a single line of a lab report into a ParsedLabResult."""
    stripped = line.strip()
    if not stripped or len(stripped) < 4:
        return None
    # Skip obvious metadata lines
    if re.match(r"^(patient|name|dob|age|sex|gender|date|physician|doctor|mrn|id|lab|address|phone|page)\b", stripped, re.IGNORECASE):
        return None

    # Pattern A: Name: Value [Unit] [(Ref: ...)] [Flag]
    # Or tabular with 2+ spaces: Name    Value    Unit    Ref    Flag
    colon_match = re.match(
        r"^(?P<name>[A-Za-z0-9 ,/\-\(\)\.]+?)\s*:\s*(?P<rest>.+)$",
        stripped,
    )
    tabular_parts = re.split(r"\s{2,}|\t+", stripped)

    raw_name = ""
    rest = ""
    if colon_match:
        raw_name = colon_match.group("name").strip()
        rest = colon_match.group("rest").strip()
    elif len(tabular_parts) >= 2:
        raw_name = tabular_parts[0].strip()
        rest = "  ".join(tabular_parts[1:]).strip()
    else:
        return None

    # Validate name isn't just a sentence or number
    if len(raw_name) > 55 or re.fullmatch(r"[\d\W]+", raw_name):
        return None

    # Extract value (numeric or qualitative) at start of `rest`
    num_match = re.match(
        r"^(?P<cmp><=|>=|<|>)?\s*(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<after>.*)$",
        rest,
    )
    qual_match = re.match(
        r"^(?P<qual>" + "|".join(sorted(QUALITATIVE_WORDS, key=len, reverse=True)) + r")\b(?P<after>.*)$",
        rest,
        re.IGNORECASE,
    )

    value: float | None = None
    value_text = ""
    after = ""

    if num_match:
        cmp_sym = num_match.group("cmp") or ""
        raw_num = num_match.group("num").replace(",", "")
        value = float(raw_num)
        value_text = f"{cmp_sym}{raw_num}".strip()
        after = num_match.group("after").strip()
    elif qual_match:
        value_text = qual_match.group("qual").strip().title()
        after = qual_match.group("after").strip()
    else:
        return None

    # Extract reference range in parentheses/brackets or after 'Ref:' / tabular column
    ref_text = ""
    flag = ""
    unit = ""

    # Check for explicit flag tokens at end
    flag_match = re.search(
        r"(?:\[|\()?\b(CRITICAL\s*HIGH|CRITICAL\s*LOW|CRITICAL|PANIC|HIGH|LOW|ABNORMAL|BORDERLINE|NORMAL|H|L|HH|LL)\b(?:\]|\))?\s*$",
        after,
        re.IGNORECASE,
    )
    if flag_match:
        flag = flag_match.group(1).upper()
        after = after[: flag_match.start()].strip()

    # Extract parenthesized or bracketed reference range
    ref_paren = re.search(
        r"[\(\[]\s*(?:Ref(?:erence)?(?:\s*Range)?\s*[:\-]?\s*|Normal\s*[:\-]?\s*|Optimal\s*[:\-]?\s*)?([^\)\]]+)[\)\]]",
        after,
        re.IGNORECASE,
    )
    if ref_paren:
        candidate = ref_paren.group(1).strip()
        if re.search(r"\d|negative|normal", candidate, re.IGNORECASE):
            ref_text = candidate
            after = (after[: ref_paren.start()] + " " + after[ref_paren.end() :]).strip()

    # Check if remaining `after` has unit + tabular ref range (e.g. "g/dL   12.0 - 15.5")
    if not ref_text and re.search(r"(?:\d+(?:\.\d+)?\s*(?:-|–|to)\s*\d+(?:\.\d+)?|(?:<=|>=|<|>)\s*\d+)", after):
        split_ref = re.search(
            r"((?:<=|>=|<|>)?\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d+(?:,\d{3})*(?:\.\d+)?)?.*)$",
            after,
        )
        if split_ref:
            ref_text = split_ref.group(1).strip()
            after = after[: split_ref.start()].strip()

    # Remaining leading token(s) in `after` is the unit
    unit = re.sub(r"\s{2,}", " ", after).strip(" ,;-")
    # Clean stray "%" attached to value_text if unit is empty
    if unit.startswith("%"):
        unit = "%"
    # Guard against capturing whole prose sentences as units
    if len(unit) > 25:
        unit = unit.split()[0] if unit.split() else ""

    # Only accept parsed lines that either match a known biomarker OR have a unit/ref_range/flag
    canonical = normalize_test_name(raw_name)
    is_known = canonical != raw_name.strip(" :-*\t") or raw_name.strip().lower() in BIOMARKER_ALIASES
    if not (is_known or unit or ref_text or flag):
        return None

    ref_low, ref_high = _parse_reference_bounds(ref_text)
    return ParsedLabResult(
        raw_name=raw_name,
        canonical_name=canonical,
        value=value,
        value_text=value_text,
        unit=unit,
        reference_range_text=ref_text,
        reference_low=ref_low,
        reference_high=ref_high,
        lab_flag=flag,
        raw_line=stripped,
    )


def _parse_csv_bytes(raw_bytes: bytes, filename: str) -> ParsedReport:
    text = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    labs: list[ParsedLabResult] = []
    warnings: list[str] = []

    if not reader.fieldnames:
        return parse_report_text(text, filename=filename, file_type="csv")

    field_map = {f.strip().lower(): f for f in reader.fieldnames if f}

    def pick(row: dict[str, str], keys: tuple[str, ...]) -> str:
        for k in keys:
            for col_lower, col_orig in field_map.items():
                if k in col_lower and row.get(col_orig):
                    return str(row[col_orig]).strip()
        return ""

    for idx, row in enumerate(reader, start=1):
        raw_name = pick(row, ("test", "biomarker", "analyte", "name", "parameter"))
        val_str = pick(row, ("value", "result", "measurement", "reading"))
        if not raw_name or not val_str:
            warnings.append(f"Skipped CSV row {idx}: missing test name or value.")
            continue
        unit = pick(row, ("unit", "units"))
        ref_text = pick(row, ("reference", "ref", "normal", "range"))
        flag = pick(row, ("flag", "status", "alert")).upper()

        num_m = re.match(r"^(<=|>=|<|>)?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)$", val_str)
        val_num = float(num_m.group(2).replace(",", "")) if num_m else None
        ref_low, ref_high = _parse_reference_bounds(ref_text)

        labs.append(
            ParsedLabResult(
                raw_name=raw_name,
                canonical_name=normalize_test_name(raw_name),
                value=val_num,
                value_text=val_str,
                unit=unit,
                reference_range_text=ref_text,
                reference_low=ref_low,
                reference_high=ref_high,
                lab_flag=flag,
                raw_line=json.dumps(row),
            )
        )

    return ParsedReport(
        filename=filename,
        file_type="csv",
        raw_text=text,
        lab_results=labs,
        parse_warnings=warnings,
    )


def _parse_json_bytes(raw_bytes: bytes, filename: str) -> ParsedReport:
    text = raw_bytes.decode("utf-8", errors="replace")
    data = json.loads(text)
    labs: list[ParsedLabResult] = []
    patient_ctx: dict[str, str] = {}
    sections: dict[str, str] = {}
    narrative_text_parts: list[str] = []

    items: list[dict] = []
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        for k in ("patient_context", "patient", "metadata"):
            if isinstance(data.get(k), dict):
                patient_ctx.update({str(pk): str(pv) for pk, pv in data[k].items()})
        for k in ("clinical_notes", "notes", "impression", "findings", "summary"):
            if isinstance(data.get(k), str) and data[k].strip():
                sections[k.upper()] = data[k].strip()
                narrative_text_parts.append(data[k].strip())
        for k in ("lab_results", "labs", "results", "tests", "biomarkers"):
            if isinstance(data.get(k), list):
                items.extend(x for x in data[k] if isinstance(x, dict))

    for item in items:
        raw_name = str(item.get("name") or item.get("test") or item.get("biomarker") or "").strip()
        val_raw = item.get("value") if item.get("value") is not None else item.get("result")
        if not raw_name or val_raw is None:
            continue
        val_str = str(val_raw).strip()
        val_num: float | None = None
        if isinstance(val_raw, (int, float)):
            val_num = float(val_raw)
        else:
            m = re.match(r"^(<=|>=|<|>)?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)$", val_str)
            if m:
                val_num = float(m.group(2).replace(",", ""))
        unit = str(item.get("unit") or "").strip()
        ref_text = str(item.get("reference_range") or item.get("ref_range") or item.get("reference") or "").strip()
        flag = str(item.get("flag") or item.get("status") or "").strip().upper()
        ref_low, ref_high = _parse_reference_bounds(ref_text)
        labs.append(
            ParsedLabResult(
                raw_name=raw_name,
                canonical_name=normalize_test_name(raw_name),
                value=val_num,
                value_text=val_str,
                unit=unit,
                reference_range_text=ref_text,
                reference_low=ref_low,
                reference_high=ref_high,
                lab_flag=flag,
                raw_line=json.dumps(item),
            )
        )

    combined_narrative = "\n".join(narrative_text_parts)
    return ParsedReport(
        filename=filename,
        file_type="json",
        raw_text=text,
        patient_context=patient_ctx,
        report_sections=sections,
        lab_results=labs,
        narrative_findings=_extract_narrative_findings(combined_narrative) if combined_narrative else [],
    )


def _extract_pdf_text(raw_bytes: bytes) -> tuple[str, list[str]]:
    """Extract text from PDF using pdfplumber first, falling back to pypdf."""
    warnings: list[str] = []
    pages: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page in pdf.pages:
                txt = page.extract_text(layout=True) or page.extract_text() or ""
                if txt.strip():
                    pages.append(txt)
    except Exception as exc:
        warnings.append(f"pdfplumber fallback triggered: {exc}")

    if not pages:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    pages.append(txt)
        except Exception as exc:
            warnings.append(f"pypdf extraction error: {exc}")

    return "\n\n".join(pages), warnings


def parse_report_text(text: str, filename: str = "pasted_report.txt", file_type: str = "txt") -> ParsedReport:
    """Parse plain-text medical report content into structured labs & narrative findings."""
    labs: list[ParsedLabResult] = []
    seen_lines: set[str] = set()

    for line in text.splitlines():
        parsed = _parse_lab_line(line)
        if parsed and parsed.raw_line not in seen_lines:
            seen_lines.add(parsed.raw_line)
            labs.append(parsed)

    sections = _extract_sections(text)
    patient_ctx = _extract_patient_context(text)
    narrative_findings = _extract_narrative_findings(text)
    warnings: list[str] = []
    if not labs and not narrative_findings and not sections:
        warnings.append("No structured lab lines or recognized clinical findings were automatically extracted.")

    return ParsedReport(
        filename=filename,
        file_type=file_type,
        raw_text=text,
        patient_context=patient_ctx,
        report_sections=sections,
        lab_results=labs,
        narrative_findings=narrative_findings,
        parse_warnings=warnings,
    )


def parse_report_bytes(raw_bytes: bytes, filename: str) -> ParsedReport:
    """Parse uploaded report bytes according to extension (.pdf, .csv, .json, .txt, .md)."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text, warnings = _extract_pdf_text(raw_bytes)
        report = parse_report_text(text, filename=filename, file_type="pdf")
        report.parse_warnings = warnings + report.parse_warnings
        if not text.strip():
            report.parse_warnings.append("PDF contained no extractable text (scanned image PDFs require OCR).")
        return report
    if ext == ".csv":
        return _parse_csv_bytes(raw_bytes, filename=filename)
    if ext == ".json":
        return _parse_json_bytes(raw_bytes, filename=filename)

    text = raw_bytes.decode("utf-8", errors="replace")
    return parse_report_text(text, filename=filename, file_type=ext.lstrip(".") or "txt")

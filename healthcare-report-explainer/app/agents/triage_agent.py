"""Agent 2: Independent Doctor Consultation & Clinical Urgency Flagging Agent."""

from __future__ import annotations

from app.agents.explainer_agent import _normalize_count_unit
from app.models import (
    ConsultFlag,
    DoctorConsultAssessment,
    ExplainerReport,
    FindingStatus,
    ParsedLabResult,
    ParsedReport,
    UrgencyTier,
)
from app.rag.retriever import TrustedMedicalRAG


URGENCY_ORDER = {
    UrgencyTier.INFORMATIONAL_NORMAL: 0,
    UrgencyTier.ROUTINE_FOLLOWUP: 1,
    UrgencyTier.URGENT_24_48H: 2,
    UrgencyTier.EMERGENCY_NOW: 3,
}

SYMPTOM_OVERRIDE_NOTICE = (
    "Important: Laboratory numbers and automated summaries never replace clinical judgment. "
    "Seek emergency care (call 911 or go to the nearest ER) immediately if you experience chest pain or pressure, "
    "shortness of breath, fainting, sudden weakness or slurred speech, confusion, severe abdominal pain, or uncontrolled bleeding — "
    "even if test results look normal."
)


class DoctorConsultAgent:
    """Separate safety-focused agent that flags when and how urgently to consult a doctor."""

    def __init__(self, rag: TrustedMedicalRAG) -> None:
        self.rag = rag

    def _evaluate_lab_rule(
        self,
        lab: ParsedLabResult,
        status: FindingStatus,
        all_labs_by_name: dict[str, ParsedLabResult],
    ) -> tuple[UrgencyTier, str, str, list[str], list[str]] | None:
        """
        Evaluate a single lab result against clinical escalation guidelines.
        Returns (severity, reason, timeframe, warning_symptoms, doctor_questions) or None if normal.
        """
        cname = lab.canonical_name
        val_display = f"{lab.value_text} {lab.unit}".strip()
        val = (
            _normalize_count_unit(lab.value, lab.unit, cname)
            if lab.value is not None
            else None
        )

        # 1. Explicit laboratory CRITICAL / PANIC flag always triggers EMERGENCY_NOW
        if status in (FindingStatus.CRITICAL_HIGH, FindingStatus.CRITICAL_LOW):
            symptoms = ["Chest pain, palpitations, or shortness of breath", "Dizziness, confusion, or fainting"]
            if cname == "Serum Potassium (K)":
                symptoms = ["Heart palpitations or skipped beats", "Muscle weakness or cramping", "Chest tightness"]
            elif cname == "Cardiac Troponin":
                symptoms = ["Chest pain, pressure, or tightness", "Pain radiating to arm, jaw, neck, or back", "Shortness of breath or cold sweats"]
            elif cname == "Fasting Blood Glucose":
                symptoms = ["Confusion, shakiness, or slurred speech", "Nausea, vomiting, rapid breathing, or fruity breath"]
            elif cname == "Hemoglobin (Hgb)":
                symptoms = ["Severe shortness of breath", "Chest pain, dizziness, or fainting", "Visible bleeding"]
            return (
                UrgencyTier.EMERGENCY_NOW,
                f"{cname} ({val_display}) is in a critical/panic range requiring immediate emergency medical assessment.",
                "Immediately (ER / Emergency Services)",
                symptoms,
                [f"My {cname} was {val_display} — do I need emergency stabilization or repeat stat testing?"],
            )

        # 2. Numeric analyte-specific escalation rules
        if val is not None:
            if cname == "Serum Potassium (K)":
                if val >= 6.0 or val <= 2.5:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"Potassium of {val_display} poses an immediate risk of cardiac rhythm disturbances.",
                        "Immediately (ER / Emergency Services)",
                        ["Palpitations or irregular heartbeat", "Muscle weakness or numbness", "Chest pain"],
                        ["Could this potassium level be affecting my heart rhythm, or could it reflect sample hemolysis?"],
                    )
                if 5.5 <= val < 6.0 or 2.6 <= val <= 3.1:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Potassium of {val_display} is markedly out of range and needs prompt repeat check and medication/kidney review.",
                        "Within 24 to 48 hours",
                        ["Palpitations", "New muscle weakness", "Dizziness"],
                        ["Should any of my blood pressure, diuretic, or kidney medications be adjusted, and when should I recheck potassium?"],
                    )

            elif cname == "Serum Sodium (Na)":
                if val < 125.0 or val >= 155.0:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"Sodium of {val_display} is severely abnormal and carries neurological risk.",
                        "Immediately (ER / Emergency Services)",
                        ["Confusion, severe headache, or drowsiness", "Seizures or unsteady gait"],
                        ["What is driving this severe sodium imbalance and how should it be corrected safely?"],
                    )
                if 125.0 <= val <= 129.9 or 150.0 <= val <= 154.9:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Sodium of {val_display} is moderately abnormal and warrants prompt evaluation.",
                        "Within 24 to 48 hours",
                        ["Worsening confusion or headache", "Nausea or marked fatigue"],
                        ["Should we review my fluid intake, medications, or hormone/kidney panels?"],
                    )

            elif cname == "Fasting Blood Glucose":
                ketones_lab = all_labs_by_name.get("Urinalysis: Urine Ketones")
                has_ketones = bool(
                    ketones_lab
                    and any(w in ketones_lab.value_text.lower() for w in ("positive", "moderate", "large", "small"))
                )
                if val < 54.0 or val >= 400.0 or (val >= 250.0 and has_ketones):
                    extra = " alongside positive urine ketones (DKA warning)" if has_ketones and val >= 250.0 else ""
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"Glucose of {val_display}{extra} represents a severe blood sugar emergency.",
                        "Immediately (ER / Emergency Services)",
                        ["Nausea, vomiting, or abdominal pain", "Rapid breathing or fruity-smelling breath", "Confusion, shakiness, or passing out"],
                        ["Do I need emergency evaluation for diabetic ketoacidosis (DKA) or severe hypoglycemia?"],
                    )
                if 200.0 <= val < 400.0 or (54.0 <= val < 70.0):
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Glucose of {val_display} is substantially out of range and needs prompt clinician review.",
                        "Within 24 to 48 hours",
                        ["Excessive thirst/urination", "Nausea/vomiting", "Shakiness or sweating"],
                        ["Do my diabetes medications or testing schedule need prompt adjustment?"],
                    )

            elif cname == "Hemoglobin A1c (HbA1c)":
                if val >= 9.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"HbA1c of {val_display} indicates markedly elevated 3-month average blood sugar (>= 9.0%).",
                        "Promptly (within 24-72 hours / earliest doctor slot)",
                        ["Increased thirst or frequent urination", "Blurred vision", "Unexplained weight loss or fatigue"],
                        ["What medication or nutrition plan changes should we start to bring my A1c down safely?"],
                    )

            elif cname == "eGFR (Kidney Filtration)":
                if val < 30.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"eGFR of {val_display} indicates severely reduced kidney filtration (< 30 mL/min/1.73m2).",
                        "Within 24 to 48 hours",
                        ["Decreased urine output", "Leg/ankle/facial swelling", "Shortness of breath or severe nausea"],
                        ["Is this eGFR change new compared to prior labs, and should I stop NSAIDs or see a nephrologist?"],
                    )

            elif cname == "Serum Creatinine":
                if val >= 2.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Creatinine of {val_display} is markedly elevated (>= 2.0 mg/dL) and requires prompt comparison with prior baseline.",
                        "Within 24 to 48 hours",
                        ["Reduced urination", "Swelling in legs or around eyes", "Nausea or confusion"],
                        ["Is this an acute kidney injury or my chronic baseline, and do any medications need dose adjustment?"],
                    )

            elif cname == "Hemoglobin (Hgb)":
                if val < 7.0:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"Hemoglobin of {val_display} indicates severe anemia (< 7.0 g/dL) affecting oxygen delivery.",
                        "Immediately (ER / Emergency Services)",
                        ["Shortness of breath at rest or mild exertion", "Chest pain or racing heart", "Dizziness, fainting, or dark/bloody stools"],
                        ["Do I require urgent evaluation for transfusion or source of blood loss?"],
                    )
                if 7.0 <= val <= 9.9:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Hemoglobin of {val_display} indicates moderate-to-severe anemia requiring timely evaluation.",
                        "Within 24 to 48 hours",
                        ["Worsening fatigue or breathlessness", "Lightheadedness", "Black/tarry stools or heavy bleeding"],
                        ["What is causing this anemia (iron, B12, bleeding, chronic condition), and how soon should we recheck?"],
                    )

            elif cname == "Platelet Count (PLT)":
                if val < 20.0 or val > 1000.0:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"Platelet count of {val_display} is critically abnormal with severe bleeding or clotting risk.",
                        "Immediately (ER / Emergency Services)",
                        ["Unexplained bruising or tiny red skin spots (petechiae)", "Nosebleeds, bleeding gums, or blood in stool/urine"],
                        ["Do I need immediate hematology evaluation for critical platelet count?"],
                    )
                if val < 100.0 or val > 700.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Platelet count of {val_display} is significantly out of range and requires prompt review.",
                        "Within 24 to 48 hours",
                        ["Easy bruising or prolonged bleeding", "New severe headache or leg swelling"],
                        ["Could this platelet shift be medication-related, reactive, or require hematology follow-up?"],
                    )

            elif cname == "White Blood Cell Count (WBC)":
                if val < 1.5:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"WBC of {val_display} reflects severe leukopenia with high vulnerability to infection.",
                        "Immediately if febrile; otherwise same-day urgent clinical contact",
                        ["Fever >= 100.4 F (38.0 C) or chills", "Sore throat, cough, or burning urination"],
                        ["What is my absolute neutrophil count (ANC), and do I need immediate infection precautions?"],
                    )
                if val >= 20.0 or val < 2.5:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"WBC of {val_display} is substantially abnormal and warrants prompt evaluation.",
                        "Within 24 to 48 hours",
                        ["Fever or chills", "Night sweats, unexplained weight loss, or localized infection signs"],
                        ["Should we inspect a manual blood smear or investigate underlying infection/inflammation?"],
                    )

            elif cname in ("ALT (Liver Enzyme)", "AST (Liver Enzyme)"):
                if val >= 500.0:
                    return (
                        UrgencyTier.EMERGENCY_NOW,
                        f"{cname} of {val_display} shows marked liver enzyme elevation (>= 500 U/L).",
                        "Immediately / Same-day Urgent Care or ER",
                        ["Yellowing of skin or eyes (jaundice)", "Severe upper right abdominal pain", "Confusion or persistent vomiting"],
                        ["Could this be acute hepatitis or medication/acetaminophen-related liver injury?"],
                    )
                if val >= 150.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"{cname} of {val_display} is >= 3x typical upper normal and warrants prompt evaluation.",
                        "Within 24 to 48 hours",
                        ["Jaundice or dark tea-colored urine", "Right upper abdominal discomfort or nausea"],
                        ["Should any medications/supplements be paused while we check viral hepatitis, gallbladder, or ultrasound imaging?"],
                    )

            elif cname == "Total Bilirubin":
                if val >= 2.5:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Total Bilirubin of {val_display} is elevated to a range often associated with visible jaundice.",
                        "Within 24 to 48 hours (immediately if fever + right abdominal pain)",
                        ["Yellow eyes/skin", "Fever/chills with abdominal pain", "Pale stools or dark urine"],
                        ["Do I need liver/biliary imaging to rule out bile duct obstruction?"],
                    )

            elif cname == "Triglycerides":
                if val >= 500.0:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"Triglycerides of {val_display} (>= 500 mg/dL) substantially increase acute pancreatitis risk.",
                        "Within 24 to 48 hours (ER if severe abdominal pain)",
                        ["Severe upper abdominal pain radiating to back", "Nausea or vomiting"],
                        ["Was this sample fasting, and should we start triglyceride-lowering therapy promptly?"],
                    )

            elif cname == "BNP / NT-proBNP":
                threshold = 450.0 if "nt" in lab.raw_name.lower() else 100.0
                if val >= threshold:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"{cname} of {val_display} suggests possible cardiac wall strain or fluid overload.",
                        "Within 24 to 48 hours (ER immediately if short of breath)",
                        ["Shortness of breath when walking or lying flat", "Swelling in ankles/feet", "Rapid weight gain"],
                        ["Should I have an echocardiogram or adjust heart/fluid medications?"],
                    )

            elif cname == "Thyroid-Stimulating Hormone (TSH)":
                if val >= 20.0 or val < 0.1:
                    return (
                        UrgencyTier.URGENT_24_48H,
                        f"TSH of {val_display} indicates marked thyroid imbalance.",
                        "Within 24 to 48 hours (or urgent clinic visit)",
                        ["Racing heartbeat or chest pounding", "Extreme fatigue, confusion, or feeling very cold", "Tremors or fever"],
                        ["Should we check Free T4/T3 immediately and start or adjust thyroid medication?"],
                    )

        # 3. Qualitative Urinalysis UTI combination
        if cname in ("Urinalysis: Nitrites", "Urinalysis: Leukocyte Esterase") and status == FindingStatus.ABNORMAL_QUALITATIVE:
            return (
                UrgencyTier.URGENT_24_48H,
                f"{cname} is {lab.value_text}, which often suggests urinary tract inflammation or infection.",
                "Within 24 to 48 hours (immediately if fever or back/flank pain)",
                ["Fever or chills", "Flank or lower back pain", "Nausea/vomiting or inability to keep fluids down"],
                ["Given these urinalysis results and any symptoms I have, should a urine culture or antibiotic be started?"],
            )

        # 4. General non-urgent abnormal/borderline fallback -> ROUTINE_FOLLOWUP
        if status in (
            FindingStatus.ABNORMAL_LOW,
            FindingStatus.ABNORMAL_HIGH,
            FindingStatus.ABNORMAL_QUALITATIVE,
            FindingStatus.BORDERLINE,
        ):
            timeframe = "At a routine appointment (within 1-4 weeks)"
            if cname == "LDL Cholesterol" and val is not None and val >= 190.0:
                timeframe = "Prompt routine appointment (within 1-2 weeks)"
            return (
                UrgencyTier.ROUTINE_FOLLOWUP,
                f"{cname} ({val_display}) is {status.value.replace('_', ' ')} relative to reference targets ({lab.reference_range_text or 'adult reference'}).",
                timeframe,
                ["Any new or worsening symptoms related to this organ system"],
                [f"What steps (lifestyle, repeat labs, or treatment) do you recommend for my {cname} of {val_display}?"],
            )

        return None

    def run(self, report: ParsedReport, explainer: ExplainerReport) -> DoctorConsultAssessment:
        """Independently assess consultation urgency across labs and narrative findings."""
        flags: list[ConsultFlag] = []
        all_labs_by_name = {lab.canonical_name: lab for lab in report.lab_results}
        status_by_raw = {f.raw_name: f.status for f in explainer.explained_labs}

        for lab in report.lab_results:
            status = status_by_raw.get(lab.raw_name, FindingStatus.INDETERMINATE)
            result = self._evaluate_lab_rule(lab, status, all_labs_by_name)
            if result is None:
                continue
            severity, reason, timeframe, symptoms, questions = result
            cites = self.rag.retrieve_escalation_guidance(f"{lab.canonical_name} {severity.value}", top_k=2)
            flags.append(
                ConsultFlag(
                    severity=severity,
                    trigger_finding=lab.canonical_name,
                    measured_or_noted=f"{lab.value_text} {lab.unit}".strip(),
                    reason=reason,
                    recommended_timeframe=timeframe,
                    warning_symptoms=symptoms,
                    guideline_citations=cites,
                )
            )

        # Evaluate active (non-negated) narrative/radiology findings
        for nf in report.narrative_findings:
            if nf.negated:
                continue
            if nf.category == "imaging_critical":
                cites = self.rag.retrieve_escalation_guidance(f"Radiology {nf.term} emergency", top_k=2)
                flags.append(
                    ConsultFlag(
                        severity=UrgencyTier.EMERGENCY_NOW,
                        trigger_finding=f"Imaging/Clinical Finding: {nf.term}",
                        measured_or_noted=nf.sentence,
                        reason=f"Report describes '{nf.term}', a potentially life-threatening acute condition.",
                        recommended_timeframe="Immediately (ER / Emergency Services)",
                        warning_symptoms=["Sudden shortness of breath or chest pain", "Confusion, weakness, or severe pain", "Dizziness or collapse"],
                        guideline_citations=cites,
                    )
                )
            elif nf.category == "imaging_urgent":
                cites = self.rag.retrieve_escalation_guidance(f"Radiology {nf.term} urgent", top_k=2)
                flags.append(
                    ConsultFlag(
                        severity=UrgencyTier.URGENT_24_48H,
                        trigger_finding=f"Imaging/Clinical Finding: {nf.term}",
                        measured_or_noted=nf.sentence,
                        reason=f"Report documents '{nf.term}', which requires prompt physician review and follow-up.",
                        recommended_timeframe="Within 24 to 48 hours",
                        warning_symptoms=["Fever or worsening cough/breathlessness", "New or worsening localized pain", "Unexplained weight loss"],
                        guideline_citations=cites,
                    )
                )
            elif nf.category == "benign_incidental":
                cites = self.rag.retrieve_escalation_guidance(f"Radiology {nf.term} routine", top_k=1)
                flags.append(
                    ConsultFlag(
                        severity=UrgencyTier.ROUTINE_FOLLOWUP,
                        trigger_finding=f"Imaging Note: {nf.term}",
                        measured_or_noted=nf.sentence,
                        reason=f"Report notes '{nf.term}', typically chronic or incidental; confirm significance with your ordering clinician.",
                        recommended_timeframe="At your next routine doctor visit",
                        warning_symptoms=["New pain or functional limitation in the area studied"],
                        guideline_citations=cites,
                    )
                )

        # Sort flags from highest urgency to lowest
        flags.sort(key=lambda f: URGENCY_ORDER[f.severity], reverse=True)

        if not flags:
            overall = UrgencyTier.INFORMATIONAL_NORMAL
            headline = "No Urgent Doctor-Consultation Flags Detected"
            action_summary = (
                "Based on the extracted findings and trusted clinical escalation criteria, no abnormal or critical triggers were identified. "
                "Share your complete report with your healthcare provider at your next routine visit."
            )
            questions = [
                "Are these results optimal for my personal medical history, age, and current medications?",
                "When should I repeat routine preventive screening labs?",
            ]
            watch_symptoms = [
                "Chest pain, shortness of breath, dizziness, fever, or any new persistent symptoms",
            ]
        else:
            overall = flags[0].severity
            if overall == UrgencyTier.EMERGENCY_NOW:
                headline = "URGENT ALERT: Seek Immediate Emergency Medical Care (ER / 911)"
                action_summary = (
                    "One or more critical laboratory or clinical findings cross emergency safety thresholds. "
                    "Do not wait for a routine appointment — seek immediate in-person emergency evaluation or contact emergency services."
                )
            elif overall == UrgencyTier.URGENT_24_48H:
                headline = "Prompt Consultation Recommended (Within 24–48 Hours)"
                action_summary = (
                    "One or more findings fall in a significantly abnormal or high-priority range. "
                    "Contact your ordering physician or urgent clinic within 24–48 hours to review these results and arrange follow-up."
                )
            else:
                headline = "Schedule a Routine Follow-Up With Your Doctor"
                action_summary = (
                    "Mild or moderate out-of-range findings were detected. These are typically not emergencies, "
                    "but should be reviewed with your healthcare provider within 1–4 weeks for personalized context and next steps."
                )

            # Deduplicate symptoms & questions while preserving priority order
            watch_symptoms = []
            questions = []
            for fl in flags:
                for s in fl.warning_symptoms:
                    if s not in watch_symptoms:
                        watch_symptoms.append(s)

            seen_q: set[str] = set()
            for lab in report.lab_results:
                st = status_by_raw.get(lab.raw_name, FindingStatus.INDETERMINATE)
                res = self._evaluate_lab_rule(lab, st, all_labs_by_name)
                if res:
                    for q in res[4]:
                        if q not in seen_q:
                            seen_q.add(q)
                            questions.append(q)
            for fl in flags:
                if fl.trigger_finding.startswith("Imaging"):
                    q = f"What follow-up imaging, specialist referral, or treatment is needed for '{fl.trigger_finding}'?"
                    if q not in seen_q:
                        seen_q.add(q)
                        questions.append(q)

        return DoctorConsultAssessment(
            overall_urgency=overall,
            headline=headline,
            action_summary=action_summary,
            flags=flags,
            red_flag_symptoms_to_watch=watch_symptoms[:6],
            questions_for_doctor=questions[:6],
            symptom_override_notice=SYMPTOM_OVERRIDE_NOTICE,
        )

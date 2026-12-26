"""Automated unit and integration tests for the Healthcare Report Explainer & Consult Flagging system."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import analyze_report_bytes, analyze_report_text
from app.ingestion.report_parser import normalize_test_name, parse_report_bytes, parse_report_text
from app.main import app
from app.models import FindingStatus, UrgencyTier
from app.rag.retriever import get_rag_engine


SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
client = TestClient(app)


def test_biomarker_alias_normalization() -> None:
    assert normalize_test_name("Hgb") == "Hemoglobin (Hgb)"
    assert normalize_test_name("SGPT") == "ALT (Liver Enzyme)"
    assert normalize_test_name("25-OH Vitamin D") == "Vitamin D (25-OH)"
    assert normalize_test_name("Potassium, Serum") == "Serum Potassium (K)"
    assert normalize_test_name("Thyroid Stimulating Hormone (TSH)") == "Thyroid-Stimulating Hormone (TSH)"


def test_rag_retrieves_trusted_sources_with_citations() -> None:
    rag = get_rag_engine()
    assert len(rag.chunks) >= 20

    hits = rag.retrieve_for_biomarker("Hemoglobin A1c (HbA1c)", "A1c")
    assert hits
    assert "A1c" in hits[0].section_title
    assert hits[0].authority
    assert hits[0].reference_url.startswith("https://")

    esc_hits = rag.retrieve_escalation_guidance("Serum Potassium emergency")
    assert esc_hits
    assert any(h.source_file == "clinical_escalation_guidelines.md" for h in esc_hits)


def test_routine_normal_report_classification() -> None:
    text = (SAMPLES_DIR / "01_routine_wellness_normal.txt").read_text(encoding="utf-8")
    result = analyze_report_text(text, filename="01_routine_wellness_normal.txt")

    assert len(result.explainer.explained_labs) >= 15
    assert all(f.status == FindingStatus.NORMAL for f in result.explainer.explained_labs)
    assert result.consult_triage.overall_urgency == UrgencyTier.INFORMATIONAL_NORMAL
    assert result.consult_triage.flags == []
    assert "MEDICAL DISCLAIMER" in result.medical_disclaimer


def test_diabetes_kidney_lipids_urgent_followup() -> None:
    text = (SAMPLES_DIR / "02_diabetes_kidney_lipids_followup.txt").read_text(encoding="utf-8")
    result = analyze_report_text(text, filename="02_diabetes_kidney_lipids_followup.txt")

    # HbA1c 9.4% triggers URGENT_24_48H; LDL/eGFR/Vitamin D/uACR trigger flags
    assert result.consult_triage.overall_urgency == UrgencyTier.URGENT_24_48H
    flagged_names = {f.trigger_finding for f in result.consult_triage.flags}
    assert "Hemoglobin A1c (HbA1c)" in flagged_names
    assert "LDL Cholesterol" in flagged_names
    assert "eGFR (Kidney Filtration)" in flagged_names

    # Verify Explainer Agent grounded citations exist for explained labs
    for explained in result.explainer.explained_labs:
        assert explained.citations, f"Missing RAG citation for {explained.name}"


def test_critical_emergency_report_flags_emergency_now() -> None:
    text = (SAMPLES_DIR / "03_critical_cardiac_electrolyte_emergency.txt").read_text(encoding="utf-8")
    result = analyze_report_text(text, filename="03_critical_cardiac_electrolyte_emergency.txt")

    assert result.consult_triage.overall_urgency == UrgencyTier.EMERGENCY_NOW
    emergency_triggers = {
        f.trigger_finding
        for f in result.consult_triage.flags
        if f.severity == UrgencyTier.EMERGENCY_NOW
    }
    assert "Serum Potassium (K)" in emergency_triggers
    assert "Cardiac Troponin" in emergency_triggers
    assert "Fasting Blood Glucose" in emergency_triggers


def test_radiology_negation_and_urgent_nodule_handling() -> None:
    text = (SAMPLES_DIR / "04_chest_ct_radiology_report.txt").read_text(encoding="utf-8")
    result = analyze_report_text(text, filename="04_chest_ct_radiology_report.txt")

    # "No pneumothorax", "Negative for pulmonary embolism" MUST be marked negated and NOT trigger EMERGENCY_NOW
    negated_terms = {
        n["term"].lower()
        for n in result.explainer.explained_narrative_findings
        if n["negated"]
    }
    assert "pneumothorax" in negated_terms
    assert "pulmonary embolism" in negated_terms

    # "spiculated pulmonary nodule" MUST trigger URGENT_24_48H (not EMERGENCY_NOW)
    assert result.consult_triage.overall_urgency == UrgencyTier.URGENT_24_48H


def test_csv_and_json_report_ingestion() -> None:
    csv_bytes = (
        b"Test,Value,Unit,Reference Range,Flag\n"
        b"Hemoglobin,6.5,g/dL,12.0 - 15.5,CRITICAL LOW\n"
        b"TSH,2.1,mIU/L,0.4 - 4.5,Normal\n"
    )
    csv_res = analyze_report_bytes(csv_bytes, filename="labs.csv")
    assert len(csv_res.parsed_report.lab_results) == 2
    assert csv_res.consult_triage.overall_urgency == UrgencyTier.EMERGENCY_NOW

    json_payload = json.dumps(
        {
            "labs": [
                {"name": "LDL Cholesterol", "value": 168, "unit": "mg/dL", "reference_range": "< 100"},
                {"name": "Fasting Glucose", "value": 91, "unit": "mg/dL", "reference_range": "70 - 99"},
            ]
        }
    ).encode("utf-8")
    json_res = analyze_report_bytes(json_payload, filename="labs.json")
    assert len(json_res.parsed_report.lab_results) == 2
    assert json_res.consult_triage.overall_urgency == UrgencyTier.ROUTINE_FOLLOWUP


def _build_minimal_pdf(text_line: str) -> bytes:
    """Create a valid single-page PDF containing `text_line` for upload/ingestion tests."""
    escaped = text_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def test_pdf_upload_ingestion_and_triage() -> None:
    pdf_bytes = _build_minimal_pdf("Hemoglobin: 9.2 g/dL (Ref: 12.0 - 15.5) LOW")
    res = analyze_report_bytes(pdf_bytes, filename="blood_work.pdf")
    assert res.parsed_report.file_type == "pdf"
    assert len(res.parsed_report.lab_results) == 1
    assert res.parsed_report.lab_results[0].canonical_name == "Hemoglobin (Hgb)"
    assert res.consult_triage.overall_urgency == UrgencyTier.URGENT_24_48H

    pdf_resp = client.post(
        "/api/analyze",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.json()["consult_triage"]["overall_urgency"] == "URGENT_24_48H"


def test_fastapi_endpoints() -> None:
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["indexed_reference_chunks"] >= 20

    refs_resp = client.get("/api/references")
    assert refs_resp.status_code == 200
    assert len(refs_resp.json()["documents"]) == 6

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    assert len(samples_resp.json()["samples"]) == 4

    text_resp = client.post(
        "/api/analyze-text",
        json={"text": "Potassium: 6.1 mEq/L (Ref: 3.5 - 5.0)", "filename": "stat.txt"},
    )
    assert text_resp.status_code == 200
    assert text_resp.json()["consult_triage"]["overall_urgency"] == "EMERGENCY_NOW"

    upload_resp = client.post(
        "/api/analyze",
        files={"file": ("report.txt", b"Hemoglobin A1c: 6.1 % (Ref: < 5.7)", "text/plain")},
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["consult_triage"]["overall_urgency"] == "ROUTINE_FOLLOWUP"

    bad_ext = client.post(
        "/api/analyze",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

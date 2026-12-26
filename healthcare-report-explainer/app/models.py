"""Pydantic schemas for report parsing, RAG retrieval, and multi-agent outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class FindingStatus(str, Enum):
    NORMAL = "normal"
    BORDERLINE = "borderline"
    ABNORMAL_LOW = "abnormal_low"
    ABNORMAL_HIGH = "abnormal_high"
    CRITICAL_LOW = "critical_low"
    CRITICAL_HIGH = "critical_high"
    ABNORMAL_QUALITATIVE = "abnormal_qualitative"
    INDETERMINATE = "indeterminate"


class UrgencyTier(str, Enum):
    EMERGENCY_NOW = "EMERGENCY_NOW"
    URGENT_24_48H = "URGENT_24_48H"
    ROUTINE_FOLLOWUP = "ROUTINE_FOLLOWUP"
    INFORMATIONAL_NORMAL = "INFORMATIONAL_NORMAL"


class ParsedLabResult(BaseModel):
    """A single structured laboratory test extracted from a medical report."""

    raw_name: str
    canonical_name: str
    value: float | None = None
    value_text: str
    unit: str = ""
    reference_range_text: str = ""
    reference_low: float | None = None
    reference_high: float | None = None
    lab_flag: str = ""
    raw_line: str = ""


class ClinicalNarrativeFinding(BaseModel):
    """A clinical, pathology, or radiology phrase extracted from report text."""

    term: str
    category: str  # e.g., imaging_critical, imaging_urgent, symptom, benign_incidental
    sentence: str
    negated: bool = False


class ParsedReport(BaseModel):
    """Normalized representation of an uploaded medical report."""

    filename: str
    file_type: str
    raw_text: str
    patient_context: dict[str, str] = Field(default_factory=dict)
    report_sections: dict[str, str] = Field(default_factory=dict)
    lab_results: list[ParsedLabResult] = Field(default_factory=list)
    narrative_findings: list[ClinicalNarrativeFinding] = Field(default_factory=list)
    parse_warnings: list[str] = Field(default_factory=list)


class ReferenceChunk(BaseModel):
    """A chunk from a curated trusted medical reference document."""

    chunk_id: str
    source_file: str
    source_name: str
    authority: str
    reference_url: str
    last_reviewed: str
    section_title: str
    aliases: list[str] = Field(default_factory=list)
    typical_range: str = ""
    content: str
    score: float = 0.0


class ExplainedFinding(BaseModel):
    """Patient-friendly explanation for one lab result or clinical finding."""

    name: str
    raw_name: str
    measured_value: str
    unit: str = ""
    reference_range: str = ""
    status: FindingStatus
    what_it_measures: str
    what_your_result_means: str
    common_considerations: list[str] = Field(default_factory=list)
    citations: list[ReferenceChunk] = Field(default_factory=list)


class ExplainerReport(BaseModel):
    """Output produced by Agent 1 (Healthcare Report Explainer Agent)."""

    agent_name: str = "Report Explainer Agent"
    synthesis_mode: str = "grounded_rag_deterministic"
    overall_summary: str
    report_type_detected: str
    explained_labs: list[ExplainedFinding] = Field(default_factory=list)
    explained_narrative_findings: list[dict[str, Any]] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)
    retrieved_references: list[ReferenceChunk] = Field(default_factory=list)


class ConsultFlag(BaseModel):
    """A specific reason to consult a doctor identified by Agent 2."""

    severity: UrgencyTier
    trigger_finding: str
    measured_or_noted: str
    reason: str
    recommended_timeframe: str
    warning_symptoms: list[str] = Field(default_factory=list)
    guideline_citations: list[ReferenceChunk] = Field(default_factory=list)


class DoctorConsultAssessment(BaseModel):
    """Output produced by Agent 2 (Independent Doctor Consultation Flagging Agent)."""

    agent_name: str = "Doctor Consultation Flagging Agent"
    overall_urgency: UrgencyTier
    headline: str
    action_summary: str
    flags: list[ConsultFlag] = Field(default_factory=list)
    red_flag_symptoms_to_watch: list[str] = Field(default_factory=list)
    questions_for_doctor: list[str] = Field(default_factory=list)
    symptom_override_notice: str


class AgentTraceStep(BaseModel):
    """Auditability record showing how each agent ran."""

    agent: str
    step: str
    detail: str


class AnalysisResponse(BaseModel):
    """Unified multi-agent API response."""

    parsed_report: ParsedReport
    explainer: ExplainerReport
    consult_triage: DoctorConsultAssessment
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    medical_disclaimer: str

"""Orchestrator coordinating Ingestion -> RAG -> Agent 1 (Explainer) -> Agent 2 (Consult Flagger)."""

from __future__ import annotations

from app.agents.explainer_agent import ReportExplainerAgent
from app.agents.triage_agent import DoctorConsultAgent
from app.ingestion.report_parser import parse_report_bytes, parse_report_text
from app.models import AgentTraceStep, AnalysisResponse, ParsedReport
from app.rag.retriever import get_rag_engine


MEDICAL_DISCLAIMER = (
    "MEDICAL DISCLAIMER: This AI-generated explanation and consultation flagging output is for educational and "
    "informational purposes only. It is not a medical diagnosis, prescription, or substitute for professional medical care. "
    "Always review your complete medical report with a qualified physician or healthcare provider."
)


def run_multi_agent_pipeline(
    parsed: ParsedReport,
    llm_provider: str | None = None,
    api_key: str | None = None,
) -> AnalysisResponse:
    """Execute Agent 1 (Explainer) and Agent 2 (Doctor Consult Flagger) on a parsed report."""
    rag = get_rag_engine()
    trace: list[AgentTraceStep] = [
        AgentTraceStep(
            agent="Document Ingestion",
            step="Parse & Normalize",
            detail=(
                f"Parsed '{parsed.filename}' ({parsed.file_type}): extracted {len(parsed.lab_results)} lab result(s) "
                f"and {len(parsed.narrative_findings)} clinical/imaging phrase(s)."
            ),
        ),
        AgentTraceStep(
            agent="Trusted Reference RAG",
            step="Index Status",
            detail=f"FAISS cosine index active with {len(rag.chunks)} curated reference chunks.",
        ),
    ]

    explainer_agent = ReportExplainerAgent(rag)
    explainer_output = explainer_agent.run(
        parsed,
        provider_override=llm_provider,
        api_key_override=api_key,
    )
    trace.append(
        AgentTraceStep(
            agent="Agent 1: Report Explainer",
            step="Explain Findings with Citations",
            detail=(
                f"Mode={explainer_output.synthesis_mode}; explained {len(explainer_output.explained_labs)} lab(s) "
                f"and {len(explainer_output.explained_narrative_findings)} narrative item(s) using "
                f"{len(explainer_output.retrieved_references)} unique trusted reference chunk(s)."
            ),
        )
    )

    consult_agent = DoctorConsultAgent(rag)
    consult_output = consult_agent.run(parsed, explainer_output)
    trace.append(
        AgentTraceStep(
            agent="Agent 2: Doctor Consultation Flagger",
            step="Independent Urgency Assessment",
            detail=(
                f"Assigned overall urgency={consult_output.overall_urgency.value} with "
                f"{len(consult_output.flags)} consultation flag(s)."
            ),
        )
    )

    return AnalysisResponse(
        parsed_report=parsed,
        explainer=explainer_output,
        consult_triage=consult_output,
        agent_trace=trace,
        medical_disclaimer=MEDICAL_DISCLAIMER,
    )


def analyze_report_bytes(
    raw_bytes: bytes,
    filename: str,
    llm_provider: str | None = None,
    api_key: str | None = None,
) -> AnalysisResponse:
    parsed = parse_report_bytes(raw_bytes, filename=filename)
    return run_multi_agent_pipeline(parsed, llm_provider=llm_provider, api_key=api_key)


def analyze_report_text(
    text: str,
    filename: str = "pasted_report.txt",
    llm_provider: str | None = None,
    api_key: str | None = None,
) -> AnalysisResponse:
    parsed = parse_report_text(text, filename=filename, file_type="txt")
    return run_multi_agent_pipeline(parsed, llm_provider=llm_provider, api_key=api_key)

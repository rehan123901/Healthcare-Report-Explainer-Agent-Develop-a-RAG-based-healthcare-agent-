"""FastAPI server for the Healthcare Report Explainer & Doctor Consultation Flagging Agents."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agents.orchestrator import analyze_report_bytes, analyze_report_text
from app.config import settings
from app.models import AnalysisResponse
from app.rag.retriever import get_rag_engine


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title=settings.app_name,
    description="RAG-based medical report explainer with a separate doctor consultation flagging agent.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Raw medical report text")
    filename: str = "pasted_report.txt"
    llm_provider: str | None = None
    api_key: str | None = None


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Healthcare Report Explainer API</h1><p>UI not found.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    rag = get_rag_engine()
    return {
        "status": "ok",
        "app": settings.app_name,
        "indexed_reference_chunks": len(rag.chunks),
    }


@app.get("/api/references")
async def list_references() -> dict:
    rag = get_rag_engine()
    return {
        "total_chunks": len(rag.chunks),
        "documents": rag.list_references(),
    }


@app.get("/api/samples")
async def list_samples() -> dict:
    samples: list[dict] = []
    if settings.samples_dir.exists():
        for path in sorted(settings.samples_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".txt", ".csv", ".json", ".md"}:
                samples.append(
                    {
                        "id": path.name,
                        "title": path.stem.replace("_", " ").title(),
                        "content": path.read_text(encoding="utf-8"),
                    }
                )
    return {"samples": samples}


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_uploaded_report(
    file: UploadFile = File(...),
    llm_provider: str | None = Form(default=None),
    api_key: str | None = Form(default=None),
) -> AnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    allowed_exts = {".pdf", ".txt", ".md", ".csv", ".json"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit.")

    try:
        return analyze_report_bytes(
            raw_bytes,
            filename=file.filename,
            llm_provider=llm_provider or None,
            api_key=api_key or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse report: {exc}") from exc


@app.post("/api/analyze-text", response_model=AnalysisResponse)
async def analyze_pasted_text(payload: TextAnalyzeRequest) -> AnalysisResponse:
    return analyze_report_text(
        payload.text,
        filename=payload.filename,
        llm_provider=payload.llm_provider or None,
        api_key=payload.api_key or None,
    )

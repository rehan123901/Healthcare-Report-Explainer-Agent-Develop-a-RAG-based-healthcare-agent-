# Healthcare Report Explainer Agent

A multi-agent, RAG-based healthcare application that analyzes uploaded medical reports (`.pdf`, `.txt`, `.csv`, `.json`), explains findings in plain language grounded in curated trusted reference documents, and runs a **separate Doctor Consultation Flagging Agent** to assess clinical urgency and highlight when to seek routine, urgent, or emergency medical care.

> **Medical Disclaimer:** This software is for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider regarding medical results or symptoms, and call emergency services (e.g., 911) immediately for severe symptoms.

## Architecture

1. **Document Ingestion (`app/ingestion/`)**: Parses PDF (`pdfplumber`/`pypdf`), CSV, JSON, and plain-text reports to extract structured lab measurements (value, unit, lab reference range, flags) and clinical/radiology narrative text.
2. **Trusted Reference RAG (`app/rag/`)**: Indexes curated medical reference guides (`data/trusted_references/`) using FAISS cosine similarity over TF-IDF vectors + medical synonym alias boosting (with optional `sentence-transformers` or OpenAI embeddings).
3. **Agent 1 — Report Explainer Agent (`app/agents/explainer_agent.py`)**: Explains every extracted lab marker and clinical finding in accessible language with inline citations to retrieved trusted reference sections. Works out-of-the-box in grounded deterministic mode, and optionally enhances phrasing with OpenAI or Anthropic LLMs when an API key is configured.
4. **Agent 2 — Doctor Consultation Flagging Agent (`app/agents/triage_agent.py`)**: An independent second agent that evaluates both raw report data and Agent 1's findings against clinical escalation guidelines to classify urgency (`INFORMATIONAL_NORMAL`, `ROUTINE_FOLLOWUP`, `URGENT_24_48H`, `EMERGENCY_NOW`), list red-flag symptoms, and prepare questions for the doctor.
5. **Web UI & API (`app/main.py`, `app/static/`)**: FastAPI server and interactive browser interface for uploading reports, testing sample reports, inspecting citations, and viewing agent traces.

## Quick Start

```powershell
cd C:\Users\syedr\.gemini\antigravity\scratch\healthcare-report-explainer
uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000` in your browser.

## Running Tests

```powershell
pytest -v
```

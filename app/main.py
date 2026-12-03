"""DocuAgent AI — clinic document Q&A with a LangGraph agent.

Sector: clinic (dental-clinic documents). The sector only decides
which documents go in docs-samples/ — the API itself is sector-free.

Endpoints:
  GET  /health                    liveness check
  GET  /                         service info
  POST /documents                upload a .pdf/.txt/.md document
  GET  /documents                list uploaded documents
  POST /documents/ingest-samples ingest the 5 sample clinic documents
  POST /ask                      ask a question (grounded answer + citations)
  POST /ask-agent                start an agent run (waits for approval)
  POST /approve                  approve or reject a run
  GET  /runs                     list recent agent runs
  GET  /runs/{run_id}            one agent run
  GET  /eval                     run the golden-set evaluation
  GET  /dashboard                HTML evaluation dashboard

Run locally:  uvicorn app.main:app --reload
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app import agent, config, dashboard, eval as evalmod, ingest, llm, qa, store

app = FastAPI(title="DocuAgent AI", version="1.0.0")

ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "service": "DocuAgent AI",
        "status": "ok",
        "sector": "clinic",
        "version": "1.0.0",
        "llm_backend": llm.configured_backend(),
        "documents": len(store.list_documents()),
        "chunks": store.count_chunks(),
    }


# ------------------------------------------------------------------ documents

@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. "
                   "Upload .pdf, .txt or .md only.",
        )
    raw = await file.read()
    if len(raw) > config.max_upload_bytes():
        raise HTTPException(status_code=413, detail="File is too large (max 10 MB).")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    documents_dir = config.documents_dir()
    documents_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    target = documents_dir / safe_name
    counter = 1
    while target.exists() or store.get_document_by_filename(target.name):
        target = documents_dir / f"{target.stem}-{counter}{suffix}"
        counter += 1
    target.write_bytes(raw)

    try:
        result = ingest.ingest_file(target, target.name)
    except ValueError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "id": result["doc_id"],
        "filename": result["filename"],
        "chunks": result["chunks"],
        "size_bytes": len(raw),
    }


@app.get("/documents")
def list_documents():
    return {"documents": store.list_documents()}


@app.post("/documents/ingest-samples")
def ingest_samples():
    return ingest.ingest_samples()


# ------------------------------------------------------------------------ ask

class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(req: AskRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    return qa.answer_question(question)


# ---------------------------------------------------------------------- agent

class AskAgentRequest(BaseModel):
    question: str


class ApproveRequest(BaseModel):
    run_id: str
    approved: bool


@app.post("/ask-agent", status_code=201)
def ask_agent(req: AskAgentRequest):
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    run = agent.start_run(question)
    return {
        "run_id": run["id"],
        "status": run["status"],
        "question": run["question"],
        "plan": run.get("plan"),
        "draft": run.get("draft"),
        "citations": run.get("citations") or [],
        "error": run.get("error"),
    }


@app.post("/approve")
def approve(req: ApproveRequest):
    existing = store.get_run(req.run_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if existing["status"] != "awaiting_approval":
        raise HTTPException(
            status_code=400,
            detail=f"Run has already been decided (status: {existing['status']}).",
        )
    run = agent.approve_run(req.run_id, req.approved)
    return {
        "run_id": run["id"],
        "status": run["status"],
        "question": run["question"],
        "final_answer": run.get("final_answer"),
        "draft": run.get("draft"),
        "citations": run.get("citations") or [],
        "error": run.get("error"),
    }


@app.get("/runs")
def list_runs():
    return {"runs": store.list_runs()}


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


# ------------------------------------------------------------- eval + dashboard

@app.get("/eval")
def run_eval():
    return evalmod.run_eval(force=True)


@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard():
    try:
        summary = evalmod.run_eval()
    except Exception:
        summary = None
    return dashboard.render(
        summary, store.list_documents(), store.recent_asks()
    )

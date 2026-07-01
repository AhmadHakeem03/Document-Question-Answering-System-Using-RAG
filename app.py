from pathlib import Path
import shutil
import sys
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_pipeline import RAGPipeline

app = FastAPI(title="PDF Study Assistant", version="1.0.0")

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")

UPLOAD_DIR = ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    status: dict[str, Any]


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    destination = UPLOAD_DIR / file.filename
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pipeline = RAGPipeline()
        pipeline.build_index_from_pdf(str(destination))
        app.state.pipeline = pipeline
        app.state.current_pdf = file.filename
    except Exception as exc:  # pragma: no cover - surfaced to UI
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "message": "PDF indexed successfully.",
        "filename": file.filename,
        "status": pipeline.status(),
    }


@app.post("/api/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> QueryResponse:
    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=400, detail="Upload a PDF first.")

    try:
        response = pipeline.chat(question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return QueryResponse(
        answer=response.answer,
        sources=[{"filename": filename, "page": page} for filename, page in response.sources],
        status=pipeline.status(),
    )


@app.get("/api/status")
async def status() -> dict[str, Any]:
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        return {"index_loaded": False, "current_pdf": None, "vectors": 0}
    return {"index_loaded": True, "current_pdf": app.state.current_pdf, **pipeline.status()}

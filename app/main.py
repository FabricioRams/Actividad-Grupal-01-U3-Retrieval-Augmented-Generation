"""FastAPI entrypoint for the RAG application."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.rag import RAGPipeline, extract_text_from_bytes

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

SAMPLE_DOCUMENTS = [
    (
        "RAG Architecture Overview",
        (
            "Retrieval-Augmented Generation (RAG) combines information retrieval with "
            "text generation. First, documents are split into overlapping chunks and "
            "indexed as vectors. When a user asks a question, the retriever finds the "
            "most relevant chunks using cosine similarity. Finally, the generator "
            "produces an answer grounded in those retrieved chunks, reducing hallucinations."
        ),
    ),
    (
        "Deployment & Automation Guide",
        (
            "This application is packaged with Docker on port 7860 and automated via "
            "GitHub Actions. On every push to main, the CI pipeline runs unit tests "
            "and automatically deploys the container to Hugging Face Spaces or any "
            "cloud container runtime such as AWS App Runner, Azure Container Apps, "
            "or Google Cloud Run."
        ),
    ),
]

pipeline = RAGPipeline(chunk_size=500, overlap=100)


def seed_sample_documents(target: RAGPipeline) -> None:
    """Populate initial knowledge base documents if empty."""
    if target.documents:
        return
    for title, content in SAMPLE_DOCUMENTS:
        target.ingest_text(title=title, text=content)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seed_sample_documents(pipeline)
    yield


app = FastAPI(
    title="Cloud RAG Studio",
    description="Lightweight Retrieval-Augmented Generation API & Web UI",
    version="1.0.0",
    lifespan=lifespan,
)


class IngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "documents": len(pipeline.documents),
        "chunks": pipeline.store.chunk_count,
        "llm_mode": pipeline.llm_mode,
    }


@app.get("/api/documents")
def list_documents() -> list[dict[str, object]]:
    return [
        {
            "doc_id": d.doc_id,
            "title": d.title,
            "chunk_count": d.chunk_count,
            "char_count": d.char_count,
        }
        for d in pipeline.documents.values()
    ]


@app.post("/api/ingest")
def ingest_document(payload: IngestRequest) -> dict[str, object]:
    try:
        record = pipeline.ingest_text(title=payload.title, text=payload.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "doc_id": record.doc_id,
        "title": record.title,
        "chunk_count": record.chunk_count,
        "char_count": record.char_count,
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    filename = file.filename or "uploaded.txt"
    if not filename.lower().endswith((".txt", ".md", ".pdf")):
        raise HTTPException(
            status_code=400,
            detail="Only .txt, .md, and .pdf files are supported.",
        )
    data = await file.read()
    text = extract_text_from_bytes(filename, data)
    if not text:
        raise HTTPException(status_code=400, detail="Uploaded file contains no text.")
    record = pipeline.ingest_text(title=filename, text=text)
    return {
        "doc_id": record.doc_id,
        "title": record.title,
        "chunk_count": record.chunk_count,
        "char_count": record.char_count,
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, str]:
    if not pipeline.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id}


@app.post("/api/query")
def query_rag(payload: QueryRequest) -> dict[str, object]:
    try:
        return pipeline.query(question=payload.question, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

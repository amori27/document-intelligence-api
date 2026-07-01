from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.models import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IndexTextRequest,
    QueryRequest,
    QueryResponse,
    UploadResponse,
    generate_id,
    now_iso,
)
from app.services import generator, ingestion, retriever, vectorstore


@asynccontextmanager
async def lifespan(app: FastAPI):
    vectorstore.get_collection()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "A production-grade Retrieval-Augmented Generation (RAG) API. "
        "Upload PDFs, text files, or paste content — then ask questions "
        "in natural language. Powered by ChromaDB for vector search and "
        "Ollama for local LLM inference. Zero external API keys required."
    ),
    contact={"name": "Amir Asaad", "email": "amirasaadprog@gmail.com"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=422,
        content={"error": "Unprocessable Entity", "detail": str(exc)},
    )


@app.exception_handler(ConnectionError)
async def connection_error_handler(request: Request, exc: ConnectionError):
    return JSONResponse(
        status_code=503,
        content={"error": "Service Unavailable", "detail": str(exc)},
    )


@app.exception_handler(TimeoutError)
async def timeout_error_handler(request: Request, exc: TimeoutError):
    return JSONResponse(
        status_code=504,
        content={"error": "Gateway Timeout", "detail": str(exc)},
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health", tags=["system"])
async def health():
    stats = vectorstore.get_stats()
    ollama_ok = generator.check_ollama()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        ollama_connected=ollama_ok,
        vector_store="chromadb",
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
    )


# ---------------------------------------------------------------------------
# Upload document
# ---------------------------------------------------------------------------
@app.post("/documents/upload", response_model=UploadResponse, tags=["documents"])
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ingestion.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(ingestion.SUPPORTED_EXTENSIONS)}"
            ),
        )

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_document_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max: {settings.max_document_size_mb} MB.",
        )

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        text, content_type = ingestion.parse_document(tmp_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return _index_document(text, file.filename, content_type)


# ---------------------------------------------------------------------------
# Index text directly
# ---------------------------------------------------------------------------
@app.post("/documents/index", response_model=UploadResponse, tags=["documents"])
async def index_text(body: IndexTextRequest):
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="Text content is empty.")
    return _index_document(body.text, body.filename, "pasted")


def _index_document(text: str, filename: str, content_type: str) -> UploadResponse:
    doc_id = generate_id()
    chunks = ingestion.chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no chunks.")

    ids: list[str] = []
    metadatas: list[dict] = []
    created = now_iso()
    for idx, chunk in enumerate(chunks):
        ids.append(f"{doc_id}:chunk:{idx}")
        metadatas.append({
            "doc_id": doc_id,
            "filename": filename,
            "chunk_index": idx,
            "total_chunks": len(chunks),
            "content_type": content_type,
            "created_at": created,
        })

    vectorstore.add_chunks(chunks, ids, metadatas)

    doc_info = DocumentInfo(
        id=doc_id,
        filename=filename,
        content_type=content_type,
        chunk_count=len(chunks),
        char_count=len(text),
        created_at=now_iso(),
    )
    return UploadResponse(
        document=doc_info,
        message=f"Document indexed successfully with {len(chunks)} chunks.",
    )


# ---------------------------------------------------------------------------
# List documents
# ---------------------------------------------------------------------------
@app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
async def list_documents():
    doc_ids = vectorstore.get_document_ids()
    documents: list[DocumentInfo] = []
    for did in doc_ids:
        chunks = vectorstore.get_chunks_by_document(did)
        if not chunks:
            continue
        meta = chunks[0]["metadata"]
        total_chars = sum(len(c["text"]) for c in chunks)
        documents.append(DocumentInfo(
            id=did,
            filename=meta.get("filename", "unknown"),
            content_type=meta.get("content_type", "unknown"),
            chunk_count=len(chunks),
            char_count=total_chars,
            created_at=meta.get("created_at", ""),
        ))
    return DocumentListResponse(documents=documents, total=len(documents))


# ---------------------------------------------------------------------------
# Delete document
# ---------------------------------------------------------------------------
@app.delete("/documents/{doc_id}", response_model=DeleteResponse, tags=["documents"])
async def delete_document(doc_id: str):
    deleted = vectorstore.delete_document_chunks(doc_id)
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found.",
        )
    return DeleteResponse(
        message=f"Deleted {deleted} chunks for document '{doc_id}'.",
        deleted_doc_id=doc_id,
    )


# ---------------------------------------------------------------------------
# Query (RAG)
# ---------------------------------------------------------------------------
@app.post("/query", response_model=QueryResponse, tags=["query"])
async def query_documents(body: QueryRequest):
    try:
        chunks = retriever.retrieve(
            question=body.question,
            n_results=body.n_results,
            doc_id=body.doc_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")

    if not chunks:
        return QueryResponse(
            question=body.question,
            answer="No relevant documents found. Please index some documents first.",
            sources=[],
            total_chunks_retrieved=0,
        )

    context = retriever.format_context(chunks)

    try:
        answer = generator.generate_answer(body.question, context)
    except (ConnectionError, TimeoutError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    source_list = [
        {
            "id": c["id"],
            "text": c["text"],
            "score": c["score"],
            "metadata": c["metadata"],
        }
        for c in chunks
    ]

    return QueryResponse(
        question=body.question,
        answer=answer,
        sources=source_list,
        total_chunks_retrieved=len(chunks),
    )

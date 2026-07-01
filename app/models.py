from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="The question to ask about your documents.",
        examples=["What is the main topic of my documents?"],
    )
    n_results: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of document chunks to retrieve.",
    )
    doc_id: str | None = Field(
        default=None,
        description="Optional document ID to scope the query to a single document.",
    )


class IndexTextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=500_000,
        description="Text content to index.",
    )
    filename: str = Field(
        default="untitled.txt",
        min_length=1,
        max_length=255,
        description="Source filename for reference.",
    )


class ChunkResult(BaseModel):
    id: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[ChunkResult]
    total_chunks_retrieved: int


class DocumentInfo(BaseModel):
    id: str
    filename: str
    content_type: str = Field(
        description="File type: pdf, txt, md, or pasted."
    )
    chunk_count: int
    char_count: int
    created_at: str = Field(
        description="ISO 8601 timestamp of when the document was indexed."
    )


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total: int


class UploadResponse(BaseModel):
    document: DocumentInfo
    message: str = Field(
        description="Human-readable status message."
    )


class DeleteResponse(BaseModel):
    message: str
    deleted_doc_id: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    ollama_connected: bool
    vector_store: str
    total_documents: int
    total_chunks: int


def generate_id() -> str:
    return uuid4().hex[:12]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

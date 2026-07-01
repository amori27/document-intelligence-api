from __future__ import annotations

from typing import Any

from app.services import vectorstore


def retrieve(
    question: str,
    n_results: int = 5,
    doc_id: str | None = None,
) -> list[dict[str, Any]]:
    where = {"doc_id": doc_id} if doc_id else None
    results = vectorstore.query_similar(
        query=question,
        n_results=n_results,
        where=where,
    )
    return results


def format_context(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"].get("filename", "unknown")
        parts.append(f"[{i}] (Source: {source})\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)

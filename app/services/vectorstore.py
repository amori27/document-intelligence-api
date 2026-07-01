from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from app.core.config import settings

_client: chromadb.PersistentClient | None = None
_collection: chromadb.Collection | None = None


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        persist_dir = settings.chroma_persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=persist_dir)
    return _client


def get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection(name="documents")
    return _collection


def add_chunks(
    chunks: list[str],
    ids: list[str],
    metadatas: list[dict[str, Any]],
) -> int:
    collection = get_collection()
    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas,
    )
    return len(chunks)


def query_similar(
    query: str,
    n_results: int = 5,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    collection = get_collection()
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where,
    )
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    output: list[dict[str, Any]] = []
    for idx, doc_id in enumerate(ids):
        score = 1.0 - (distances[idx] if idx < len(distances) else 0.0)
        score = max(0.0, min(1.0, score))
        output.append({
            "id": doc_id,
            "text": documents[idx] if idx < len(documents) else "",
            "score": round(score, 4),
            "metadata": metadatas[idx] if idx < len(metadatas) else {},
        })
    return output


def delete_document_chunks(doc_id: str) -> int:
    collection = get_collection()
    ids_to_delete = collection.get(
        where={"doc_id": doc_id},
        include=[],
    ).get("ids", [])
    if ids_to_delete:
        collection.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def get_document_ids() -> list[str]:
    collection = get_collection()
    all_metadatas = collection.get(include=["metadatas"]).get("metadatas", [])
    seen: set[str] = set()
    result: list[str] = []
    for meta in all_metadatas:
        did = meta.get("doc_id", "") if meta else ""
        if did and did not in seen:
            seen.add(did)
            result.append(did)
    return result


def get_chunks_by_document(doc_id: str) -> list[dict[str, Any]]:
    collection = get_collection()
    results = collection.get(
        where={"doc_id": doc_id},
        include=["documents", "metadatas"],
    )
    ids = results.get("ids", [])
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    return [
        {
            "id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i] if i < len(metadatas) else {},
        }
        for i in range(len(ids))
    ]


def get_stats() -> dict[str, int]:
    collection = get_collection()
    count = collection.count()
    doc_ids = get_document_ids()
    return {"total_chunks": count, "total_documents": len(doc_ids)}


def reset() -> None:
    global _client, _collection
    if _client is not None:
        try:
            _client.delete_collection("documents")
        except ValueError:
            pass
    _collection = None

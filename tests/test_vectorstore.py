"""Unit tests for vector store CRUD operations."""

import pytest

from app.services.vectorstore import (
    add_chunks,
    delete_document_chunks,
    get_chunks_by_document,
    get_collection,
    get_document_ids,
    get_stats,
    query_similar,
    reset,
)


@pytest.fixture(autouse=True)
def clean_db():
    reset()
    get_collection()
    yield


class TestVectorStoreBasics:
    def test_add_and_count_chunks(self):
        count = add_chunks(
            chunks=["chunk one", "chunk two"],
            ids=["doc1:0", "doc1:1"],
            metadatas=[
                {"doc_id": "doc1", "filename": "a.txt"},
                {"doc_id": "doc1", "filename": "a.txt"},
            ],
        )
        assert count == 2
        stats = get_stats()
        assert stats["total_chunks"] == 2
        assert stats["total_documents"] == 1

    def test_get_document_ids(self):
        add_chunks(
            chunks=["hello world"],
            ids=["d1:0"],
            metadatas=[{"doc_id": "d1", "filename": "f1.txt"}],
        )
        add_chunks(
            chunks=["foo bar"],
            ids=["d2:0"],
            metadatas=[{"doc_id": "d2", "filename": "f2.txt"}],
        )
        ids = get_document_ids()
        assert "d1" in ids
        assert "d2" in ids

    def test_get_chunks_by_document(self):
        add_chunks(
            chunks=["a", "b", "c"],
            ids=["x:0", "x:1", "x:2"],
            metadatas=[
                {"doc_id": "x", "filename": "f.txt"},
                {"doc_id": "x", "filename": "f.txt"},
                {"doc_id": "x", "filename": "f.txt"},
            ],
        )
        chunks = get_chunks_by_document("x")
        assert len(chunks) == 3
        assert all(c["id"].startswith("x:") for c in chunks)

    def test_delete_document_chunks(self):
        add_chunks(
            chunks=["content"],
            ids=["del:0"],
            metadatas=[{"doc_id": "del", "filename": "f.txt"}],
        )
        deleted = delete_document_chunks("del")
        assert deleted == 1
        stats = get_stats()
        assert stats["total_chunks"] == 0

    def test_delete_nonexistent_document(self):
        deleted = delete_document_chunks("nonexistent")
        assert deleted == 0

    def test_query_similar_returns_results(self):
        add_chunks(
            chunks=[
                "The cat sat on the mat.",
                "Dogs love to play fetch.",
                "Python is a programming language.",
            ],
            ids=["q:0", "q:1", "q:2"],
            metadatas=[
                {"doc_id": "q", "filename": "f.txt"},
                {"doc_id": "q", "filename": "f.txt"},
                {"doc_id": "q", "filename": "f.txt"},
            ],
        )
        results = query_similar("kitten", n_results=2)
        assert len(results) <= 2
        for r in results:
            assert "id" in r
            assert "text" in r
            assert "score" in r
            assert isinstance(r["score"], float)

    def test_query_similar_with_where(self):
        add_chunks(
            chunks=["AI is transforming healthcare."],
            ids=["w:0"],
            metadatas=[{"doc_id": "w", "filename": "f.txt", "topic": "ai"}],
        )
        add_chunks(
            chunks=["The stock market is volatile."],
            ids=["w:1"],
            metadatas=[{"doc_id": "w", "filename": "g.txt", "topic": "finance"}],
        )
        results = query_similar("artificial intelligence", n_results=5, where={"topic": "ai"})
        assert len(results) > 0
        assert all(r["metadata"].get("topic") == "ai" for r in results)

    def test_reset_clears_everything(self):
        add_chunks(
            chunks=["hello"],
            ids=["r:0"],
            metadatas=[{"doc_id": "r", "filename": "f.txt"}],
        )
        reset()
        get_collection()
        stats = get_stats()
        assert stats["total_chunks"] == 0

    def test_multiple_documents_stats(self):
        for i in range(3):
            add_chunks(
                chunks=[f"doc {i} chunk"],
                ids=[f"multi{i}:0"],
                metadatas=[{"doc_id": f"multi{i}", "filename": f"{i}.txt"}],
            )
        stats = get_stats()
        assert stats["total_documents"] == 3
        assert stats["total_chunks"] == 3

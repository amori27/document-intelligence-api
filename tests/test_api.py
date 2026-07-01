"""Integration tests for FastAPI endpoints with mocked services."""

import io

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services import generator


@pytest.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


class TestHealthEndpoint:
    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "Document Intelligence API"
        assert "version" in data
        assert "ollama_connected" in data
        assert "total_documents" in data
        assert "total_chunks" in data


class TestIndexTextEndpoint:
    async def test_index_text_success(self, client):
        resp = await client.post(
            "/documents/index",
            json={
                "text": (
                    "Artificial intelligence is transforming the world. "
                    "Machine learning enables computers to learn from data. "
                    "Deep learning uses neural networks for complex tasks."
                ),
                "filename": "ai.txt",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["document"]["filename"] == "ai.txt"
        assert data["document"]["content_type"] == "pasted"
        assert data["document"]["chunk_count"] > 0
        assert data["document"]["char_count"] > 0
        assert "id" in data["document"]

    async def test_index_text_empty(self, client):
        resp = await client.post(
            "/documents/index",
            json={"text": "", "filename": "empty.txt"},
        )
        assert resp.status_code == 422

    async def test_index_text_blank(self, client):
        resp = await client.post(
            "/documents/index",
            json={"text": "   ", "filename": "blank.txt"},
        )
        assert resp.status_code == 400

    async def test_index_text_missing_field(self, client):
        resp = await client.post("/documents/index", json={})
        assert resp.status_code == 422


class TestUploadEndpoint:
    async def test_upload_txt_success(self, client):
        file_content = b"Hello world. This is a test document."
        resp = await client.post(
            "/documents/upload",
            files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["document"]["filename"] == "test.txt"
        assert data["document"]["content_type"] == "txt"

    async def test_upload_unsupported_type(self, client):
        file_content = b"some content"
        resp = await client.post(
            "/documents/upload",
            files={"file": ("test.docx", io.BytesIO(file_content), "application/octet-stream")},
        )
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    async def test_upload_no_file(self, client):
        resp = await client.post("/documents/upload")
        assert resp.status_code == 422


class TestListDocumentsEndpoint:
    async def test_list_documents(self, client):
        await client.post(
            "/documents/index",
            json={"text": "Some content here.", "filename": "list_test.txt"},
        )
        resp = await client.get("/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert "documents" in data
        assert "total" in data
        assert data["total"] > 0

    async def test_list_documents_empty(self, client, monkeypatch):
        def mock_empty():
            return []
        import app.services.vectorstore
        monkeypatch.setattr(app.services.vectorstore, "get_document_ids", mock_empty)
        resp = await client.get("/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0


class TestDeleteEndpoint:
    async def test_delete_existing(self, client):
        create = await client.post(
            "/documents/index",
            json={"text": "Delete me.", "filename": "del.txt"},
        )
        doc_id = create.json()["document"]["id"]
        resp = await client.delete(f"/documents/{doc_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert doc_id in data["message"]

    async def test_delete_nonexistent(self, client):
        resp = await client.delete("/documents/nonexistent")
        assert resp.status_code == 404

    async def test_delete_empty_id(self, client):
        resp = await client.delete("/documents/ ")
        assert resp.status_code == 404


class TestQueryEndpoint:
    @pytest.fixture(autouse=True)
    def mock_ollama(self, monkeypatch):
        def fake_answer(question, context):
            return f"Mock answer to: {question}"
        monkeypatch.setattr(generator, "generate_answer", fake_answer)

    async def test_query_no_documents(self, client):
        resp = await client.post(
            "/query",
            json={"question": "What is AI?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "No relevant documents found" in data["answer"]
        assert data["total_chunks_retrieved"] == 0

    async def test_query_with_indexed_docs(self, client):
        await client.post(
            "/documents/index",
            json={
                "text": (
                    "Artificial intelligence is transforming healthcare. "
                    "AI helps doctors diagnose diseases faster."
                ),
                "filename": "health.txt",
            },
        )
        resp = await client.post(
            "/query",
            json={"question": "How does AI help healthcare?", "n_results": 5},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_chunks_retrieved"] > 0
        assert len(data["sources"]) > 0
        for src in data["sources"]:
            assert "id" in src
            assert "text" in src
            assert "score" in src
            assert "metadata" in src

    async def test_query_with_doc_id_filter(self, client):
        create = await client.post(
            "/documents/index",
            json={"text": "Python is a programming language.", "filename": "py.txt"},
        )
        doc_id = create.json()["document"]["id"]
        resp = await client.post(
            "/query",
            json={"question": "programming", "doc_id": doc_id},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_chunks_retrieved"] > 0

    async def test_query_with_invalid_doc_id(self, client):
        resp = await client.post(
            "/query",
            json={"question": "test", "doc_id": "nonexistent"},
        )
        assert resp.status_code == 200
        assert resp.json()["total_chunks_retrieved"] == 0

    async def test_query_question_too_long(self, client):
        resp = await client.post(
            "/query",
            json={"question": "x" * 10001},
        )
        assert resp.status_code == 422

    async def test_query_empty_question(self, client):
        resp = await client.post(
            "/query",
            json={"question": ""},
        )
        assert resp.status_code == 422

    async def test_query_ollama_down(self, client, monkeypatch):
        def mock_generate(q, c):
            raise ConnectionError(
                "Cannot connect to Ollama at http://localhost:11434."
            )
        monkeypatch.setattr("app.services.generator.generate_answer", mock_generate)

        await client.post(
            "/documents/index",
            json={"text": "Some content here.", "filename": "test.txt"},
        )
        resp = await client.post(
            "/query",
            json={"question": "What is this about?"},
        )
        assert resp.status_code == 503
        assert "Cannot connect to Ollama" in resp.json()["detail"]

    async def test_query_n_results_bounds(self, client):
        resp = await client.post(
            "/query",
            json={"question": "test", "n_results": 100},
        )
        assert resp.status_code == 422

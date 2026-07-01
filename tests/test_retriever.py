"""Unit tests for retrieval service."""

from app.services.retriever import format_context, retrieve


class TestRetrieve:
    def test_retrieve_no_doc_id(self, monkeypatch):
        def mock_query(query, n_results, where):
            return [
                {
                    "id": "d1:0",
                    "text": "hello",
                    "score": 0.95,
                    "metadata": {"filename": "a.txt", "doc_id": "d1"},
                },
            ]
        monkeypatch.setattr("app.services.retriever.vectorstore.query_similar", mock_query)
        results = retrieve("hello", n_results=5)
        assert len(results) == 1
        assert results[0]["id"] == "d1:0"

    def test_retrieve_with_doc_id(self, monkeypatch):
        captured = {}

        def mock_query(query, n_results, where):
            captured["where"] = where
            return []
        monkeypatch.setattr("app.services.retriever.vectorstore.query_similar", mock_query)
        retrieve("test", doc_id="abc")
        assert captured["where"] == {"doc_id": "abc"}

    def test_retrieve_empty_results(self, monkeypatch):
        def mock_query(query, n_results, where):
            return []
        monkeypatch.setattr("app.services.retriever.vectorstore.query_similar", mock_query)
        results = retrieve("nothing")
        assert results == []


class TestFormatContext:
    def test_format_context_single_chunk(self):
        chunks = [{"text": "Hello", "metadata": {"filename": "test.txt"}}]
        context = format_context(chunks)
        assert "Hello" in context
        assert "test.txt" in context

    def test_format_context_multiple_chunks(self):
        chunks = [
            {"text": "First", "metadata": {"filename": "a.txt"}},
            {"text": "Second", "metadata": {"filename": "b.txt"}},
        ]
        context = format_context(chunks)
        assert "[1]" in context
        assert "[2]" in context
        assert "First" in context
        assert "Second" in context

    def test_format_context_empty(self):
        context = format_context([])
        assert context == ""

    def test_format_context_fallback_filename(self):
        chunks = [{"text": "data", "metadata": {}}]
        context = format_context(chunks)
        assert "unknown" in context

"""Unit tests for LLM generation service."""

import httpx
import pytest

from app.services.generator import build_prompt, check_ollama, generate_answer


class TestBuildPrompt:
    def test_build_prompt_includes_context_and_question(self):
        prompt = build_prompt("What is AI?", "AI is artificial intelligence.")
        assert "What is AI?" in prompt
        assert "AI is artificial intelligence." in prompt
        assert "Answer:" in prompt

    def test_build_prompt_empty_question(self):
        prompt = build_prompt("", "Some context here.")
        assert "Answer:" in prompt

    def test_build_prompt_empty_context(self):
        prompt = build_prompt("Question?", "")
        assert "Question?" in prompt
        assert "Answer:" in prompt


class TestCheckOllama:
    def test_check_ollama_connected(self, monkeypatch):
        class MockResponse:
            status_code = 200
        monkeypatch.setattr(httpx, "get", lambda url, timeout=5.0: MockResponse())
        assert check_ollama() is True

    def test_check_ollama_not_connected(self, monkeypatch):
        def _raise(*args, **kwargs):
            raise httpx.ConnectError("refused")
        monkeypatch.setattr(httpx, "get", _raise)
        assert check_ollama() is False

    def test_check_ollama_timeout(self, monkeypatch):
        def _raise(*args, **kwargs):
            raise httpx.TimeoutException("timed out")
        monkeypatch.setattr(httpx, "get", _raise)
        assert check_ollama() is False


class TestGenerateAnswer:
    def test_generate_answer_success(self, monkeypatch):
        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"response": "AI stands for Artificial Intelligence."}

        def mock_post(url, json, timeout):
            return MockResponse()

        monkeypatch.setattr(httpx, "post", mock_post)
        answer = generate_answer("What is AI?", "AI is artificial intelligence.")
        assert answer == "AI stands for Artificial Intelligence."

    def test_generate_answer_strips_whitespace(self, monkeypatch):
        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"response": "  Hello world.  "}

        def mock_post(url, json, timeout):
            return MockResponse()

        monkeypatch.setattr(httpx, "post", mock_post)
        answer = generate_answer("test", "ctx")
        assert answer == "Hello world."
        assert answer == answer.strip()

    def test_generate_answer_connection_error(self, monkeypatch):
        def mock_post(url, json, timeout):
            raise httpx.ConnectError("refused")
        monkeypatch.setattr(httpx, "post", mock_post)
        with pytest.raises(ConnectionError, match="Cannot connect to Ollama"):
            generate_answer("q", "c")

    def test_generate_answer_timeout(self, monkeypatch):
        def mock_post(url, json, timeout):
            raise httpx.TimeoutException("timed out")
        monkeypatch.setattr(httpx, "post", mock_post)
        with pytest.raises(TimeoutError, match="timed out"):
            generate_answer("q", "c")

    def test_generate_answer_http_error(self, monkeypatch):
        class MockResponse:
            def raise_for_status(self):
                raise httpx.HTTPStatusError("400", request=None, response=self)

            @property
            def status_code(self):
                return 400

            @property
            def text(self):
                return "bad request"

        def mock_post(url, json, timeout):
            return MockResponse()

        monkeypatch.setattr(httpx, "post", mock_post)
        with pytest.raises(RuntimeError, match="Ollama returned HTTP 400"):
            generate_answer("q", "c")

    def test_generate_answer_bad_json(self, monkeypatch):
        import json
        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                raise json.JSONDecodeError("not json", "", 0)

        def mock_post(url, json, timeout):
            return MockResponse()

        monkeypatch.setattr(httpx, "post", mock_post)
        with pytest.raises(RuntimeError, match="Failed to parse"):
            generate_answer("q", "c")

"""Unit tests for document parsing and chunking."""

import os
import tempfile

import pytest

from app.services.ingestion import (
    SUPPORTED_EXTENSIONS,
    _find_break,
    chunk_text,
    parse_document,
)


class TestParseDocument:
    def test_parse_txt(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello world")
            tmp = f.name
        try:
            text, ctype = parse_document(tmp)
            assert text == "Hello world"
            assert ctype == "txt"
        finally:
            os.unlink(tmp)

    def test_parse_md(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("# Title\n\nSome **bold** text.")
            tmp = f.name
        try:
            text, ctype = parse_document(tmp)
            assert "# Title" in text
            assert ctype == "md"
        finally:
            os.unlink(tmp)

    def test_parse_markdown_extension(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".markdown", delete=False) as f:
            f.write("content")
            tmp = f.name
        try:
            text, ctype = parse_document(tmp)
            assert ctype == "md"
        finally:
            os.unlink(tmp)

    def test_unsupported_extension(self):
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            tmp = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                parse_document(tmp)
        finally:
            os.unlink(tmp)

    def test_empty_file_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("   ")
            tmp = f.name
        try:
            with pytest.raises(ValueError, match="empty"):
                parse_document(tmp)
        finally:
            os.unlink(tmp)

    def test_supported_extensions_populated(self):
        assert ".pdf" in SUPPORTED_EXTENSIONS
        assert ".txt" in SUPPORTED_EXTENSIONS
        assert ".md" in SUPPORTED_EXTENSIONS


class TestChunkText:
    def test_short_text_no_chunking(self):
        chunks = chunk_text("Hello world", chunk_size=1000)
        assert len(chunks) == 1
        assert chunks[0] == "Hello world"

    def test_long_text_chunked(self):
        text = "Hello. " * 200
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1
        assert all(c for c in chunks)

    def test_chunk_overlap_present(self):
        text = "Sentence one. " * 30 + "Sentence two. " * 30
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
        if len(chunks) > 1:
            assert chunks[0] != chunks[1]

    def test_max_chunks_respected(self):
        text = "word " * 2000
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=10, max_chunks=3)
        assert len(chunks) <= 3

    def test_empty_text_returns_empty(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_chunks_dont_exceed_max_chunks_setting(self):
        text = "word " * 5000
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=5, max_chunks=10)
        assert len(chunks) <= 10

    def test_find_break_paragraph(self):
        text = "Hello world.\n\nNext paragraph."
        end = _find_break(text, 20)
        assert end > 12

    def test_find_break_sentence(self):
        text = "First sentence. Second sentence. Third."
        end = _find_break(text, 30)
        assert end > 15

    def test_find_break_no_break_point(self):
        text = "abc" * 100
        end = _find_break(text, 50, lookback=10)
        assert end == 50

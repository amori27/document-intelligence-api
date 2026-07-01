from __future__ import annotations

from pathlib import Path

from app.core.config import settings


def parse_pdf(filepath: str) -> str:
    try:
        import fitz
    except ImportError:
        raise ImportError("PyMuPDF is required for PDF parsing. Run: pip install PyMuPDF")
    doc = fitz.open(filepath)
    pages: list[str] = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text.strip())
    doc.close()
    return "\n\n".join(pages)


def parse_txt(filepath: str) -> str:
    with open(filepath, encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def parse_markdown(filepath: str) -> str:
    raw = parse_txt(filepath)
    return raw


SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


def parse_document(filepath: str) -> tuple[str, str]:
    path = Path(filepath)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    content_type = SUPPORTED_EXTENSIONS[ext]
    parsers = {
        "pdf": parse_pdf,
        "txt": parse_txt,
        "md": parse_markdown,
    }
    text = parsers[content_type](filepath)
    if not text:
        raise ValueError("Document is empty after parsing.")
    return text, content_type


def _find_break(text: str, end: int, lookback: int = 200) -> int:
    window = text[max(0, end - lookback) : end + 50]
    for sep in ["\n\n", "\n", ". ", "! ", "? "]:
        idx = window.rfind(sep, 0, len(window) - 1)
        if idx != -1:
            break_pos = max(0, end - lookback) + idx + len(sep)
            if break_pos > end:
                continue
            return break_pos
    return end


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    max_chunks: int | None = None,
) -> list[str]:
    cs = chunk_size or settings.chunk_size
    co = chunk_overlap or settings.chunk_overlap
    mc = max_chunks or settings.max_chunks_per_document

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len and len(chunks) < mc:
        end = min(start + cs, text_len)
        if end < text_len:
            break_point = _find_break(text, end)
            if break_point > start + cs // 2:
                end = break_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = end - co
        if start <= 0:
            start = end
        if start >= text_len:
            break

    return chunks

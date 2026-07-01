from __future__ import annotations

import json

import httpx

from app.core.config import settings

SYSTEM_PROMPT = (
    "You are a helpful document analyst. Answer the user's question based "
    "only on the provided context. If the context does not contain enough "
    "information to answer, say so clearly. Cite the source document names "
    "when possible. Be concise and accurate."
)


def build_prompt(question: str, context: str) -> str:
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def check_ollama() -> bool:
    try:
        resp = httpx.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=5.0,
        )
        return resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


def generate_answer(question: str, context: str) -> str:
    url = f"{settings.ollama_base_url}/api/generate"
    prompt = build_prompt(question, context)
    payload = {
        "model": settings.ollama_model,
        "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 2048,
        },
    }
    try:
        resp = httpx.post(url, json=payload, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()
    except httpx.ConnectError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {settings.ollama_base_url}. "
            "Make sure Ollama is running."
        )
    except httpx.TimeoutException:
        raise TimeoutError(
            "Ollama request timed out. The model may still be loading."
        )
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
        )
    except (json.JSONDecodeError, KeyError) as exc:
        raise RuntimeError(f"Failed to parse Ollama response: {exc}")

"""
llm.py -- Generate answers via Ollama (llama3 / mistral, fully offline).

Builds a RAG prompt from retrieved context chunks and streams the
model's response token-by-token.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import requests

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "llama3")

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based
strictly on the provided context excerpts. If the context does not contain
enough information to answer, say so clearly. Do not make up facts.

Always cite the source filename(s) at the end of your answer like:
  Sources: <file1>, <file2>
"""


def _build_prompt(context_chunks: list[str], question: str) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Chunk {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )
    return f"Context:\n{context_block}\n\nQuestion: {question}\n\nAnswer:"


class LLM:
    """
    Wrapper around Ollama's /api/chat endpoint.

    Parameters
    ----------
    model:
        Ollama model tag, e.g. "llama3", "mistral", "phi3".
    base_url:
        Base URL for the Ollama server.
    """

    def __init__(
        self,
        model: str = DEFAULT_LLM_MODEL,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(
        self,
        question: str,
        context_chunks: list[str],
        sources: list[str] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """
        Generate an answer grounded in *context_chunks*.

        Parameters
        ----------
        question:
            The user's question.
        context_chunks:
            List of retrieved text chunks used as context.
        sources:
            Corresponding source file paths (appended to prompt if given).
        stream:
            If True, return a generator that yields tokens as they arrive.
        """
        user_content = _build_prompt(context_chunks, question)
        if sources:
            unique = sorted(set(os.path.basename(s) for s in sources))
            user_content += f"\n\n(Source files: {', '.join(unique)})"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "stream": stream,
        }

        if stream:
            return self._stream(payload)
        return self._complete(payload)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _complete(self, payload: dict) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def _stream(self, payload: dict) -> Iterator[str]:
        with requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=300,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break

    def list_models(self) -> list[str]:
        """Return available model names from the Ollama server."""
        resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]

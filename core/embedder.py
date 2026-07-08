"""
embedder.py -- Embed text using nomic-embed-text via Ollama.

The same model is used for both document chunks and queries, ensuring
vectors live in the same semantic space.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import requests

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


class Embedder:
    """
    Thin wrapper around Ollama's /api/embeddings endpoint.

    Parameters
    ----------
    model:
        Name of the Ollama embedding model (default: nomic-embed-text).
    base_url:
        Base URL for the Ollama server.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._dim: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single string."""
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def embed_batch(
        self,
        texts: Sequence[str],
        show_progress: bool = True,
    ) -> list[list[float]]:
        """
        Embed a list of strings.

        Ollama's embedding endpoint processes one text at a time, so we
        iterate and optionally show a progress bar.
        """
        results: list[list[float]] = []
        iterable = texts

        if show_progress:
            try:
                from tqdm import tqdm

                iterable = tqdm(texts, desc="Embedding", unit="chunk")
            except ImportError:
                pass

        for text in iterable:
            results.append(self.embed(text))

        return results

    @property
    def dimension(self) -> int:
        """Lazily discover the embedding dimension by probing the model."""
        if self._dim is None:
            probe = self.embed("probe")
            self._dim = len(probe)
        return self._dim

    def health_check(self) -> bool:
        """Return True if Ollama is reachable and the model is available."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            # Accept both "nomic-embed-text" and "nomic-embed-text:latest"
            return any(self.model in m for m in models)
        except Exception:
            return False

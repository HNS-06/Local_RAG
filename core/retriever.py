"""
retriever.py -- Store and retrieve document chunks via LanceDB.

LanceDB is embedded (no server), persisted to .lancedb/ on disk.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import lancedb
import pyarrow as pa

from core.chunker import Chunk
from core.embedder import Embedder

DB_DIR = os.getenv("LANCEDB_DIR", str(Path(__file__).parent.parent / ".lancedb"))
TABLE_NAME = "documents"


def _build_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("vector", pa.list_(pa.float32(), list_size=dim)),
            pa.field("text", pa.string()),
            pa.field("source", pa.string()),
            pa.field("chunk_index", pa.int64()),
            pa.field("start_char", pa.int64()),
            pa.field("end_char", pa.int64()),
        ]
    )


# Kept for backward-compatible imports (e.g. tests)
SCHEMA = _build_schema(768)


@dataclass
class SearchResult:
    text: str
    source: str
    chunk_index: int
    score: float  # lower = more similar (L2 distance)


class Retriever:
    """
    Manages the LanceDB vector store.

    Parameters
    ----------
    db_dir:
        Directory where LanceDB persists its data.
    embedder:
        An :class:`Embedder` instance used to vectorise text.
    """

    def __init__(
        self,
        db_dir: str = DB_DIR,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_dir = db_dir
        self.embedder = embedder or Embedder()
        self._db = lancedb.connect(db_dir)
        self._table = self._open_or_create_table()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_or_create_table(self):
        if TABLE_NAME in self._db.table_names():
            return self._db.open_table(TABLE_NAME)
        dim = self.embedder.dimension
        schema = _build_schema(dim)
        return self._db.create_table(TABLE_NAME, schema=schema)

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        show_progress: bool = True,
    ) -> int:
        """Embed *chunks* and upsert them into the vector store.

        Returns the number of chunks added.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_batch(texts, show_progress=show_progress)

        rows = [
            {
                "vector": [float(x) for x in vec],
                "text": chunk.text,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._table.add(rows)
        return len(rows)

    def delete_source(self, source: str) -> None:
        """Remove all chunks belonging to *source* (file path)."""
        self._table.delete(f"source = '{source}'")

    def clear(self) -> None:
        """Drop and recreate the table (destructive!)."""
        self._db.drop_table(TABLE_NAME)
        self._table = self._open_or_create_table()

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Embed *query* and return the *top_k* most similar chunks."""
        query_vec = self.embedder.embed(query)
        results = self._table.search(query_vec).limit(top_k).to_list()
        return [
            SearchResult(
                text=r["text"],
                source=r["source"],
                chunk_index=r["chunk_index"],
                score=r.get("_distance", 0.0),
            )
            for r in results
        ]

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Total number of chunks in the store."""
        return self._table.count_rows()

    def list_sources(self) -> list[str]:
        """Unique source files in the store."""
        rows = self._table.to_arrow().column("source").to_pylist()
        return sorted(set(rows))

"""Tests for the retriever schema and data classes (no Ollama needed)."""

from __future__ import annotations

import pyarrow as pa

from core.retriever import SCHEMA, SearchResult


class TestSchema:
    def test_has_expected_fields(self):
        field_names = [f.name for f in SCHEMA]
        assert "vector" in field_names
        assert "text" in field_names
        assert "source" in field_names
        assert "chunk_index" in field_names
        assert "start_char" in field_names
        assert "end_char" in field_names

    def test_uses_int64_for_offsets(self):
        """Ensure offsets use int64 to avoid overflow on large documents."""
        for field_name in ("chunk_index", "start_char", "end_char"):
            field = SCHEMA.field(field_name)
            assert field.type == pa.int64(), f"{field_name} should be int64"


class TestSearchResult:
    def test_dataclass_creation(self):
        r = SearchResult(text="t", source="s", chunk_index=0, score=0.5)
        assert r.text == "t"
        assert r.score == 0.5

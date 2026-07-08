"""Tests for the LLM prompt builder (no Ollama required)."""

from __future__ import annotations

from core.llm import _build_prompt


class TestBuildPrompt:
    def test_contains_all_chunks(self):
        chunks = ["First chunk text.", "Second chunk text."]
        prompt = _build_prompt(chunks, "What is this?")
        assert "First chunk text." in prompt
        assert "Second chunk text." in prompt

    def test_contains_question(self):
        prompt = _build_prompt(["ctx"], "What is 2+2?")
        assert "What is 2+2?" in prompt

    def test_chunk_numbering(self):
        chunks = ["A", "B", "C"]
        prompt = _build_prompt(chunks, "q")
        assert "[Chunk 1]" in prompt
        assert "[Chunk 2]" in prompt
        assert "[Chunk 3]" in prompt

    def test_empty_chunks(self):
        prompt = _build_prompt([], "q")
        assert "Question: q" in prompt

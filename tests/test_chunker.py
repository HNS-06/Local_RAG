"""Tests for the chunker module."""

from __future__ import annotations

import pytest

from core.chunker import Chunk, chunk_file, chunk_text, iter_chunks_from_dir


class TestChunkText:
    def test_returns_list_of_chunks(self):
        result = chunk_text("Hello world", source="test.txt")
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(c, Chunk) for c in result)

    def test_chunk_size_respected(self):
        text = "word " * 500  # 2500 chars
        chunks = chunk_text(text, source="big.txt", chunk_size=256, overlap=32)
        for c in chunks:
            assert len(c.text) <= 256 + 32  # allow slight overlap overflow

    def test_source_propagated(self):
        chunks = chunk_text("Hello", source="myfile.txt")
        assert all(c.source == "myfile.txt" for c in chunks)

    def test_chunk_indices_sequential(self):
        chunks = chunk_text("Hello world. " * 100, source="seq.txt")
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_empty_text_returns_empty(self):
        chunks = chunk_text("", source="empty.txt")
        assert chunks == []

    def test_single_chunk_for_short_text(self):
        text = "Short."
        chunks = chunk_text(text, source="short.txt")
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_overlap_produces_repeated_text(self):
        text = "A" * 200 + "\n\n" + "B" * 200 + "\n\n" + "C" * 200
        chunks = chunk_text(text, source="overlap.txt", chunk_size=256, overlap=50)
        if len(chunks) >= 2:
            # Some text from end of chunk 0 should appear in chunk 1
            tail = chunks[0].text[-50:]
            assert tail in chunks[1].text or chunks[0].text[-20:] in chunks[1].text


class TestChunkFile:
    def test_txt_file(self, sample_txt):
        chunks = chunk_file(sample_txt)
        assert len(chunks) >= 1
        assert chunks[0].source == str(sample_txt)

    def test_md_file(self, sample_md):
        chunks = chunk_file(sample_md)
        assert len(chunks) >= 1

    def test_unsupported_extension(self, tmp_dir):
        path = tmp_dir / "data.csv"
        path.write_text("a,b,c\n1,2,3\n")
        with pytest.raises(ValueError, match="Unsupported file type"):
            chunk_file(path)

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            chunk_file("/nonexistent/file.txt")


class TestIterChunksFromDir:
    def test_yields_chunks_from_multiple_files(self, tmp_dir):
        (tmp_dir / "a.txt").write_text("File A content. " * 20)
        (tmp_dir / "b.txt").write_text("File B content. " * 20)
        chunks = list(iter_chunks_from_dir(tmp_dir))
        assert len(chunks) >= 2
        sources = {c.source for c in chunks}
        assert len(sources) == 2

    def test_skips_unsupported_files(self, tmp_dir):
        (tmp_dir / "data.csv").write_text("a,b,c\n")
        (tmp_dir / "info.txt").write_text("Some info. " * 10)
        chunks = list(iter_chunks_from_dir(tmp_dir))
        assert all("info.txt" in c.source for c in chunks)

    def test_empty_directory(self, tmp_dir):
        chunks = list(iter_chunks_from_dir(tmp_dir))
        assert chunks == []

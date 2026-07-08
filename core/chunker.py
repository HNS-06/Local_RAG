"""
chunker.py -- Split documents into overlapping chunks for embedding.

Supports: PDF, Markdown, TXT, DOCX
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str  # original file path
    chunk_index: int
    start_char: int
    end_char: int


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return "\n\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        raise ImportError("Install pdfplumber: pip install pdfplumber") from None


def _read_docx(path: Path) -> str:
    try:
        from docx import Document

        doc = Document(path)
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx") from None


def _read_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _read_pdf(path)
    elif ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx":
        return _read_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _clean_text(text: str) -> str:
    """Normalise whitespace; collapse blank lines."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split *text* into overlapping chunks of roughly *chunk_size* characters.

    Tries to break on paragraph/sentence boundaries for cleaner chunks.
    """
    text = _clean_text(text)
    chunks: list[Chunk] = []

    # Prefer splitting on double-newlines (paragraphs), then sentences.
    separators = ["\n\n", "\n", ". ", " "]

    def _split(t: str, sep: str) -> list[str]:
        parts = t.split(sep)
        merged: list[str] = []
        buf = ""
        for part in parts:
            candidate = buf + sep + part if buf else part
            if len(candidate) <= chunk_size:
                buf = candidate
            else:
                if buf:
                    merged.append(buf)
                buf = part
        if buf:
            merged.append(buf)
        return merged

    # Use the first separator that produces pieces <= chunk_size
    raw_pieces: list[str] = [text]
    for sep in separators:
        if all(len(p) <= chunk_size for p in raw_pieces):
            break
        new_pieces: list[str] = []
        for piece in raw_pieces:
            if len(piece) <= chunk_size:
                new_pieces.append(piece)
            else:
                new_pieces.extend(_split(piece, sep))
        raw_pieces = new_pieces

    # Merge small pieces and add overlap
    pos = 0
    idx = 0
    window: list[str] = []
    window_len = 0

    for piece in raw_pieces:
        piece = piece.strip()
        if not piece:
            continue
        if window_len + len(piece) > chunk_size and window:
            chunk_text_str = " ".join(window)
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    source=source,
                    chunk_index=idx,
                    start_char=pos,
                    end_char=pos + len(chunk_text_str),
                )
            )
            pos += len(chunk_text_str)
            idx += 1
            # Carry overlap from the end of the current window
            overlap_text = chunk_text_str[-overlap:] if overlap else ""
            window = [overlap_text] if overlap_text else []
            window_len = len(overlap_text)

        window.append(piece)
        window_len += len(piece) + 1  # +1 for space

    if window:
        chunk_text_str = " ".join(window)
        chunks.append(
            Chunk(
                text=chunk_text_str,
                source=source,
                chunk_index=idx,
                start_char=pos,
                end_char=pos + len(chunk_text_str),
            )
        )

    return chunks


def chunk_file(
    path: str | Path,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """Load a file and return its chunks."""
    path = Path(path)
    text = _read_file(path)
    return chunk_text(text, source=str(path), chunk_size=chunk_size, overlap=overlap)


def iter_chunks_from_dir(
    directory: str | Path,
    chunk_size: int = 512,
    overlap: int = 64,
    extensions: tuple[str, ...] = (".pdf", ".md", ".txt", ".docx"),
) -> Iterator[Chunk]:
    """Recursively yield chunks from all supported files in *directory*."""
    directory = Path(directory)
    for file in sorted(directory.rglob("*")):
        if file.suffix.lower() in extensions and file.is_file():
            try:
                yield from chunk_file(file, chunk_size=chunk_size, overlap=overlap)
            except Exception as exc:
                print(f"[chunker] Skipping {file}: {exc}")

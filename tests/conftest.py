"""Shared test fixtures."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


@pytest.fixture()
def tmp_dir():
    """Provide a temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture()
def sample_txt(tmp_dir):
    """Create a sample .txt file and return its path."""
    path = tmp_dir / "sample.txt"
    path.write_text(
        "This is a test document.\n\n"
        "It has multiple paragraphs.\n\n"
        "Each paragraph contains some text for chunking tests.\n\n"
        "The quick brown fox jumps over the lazy dog. "
        "This sentence is deliberately long to test chunking boundaries.",
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def sample_md(tmp_dir):
    """Create a sample .md file and return its path."""
    path = tmp_dir / "sample.md"
    path.write_text(
        "# Heading\n\n"
        "Some markdown content here.\n\n"
        "## Subheading\n\n"
        "More content under the subheading.\n",
        encoding="utf-8",
    )
    return path

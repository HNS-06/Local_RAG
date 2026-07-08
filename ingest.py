#!/usr/bin/env python3
"""
ingest.py -- Add documents to the local-RAG knowledge base.

Usage examples:
    python -m ingest data/report.pdf
    python -m ingest data/                      # ingest entire folder
    python -m ingest data/ --chunk-size 256 --overlap 32
    python -m ingest data/report.pdf --delete   # remove from index
    python -m ingest --list                     # show indexed sources
    python -m ingest --clear                    # wipe the whole index
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.chunker import chunk_file, iter_chunks_from_dir
from core.embedder import Embedder
from core.retriever import Retriever


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ingest documents into the local-RAG vector store.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help="File(s) or director(ies) to ingest.",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Max characters per chunk (default: 512).",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=64,
        help="Overlap characters between consecutive chunks (default: 64).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Ollama embedding model (default: nomic-embed-text).",
    )
    p.add_argument(
        "--db-dir",
        default=None,
        help="LanceDB directory (default: .lancedb/).",
    )
    p.add_argument(
        "--delete",
        action="store_true",
        help="Remove the given paths from the index instead of adding them.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all indexed source files and exit.",
    )
    p.add_argument(
        "--clear",
        action="store_true",
        help="Wipe the entire vector store and exit.",
    )
    return p


def _make_retriever(args: argparse.Namespace) -> Retriever:
    kwargs: dict = {}
    if args.db_dir:
        kwargs["db_dir"] = args.db_dir
    if args.model:
        kwargs["embedder"] = Embedder(model=args.model)
    return Retriever(**kwargs)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    retriever = _make_retriever(args)

    # -- list ----------------------------------------------------------------
    if args.list:
        sources = retriever.list_sources()
        if not sources:
            print("Index is empty.")
        else:
            print(f"{len(sources)} source(s) in the index:")
            for s in sources:
                print(f"  {s}")
        return

    # -- clear ---------------------------------------------------------------
    if args.clear:
        confirm = input("This will delete ALL indexed data. Type 'yes' to confirm: ")
        if confirm.strip().lower() == "yes":
            retriever.clear()
            print("Index cleared.")
        else:
            print("Aborted.")
        return

    # -- delete --------------------------------------------------------------
    if args.delete:
        if not args.paths:
            parser.error("--delete requires at least one PATH.")
        for raw in args.paths:
            path = str(Path(raw).resolve())
            retriever.delete_source(path)
            print(f"Deleted: {path}")
        return

    # -- ingest --------------------------------------------------------------
    if not args.paths:
        parser.print_help()
        return

    # Health-check Ollama before spending time chunking
    embedder = retriever.embedder
    if not embedder.health_check():
        print(
            f"[error] Cannot reach Ollama at {embedder.base_url} "
            f"or model '{embedder.model}' is not available.\n"
            "Make sure Ollama is running and the model is pulled:\n"
            f"  ollama pull {embedder.model}"
        )
        sys.exit(1)

    total_chunks = 0
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            print(f"Scanning directory: {path}")
            chunks = list(
                iter_chunks_from_dir(
                    path,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                )
            )
        elif path.is_file():
            print(f"Processing file: {path}")
            chunks = chunk_file(path, chunk_size=args.chunk_size, overlap=args.overlap)
        else:
            print(f"[warn] Not found, skipping: {path}")
            continue

        if not chunks:
            print(f"  No chunks produced from {path}.")
            continue

        print(f"  {len(chunks)} chunk(s) -> embedding & storing ...")
        added = retriever.add_chunks(chunks)
        total_chunks += added
        print(f"  [OK] {added} chunk(s) added.")

    print(f"\nDone. Total chunks in store: {retriever.count()}")


if __name__ == "__main__":
    main()

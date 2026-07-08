#!/usr/bin/env python3
"""
query.py -- Ask questions against your local-RAG knowledge base.

Usage examples:
    python -m query "What is the refund policy?"
    python -m query "Summarise chapter 3" --top-k 8
    python -m query "Explain X" --llm-model mistral --stream
    python -m query --interactive          # REPL mode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.embedder import Embedder
from core.llm import LLM
from core.retriever import Retriever


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Query the local-RAG knowledge base.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "question",
        nargs="?",
        help="Question to answer (omit for --interactive mode).",
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of context chunks to retrieve (default: 5).",
    )
    p.add_argument(
        "--embed-model",
        default=None,
        help="Ollama embedding model (default: nomic-embed-text).",
    )
    p.add_argument(
        "--llm-model",
        default=None,
        help="Ollama LLM model (default: llama3).",
    )
    p.add_argument(
        "--db-dir",
        default=None,
        help="LanceDB directory (default: .lancedb/).",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="Stream the LLM response token-by-token.",
    )
    p.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print the retrieved chunks before the answer.",
    )
    p.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Launch an interactive REPL.",
    )
    return p


def _make_components(args: argparse.Namespace) -> tuple[Retriever, LLM]:
    r_kwargs: dict = {}
    if args.db_dir:
        r_kwargs["db_dir"] = args.db_dir
    if args.embed_model:
        r_kwargs["embedder"] = Embedder(model=args.embed_model)

    llm_kwargs: dict = {}
    if args.llm_model:
        llm_kwargs["model"] = args.llm_model

    return Retriever(**r_kwargs), LLM(**llm_kwargs)


def _check_ollama(embedder: Embedder) -> bool:
    """Return True if Ollama is reachable."""
    if not embedder.health_check():
        print(
            f"[error] Cannot reach Ollama at {embedder.base_url} "
            f"or model '{embedder.model}' is not available.\n"
            "Make sure Ollama is running and the model is pulled:\n"
            f"  ollama pull {embedder.model}"
        )
        return False
    return True


def _answer(
    question: str,
    retriever: Retriever,
    llm: LLM,
    top_k: int,
    stream: bool,
    show_chunks: bool,
) -> None:
    results = retriever.search(question, top_k=top_k)

    if not results:
        print("[no results] The index appears to be empty. Run ingest first.")
        return

    if show_chunks:
        print("\n-- Retrieved chunks " + "-" * 40)
        for i, r in enumerate(results, 1):
            src = Path(r.source).name
            print(f"\n[{i}] {src}  (score: {r.score:.4f})")
            print(r.text[:300] + ("..." if len(r.text) > 300 else ""))
        print("\n-- Answer " + "-" * 48 + "\n")

    context_texts = [r.text for r in results]
    sources = [r.source for r in results]

    if stream:
        for token in llm.answer(question, context_texts, sources, stream=True):
            print(token, end="", flush=True)
        print()  # newline after streaming
    else:
        answer = llm.answer(question, context_texts, sources, stream=False)
        print(answer)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if not args.question and not args.interactive:
        parser.print_help()
        return

    retriever, llm = _make_components(args)

    # Verify Ollama is reachable before proceeding
    if not _check_ollama(retriever.embedder):
        sys.exit(1)

    if args.interactive:
        print("local-RAG interactive mode  (type 'exit' or Ctrl-C to quit)\n")
        while True:
            try:
                question = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break
            if question.lower() in {"exit", "quit", "q"}:
                print("Bye!")
                break
            if not question:
                continue
            print()
            _answer(
                question,
                retriever=retriever,
                llm=llm,
                top_k=args.top_k,
                stream=args.stream,
                show_chunks=args.show_chunks,
            )
            print()
    else:
        _answer(
            args.question,
            retriever=retriever,
            llm=llm,
            top_k=args.top_k,
            stream=args.stream,
            show_chunks=args.show_chunks,
        )


if __name__ == "__main__":
    main()

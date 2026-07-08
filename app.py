#!/usr/bin/env python3
"""
app.py -- Gradio web UI for local-RAG.

Launch: python -m app
Then open http://localhost:7860 in your browser.
"""

from __future__ import annotations

import gradio as gr

from core.chunker import chunk_file
from core.llm import LLM
from core.retriever import Retriever

# -- Shared singletons --------------------------------------------------------
_retriever: Retriever | None = None
_llm: LLM | None = None


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def _get_llm(model: str) -> LLM:
    global _llm
    if _llm is None or _llm.model != model:
        _llm = LLM(model=model)
    return _llm


# -- Gradio handlers ----------------------------------------------------------


def ingest_files(files: list, chunk_size: int, overlap: int) -> str:
    """Called when the user uploads files via the UI."""
    if not files:
        return "No files uploaded."

    retriever = _get_retriever()
    total = 0
    log_lines = []

    for file in files:
        # Gradio provides a TemporaryFile wrapper; resolve to the original name
        # and copy to a stable path so the chunker can read it reliably.
        import shutil
        import tempfile

        original_name = file.name
        suffix = "." + original_name.rsplit(".", 1)[-1] if "." in original_name else ""
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copy2(original_name, tmp.name)
            tmp_path = tmp.name

        try:
            from pathlib import Path

            path = Path(tmp_path)
            chunks = chunk_file(path, chunk_size=chunk_size, overlap=overlap)
            # Overwrite the source field with the original filename so the
            # index stores a human-readable name rather than a temp path.
            for chunk in chunks:
                chunk.source = Path(original_name).name
            added = retriever.add_chunks(chunks, show_progress=False)
            total += added
            log_lines.append(f"[OK] {Path(original_name).name}  ->  {added} chunks")
        except Exception as exc:
            log_lines.append(f"[FAIL] {Path(original_name).name}  ->  {exc}")
        finally:
            from pathlib import Path as _P

            _P(tmp_path).unlink(missing_ok=True)

    log_lines.append(f"\nTotal chunks in store: {retriever.count()}")
    return "\n".join(log_lines)


def query_rag(
    question: str,
    history: list[tuple[str, str]],
    top_k: int,
    llm_model: str,
    show_chunks: bool,
) -> tuple[list[tuple[str, str]], str]:
    """Called when the user submits a question."""
    if not question.strip():
        return history, ""

    retriever = _get_retriever()
    llm = _get_llm(llm_model)

    results = retriever.search(question, top_k=top_k)
    if not results:
        answer = "Warning: The index is empty. Please ingest some documents first."
        return [*history, (question, answer)], ""

    context_texts = [r.text for r in results]
    sources = [r.source for r in results]

    answer = llm.answer(question, context_texts, sources, stream=False)

    if show_chunks:
        chunk_info = "\n\n---\n**Retrieved chunks:**\n" + "\n".join(
            f"- `{r.source}` (score: {r.score:.4f}): {r.text[:120]}..." for r in results
        )
        answer += chunk_info

    return [*history, (question, answer)], ""


def list_sources() -> str:
    sources = _get_retriever().list_sources()
    if not sources:
        return "Index is empty."
    return f"{len(sources)} source(s):\n" + "\n".join(f"  - {s}" for s in sources)


def clear_index() -> str:
    _get_retriever().clear()
    return "[OK] Index cleared."


# -- UI layout -----------------------------------------------------------------

CUSTOM_CSS = """
.gradio-container { max-width: 960px; margin: 0 auto; }
.chunk-log { font-family: monospace; font-size: 0.85rem; }
"""


def _build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="local-RAG",
        theme=gr.themes.Soft(primary_hue="teal"),
        css=CUSTOM_CSS,
    ) as demo:
        gr.Markdown(
            "# \U0001f5c2\ufe0f local-RAG\n"
            "**Fully offline** document Q&A -- powered by Ollama + LanceDB."
        )

        with gr.Tabs():
            # -- Chat tab ------------------------------------------------
            with gr.Tab("\U0001f4ac Chat"):
                chatbot = gr.Chatbot(height=460, label="Conversation")
                with gr.Row():
                    question_box = gr.Textbox(
                        placeholder="Ask a question about your documents \u2026",
                        label="Question",
                        scale=6,
                    )
                    submit_btn = gr.Button("Ask", variant="primary", scale=1)

                with gr.Accordion("Options", open=False):
                    top_k_slider = gr.Slider(1, 20, value=5, step=1, label="Top-K chunks")
                    llm_model_box = gr.Textbox(value="llama3", label="LLM model (Ollama tag)")
                    show_chunks_cb = gr.Checkbox(label="Show retrieved chunks in answer")

                submit_btn.click(
                    query_rag,
                    inputs=[question_box, chatbot, top_k_slider, llm_model_box, show_chunks_cb],
                    outputs=[chatbot, question_box],
                )
                question_box.submit(
                    query_rag,
                    inputs=[question_box, chatbot, top_k_slider, llm_model_box, show_chunks_cb],
                    outputs=[chatbot, question_box],
                )

            # -- Ingest tab ----------------------------------------------
            with gr.Tab("\U0001f4e5 Ingest"):
                gr.Markdown("Upload PDF, Markdown, TXT, or DOCX files to add them to the index.")
                file_upload = gr.File(
                    label="Documents",
                    file_count="multiple",
                    file_types=[".pdf", ".md", ".txt", ".docx"],
                )
                with gr.Row():
                    chunk_size_sl = gr.Slider(
                        64, 2048, value=512, step=64, label="Chunk size (chars)"
                    )
                    overlap_sl = gr.Slider(0, 512, value=64, step=16, label="Overlap (chars)")
                ingest_btn = gr.Button("Ingest", variant="primary")
                ingest_log = gr.Textbox(label="Ingest log", lines=8, elem_classes="chunk-log")

                ingest_btn.click(
                    ingest_files,
                    inputs=[file_upload, chunk_size_sl, overlap_sl],
                    outputs=ingest_log,
                )

            # -- Index info tab ------------------------------------------
            with gr.Tab("\U0001f5c3\ufe0f Index"):
                refresh_btn = gr.Button("Refresh source list")
                sources_box = gr.Textbox(label="Indexed sources", lines=12)
                clear_btn = gr.Button("\u26a0\ufe0f Clear entire index", variant="stop")
                clear_msg = gr.Textbox(label="", lines=1)

                refresh_btn.click(list_sources, outputs=sources_box)
                clear_btn.click(clear_index, outputs=clear_msg)

    return demo


def main() -> None:
    demo = _build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()

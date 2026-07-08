<<<<<<< HEAD
# Local_RAG
=======
# local-RAG

A fully **offline** Retrieval-Augmented Generation (RAG) system.
Ask questions against your own documents -- no cloud, no API keys.

```
Documents (PDF / MD / TXT / DOCX)
        |
        v
   [Chunker]  ->  split with overlap
        |
        v
   [Embedder]  nomic-embed-text via Ollama
        |
        v
 [Vector store]  LanceDB -- embedded, no server needed
        |
        v  (ANN search -- top-k chunks)
   [Ollama LLM]  llama3 / mistral -- fully offline
        |
        v
 [Prompt builder]  context + user question  ->  answer
```

---

## Prerequisites

| Tool | Install |
|------|---------|
| Python 3.10+ | https://python.org |
| Ollama | https://ollama.ai |

Pull the required models once:

```bash
ollama pull nomic-embed-text   # embedding model
ollama pull llama3             # or: mistral, phi3, gemma, ...
```

---

## Quick-start

```bash
# 1. Clone / download the project
cd local-rag

# 2. Install in editable mode (recommended)
pip install -e ".[web,dev]"

# 3. Drop your documents into data/
cp ~/my-docs/*.pdf data/

# 4. Ingest (embed + store)
python -m ingest data/

# 5. Query from the CLI
python -m query "What is the main conclusion of the report?"

# 6. (Optional) launch the web UI
python -m app          # -> http://localhost:7860
```

### Alternative: install without `pip install -e`

```bash
pip install -r requirements.txt
```

---

## CLI reference

### ingest

```
python -m ingest <path> [<path> ...] [options]

Positional:
  PATH               File(s) or directory to ingest

Options:
  --chunk-size INT   Characters per chunk (default: 512)
  --overlap INT      Overlap between chunks (default: 64)
  --model STR        Embedding model tag (default: nomic-embed-text)
  --db-dir PATH      LanceDB directory (default: .lancedb/)
  --delete           Remove the given sources from the index
  --list             Show all indexed sources
  --clear            Wipe the entire index
```

### query

```
python -m query "your question" [options]

Options:
  --top-k INT        Chunks to retrieve (default: 5)
  --embed-model STR  Embedding model (default: nomic-embed-text)
  --llm-model STR    LLM model tag (default: llama3)
  --stream           Stream tokens as they are generated
  --show-chunks      Print retrieved chunks before the answer
  --interactive, -i  Interactive REPL mode
```

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run linter and formatter
ruff check .
ruff format .

# Run tests
pytest
```

---

## Project layout

```
local-rag/
├── pyproject.toml       # Package metadata & tool config
├── ingest.py            # CLI -- add documents
├── query.py             # CLI -- ask questions
├── app.py               # Gradio web UI
├── core/
│   ├── __init__.py
│   ├── chunker.py       # Split files into overlapping chunks
│   ├── embedder.py      # nomic-embed-text via Ollama
│   ├── retriever.py     # LanceDB vector store (read + write)
│   └── llm.py           # Ollama LLM with RAG prompt builder
├── tests/
│   ├── test_chunker.py
│   ├── test_llm.py
│   └── test_retriever.py
├── data/                # Put your documents here
├── .lancedb/            # Auto-created vector store
├── LICENSE
└── README.md
```

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `LLM_MODEL` | `llama3` | Generation model |
| `LANCEDB_DIR` | `.lancedb/` | Vector store path |

---

## Supported file types

| Extension | Parser |
|-----------|--------|
| `.pdf` | pdfplumber |
| `.md` | built-in |
| `.txt` | built-in |
| `.docx` | python-docx |

---

## License

MIT -- see [LICENSE](LICENSE).
>>>>>>> eb55d2b (Intial Commit)

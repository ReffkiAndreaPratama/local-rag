# Local RAG

**Chat with your own documents - locally, privately, with zero dependencies.**

Ask questions about your PDF / Markdown / TXT files and get answers from a local model via
[Ollama](https://ollama.com), with hybrid retrieval (embeddings + TF-IDF). Written with the
Python standard library only - no LangChain, no vector database, no cloud.

```
documents ──► text extraction ──► chunks ──► TF-IDF + embedding index (JSON)
                                              │
question ──► find most relevant chunks ◄──────┘   (hybrid: 70% embedding + 30% TF-IDF)
                │
                ▼
      local model (Ollama) answers using the context
```

![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-success)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Why this one?

- **Standard library only.** Everything is one `rag.py` file - easy to read, audit and modify.
- **Hybrid retrieval that works without a GPU.** If your Ollama build has no embeddings
  endpoint, `index --embed` falls back to a local subword embedding (hashed character
  n-grams, 512 dimensions) that already understands Indonesian morphology
  (`memasak` ~ `masakan`) without any model.
- **Useful even without an LLM.** `ask --no-llm` just shows the most relevant document
  excerpts - a fast mini search engine for your notes.
- **Fully offline.** Nothing leaves your machine.

## Requirements

- Python 3.8+ (no packages required)
- [Ollama](https://ollama.com) with at least one model, for generated answers (optional)
- `pypdf` (or `PyPDF2`) only if you want to index PDF files

## Quick start

```powershell
# 1. index a folder of documents (recursive)
python rag.py index "C:\Users\me\Documents\notes"

# ...with embeddings for smarter search
python rag.py index "C:\Users\me\Documents\notes" --embed

# 2. ask questions
python rag.py ask "what is the project budget?"

# without an LLM - just the most relevant excerpts
python rag.py ask "fried rice recipe" --no-llm

# force plain TF-IDF retrieval
python rag.py ask "fried rice recipe" --no-embed

# inspect the index
python rag.py list
```

The index is stored in `rag_index.json` next to the script (or `--db <path>`).

## Web UI (ask from your phone)

```powershell
python rag_server.py         # http://PC-IP:8753/
```

A chat page for asking questions about the indexed documents, with sources listed
under each answer. Environment options: `RAG_DB` (index file), `PORT`, `OLLAMA_URL`.

## Options

| Option | Meaning |
| --- | --- |
| `--db rag_index.json` | index file location |
| `--top 5` | number of context chunks |
| `--model qwen2.5-coder:1.5b` | Ollama model (default: first installed model) |
| `--ollama http://127.0.0.1:11434` | Ollama server address |
| `--embed-model <name>` | embedding model for `index --embed` (default: auto) |
| `--no-llm` | no model - print the relevant excerpts |
| `--no-embed` | force TF-IDF retrieval |
| `--version` | print the version |

## Supported document formats

- `.md .txt .markdown .rst .log .json .csv` - built in
- `.pdf` - needs `pip install pypdf` (or PyPDF2); without it PDFs are skipped with a warning

## How it works

1. **Extract** text from each file (encoding auto-detection for text, `pypdf` for PDFs).
2. **Chunk** it (~900 characters with 150 overlap, split on sentence/line boundaries).
3. **Index** every chunk: token counts (TF) plus document frequencies (DF) for TF-IDF, and
   optionally one embedding vector per chunk.
4. **Search**: score with TF-IDF cosine and embedding cosine, normalize both and combine
   70/30.
5. **Answer**: the top chunks are put into a prompt for the local Ollama model - or shown
   directly with `--no-llm`.

## Tests

```powershell
python -m unittest -v test_rag
```

22 tests cover chunking, tokenizing, the local embedding (determinism, normalization,
morphology similarity), index build/load, TF-IDF and hybrid search ranking, prompt
building and the CLI (`index` / `ask` / `list`, exit codes, missing index).
No Ollama is needed - everything runs offline.

## Known limitations

- The subword embedding captures word-shape similarity, **not full meaning** - "car" will
  not match "vehicle". For true semantic embeddings use an embedding model (e.g.
  `nomic-embed-text`) if your Ollama build supports embeddings.
- The index is a plain JSON file; 512-dim embeddings make it grow (~5-10 KB per chunk).
  Fine for thousands of chunks, not millions.
- Small LLMs give shallow answers; quality depends on the model you run.
- PDF extraction quality depends on the PDF (scanned pages without text are skipped).

## Roadmap

- Incremental indexing (only changed files)
- Per-file ignore patterns

## Contributing

Issues and pull requests are welcome - see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © Reffki Andrea Pratama

Bahasa Indonesia: [README.id.md](README.id.md)

# Changelog

All notable changes to Local RAG are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project uses [Semantic Versioning](https://semver.org/).

## 1.1.1 - 2026-12-06

### Fixed

- CI: run the tests on `ubuntu-latest` with the Python shipped by the runner
  (actions/setup-python has no builds for the current Ubuntu image) and on
  `windows-latest` with Python 3.12. The code still supports Python 3.8+.

## 1.1.0 - 2026-12-06

### Added

- Web UI (`rag_server.py` + `web/`): a chat page to ask questions about the indexed
  documents from a phone or PC, with sources listed under each answer.
  Environment options `RAG_DB`, `PORT`, `OLLAMA_URL`.
- Verified in the browser: question "Berapa anggaran proyek Alpha?" was answered
  "150 juta rupiah" from the indexed document with sources shown, and an empty
  question is rejected.

## 1.0.0 - 2026-12-06

First public release.

### Added

- `index <folder>` - recursive indexing of `.md .txt .markdown .rst .log .json .csv` and
  `.pdf` (with `pypdf`), chunking with overlap, TF counts and document frequencies.
- `ask "<question>"` - hybrid retrieval (70% embedding + 30% TF-IDF) then an answer from a
  local Ollama model, falling back to relevant excerpts when no model is available.
- `list` - inspect the index (files, chunk count, embedding type).
- `--embed` on `index`: tries Ollama embeddings, automatically falls back to a local
  hashed subword embedding (512 dimensions, no model or GPU needed).
- `--no-llm`, `--no-embed`, `--top`, `--model`, `--ollama`, `--db` options and `--version`.
- 22 unit/integration tests (`test_rag.py`) with no external dependencies.
- GitHub Actions CI on Ubuntu and Windows with Python 3.8 and 3.12.
- English and Indonesian documentation.

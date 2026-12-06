# Contributing

Thanks for wanting to improve Local RAG. The project is intentionally small and
dependency-free, so contributions of any size are welcome.

## Setup

1. Fork and clone the repo.
2. Install Python 3.8+ (no packages needed; `pypdf` only for PDF tests).
3. Run the tests:

   ```powershell
   python -m unittest -v test_rag
   ```

4. To try it with a model, run [Ollama](https://ollama.com) and pull one (`ollama pull qwen2.5-coder:1.5b`).

## What to work on

- Open issues labeled `good first issue` or `help wanted`.
- Bug reports should include Python version, OS, the command you ran, and the output.
- For larger features (new retrievers, UI) open an issue first so we can agree on design.

## Style

- Keep the zero-dependency rule: standard library only. Optional extras must stay optional
  and be guarded by an `ImportError` check.
- Keep `rag.py` a single readable file; pure helpers stay testable without network or files.
- Every behavior change needs a test in `test_rag.py`.
- Tests must never require Ollama or the internet.

## Pull requests

- One topic per PR with a short description of the problem and the fix.
- Update `README.md`, `README.id.md` and `CHANGELOG.md` when behavior changes.
- CI runs the tests on Ubuntu and Windows - keep both green.
- Prefer small, reviewable commits.

By contributing you agree that your work is licensed under the MIT license.

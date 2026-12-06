# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Use GitHub's private
vulnerability reporting (**Security** tab → **Report a vulnerability**), or contact the
maintainer via their GitHub profile.

Include a description, reproduction steps, affected file, and a suggested fix if possible.

## Scope and threat model

Local RAG is a local command-line tool:

- It reads documents from folders you point it at and writes a JSON index - it does not
  listen on any port.
- It talks to a local Ollama server over plain HTTP (`127.0.0.1:11434` by default).
- Indexed documents are untrusted input. Text from documents is placed into the LLM
  prompt - a malicious document could try to influence the model (prompt injection).
  Treat answers as untrusted, especially before running any command suggested by them.
- The index contains the full text of your documents - treat `rag_index.json` as sensitive
  data and never commit it (it is in `.gitignore`).

Path traversal, crashes or code execution caused by a malicious document are in scope and
welcome.

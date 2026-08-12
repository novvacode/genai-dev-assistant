# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-08-12

A correctness release. The 1.0.0 entry below described components that
existed but were not connected; this release makes the advertised behaviour
real and adds the tests that would have caught the gaps.

### Fixed
- **The RAG pipeline was not connected.** `RepositoryIndexer` wrote chunk
  metadata and stopped: nothing in the codebase called `embed_chunks`,
  `add_embeddings` or `FAISSVectorStore.save`, so the FAISS index that
  retrieval loads was never produced. Every `--repo` request failed on a
  missing file. Indexing now builds and persists the vector index.
- **`.env` was never loaded.** `load_dotenv` lived only in a module nothing
  imported, so `GROQ_API_KEY` from `.env` was always empty.
- **An unreachable Redis was still selected.** The client connects lazily, so
  construction succeeded against a dead server and every request then died
  with `ConnectionError`. The backend is now probed with `PING` at startup.
- **The OpenAI provider used a removed API.** `openai.ChatCompletion.create`
  was deleted in openai 1.0; the provider now targets the v1+ client.
- **The Ollama provider omitted `stream: false`**, so the server returned
  newline-delimited JSON and parsing failed.
- **`requests` was imported but never declared** as a dependency, so the
  Ollama provider failed on a clean install.
- **`POST /generate` took query parameters** while the README, the API docs
  and the benchmark script all sent a JSON body — the documented call
  returned 422.
- **An unsupported task returned 500.** `HTTPException` was raised inside a
  block guarded by `except Exception`, which swallowed FastAPI's control-flow
  exception.
- **`repo_path` was not validated** against `ALLOWED_ROOT`; only `file_path`
  was.
- **Chunk identity lost its directory.** The parser recorded a bare filename,
  so `api/models.py` and `core/models.py` produced colliding chunk IDs and
  identical module names.
- **Windows paths never converted to module names** — the separator
  replacement matched a literal double backslash.
- **Virtualenvs were indexed.** `venv` and tool caches are now skipped.
- **Cache keys ignored the prompt**, so a re-indexed repository kept serving
  answers built from the stale index. Keys now hash the rendered prompt.
- **Retrieval queried with the file path string** rather than anything
  describing the file, making results near-arbitrary.
- **Only ```` ```python ```` fences were stripped** from responses, leaving
  stray backticks for every other spelling.
- **The metadata header recorded `cwd`** instead of the repository indexed.
- **Stray `test_*.py` scripts at the repository root** fired a live LLM call
  during pytest collection and aborted the run.
- **Three test modules replaced `faiss`/`sentence_transformers` in
  `sys.modules` at import scope**, leaking mocks into every later test.
- **Two "import error" tests could not fail** — popping a name from
  `sys.modules` does not prevent re-import of an installed package.
- The Dockerfile's `HEALTHCHECK` invoked `curl`, absent from `python:*-slim`.

### Added
- `index` CLI command and `POST /index` endpoint.
- `info` CLI command reporting the resolved configuration.
- `GET /ready` and `GET /providers`.
- Pydantic request/response models and an explicit error→status mapping.
- Retrieved context is wrapped in a labelled block so the model can tell it
  apart from the file under work.
- Chunks are embedded with a module/symbol header, making symbol names
  searchable.
- The target file's own chunks are excluded from its retrieved context.
- `pyproject.toml` (pytest, coverage, ruff), `requirements-dev.txt`,
  `.dockerignore`, and a GitHub Actions pipeline covering tests on Linux and
  Windows across Python 3.10/3.12, lint, and a Docker build smoke test.
- 88 new tests (107 -> 195, 91% statement coverage), including an end-to-end index-then-retrieve test that runs
  against real FAISS with a deterministic stub embedder.

### Changed
- Settings are built by `load_settings()` instead of dataclass field defaults,
  which froze configuration at class-definition time.
- Providers report a clear error for missing credentials, and an unknown
  `LLM_PROVIDER` raises instead of silently falling back to Groq.
- The benchmark suite measures what it reports: the old cache hit rate was
  hardcoded to 100% and called a `cache.clear()` that did not exist.
- Dependencies are version-bounded; Docker runs as a non-root user.
- Removed the dead `app/services/llm_service.py`.

## [1.0.0] - 2026-07-04
### Added
- Complete **RAG pipeline**: scanner, parser, chunker, embedding, FAISS store, retriever, and context builder.
- **Provider abstraction** (`LLMProvider`) with concrete implementations for **Groq**, **OpenAI**, and **Ollama**.
- **Redis‑backed cache** with automatic fallback to an in‑memory cache.
- **FastAPI** wrapper exposing `/generate`, `/health` (and ready for `/ready`).
- **CLI** based on Typer, supporting optional repository‑aware generation.
- Centralized configuration (`app/config.py`).
- Comprehensive test suite (unit, integration, failure‑path) with 100% pass.
- Dockerfile and `docker‑compose.yml` for local development.
- Documentation, contribution guide, and licensing.

### Fixed
- Security: path traversal protection via `ALLOWED_ROOT` with real‑path validation.
- Uniform error handling using `LLMError` (HTTP 502 for provider failures, CLI friendly messages).
- Replaced scattered `os.getenv` calls with a single `settings` object.

### Changed
- Updated README with clear configuration table and security notes.


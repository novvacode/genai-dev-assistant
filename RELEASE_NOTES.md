# Release Notes - v1.1.0 (2026-08-12)

A correctness release. v1.0.0 shipped every component of the RAG pipeline but
never connected the last two: nothing called the embedder or wrote a FAISS
index, so repository-aware generation could not work. These notes describe
what the system does now, verified end to end.

---

## The headline fix

`RepositoryIndexer` scanned, parsed and chunked a repository, then wrote
`index.json` and stopped. `embed_chunks`, `add_embeddings` and
`FAISSVectorStore.save` had no callers anywhere in the codebase, while
retrieval tried to load a FAISS index from a path no code had ever written.
Every `--repo` invocation ended in `Index file not found`.

Indexing now owns the whole write path and produces an index that is
immediately loadable:

```bash
python main.py index /path/to/project
# Chunks 271 | Vectors 271 (dim 384) | all-MiniLM-L6-v2 | 12.9s
```

An `index` CLI command and a `POST /index` endpoint expose it. Generation
against a repository with no index now names the command to run instead of
failing on a missing file.

---

## Other defects fixed

**Configuration and caching**
- `.env` was never loaded on the CLI or API path, so `GROQ_API_KEY` was always
  empty.
- Settings were read as dataclass field defaults, freezing configuration at
  class-definition time.
- An unreachable Redis was selected anyway — the client connects lazily, so
  construction succeeded and the failure surfaced on the first request. The
  backend is probed with `PING` at startup, and cache errors degrade to a miss
  rather than failing the request.

**Providers**
- The OpenAI provider called `openai.ChatCompletion.create`, removed in
  openai 1.0.
- The Ollama provider omitted `stream: false`, so it tried to parse
  newline-delimited JSON as a single object.
- `requests` was imported but never declared as a dependency.
- An unknown `LLM_PROVIDER` silently fell back to Groq; it now raises.

**HTTP layer**
- `POST /generate` accepted query parameters while every piece of
  documentation sent a JSON body.
- An unsupported task returned 500, because `HTTPException` was raised inside
  a block guarded by `except Exception`.
- `repo_path` was never checked against `ALLOWED_ROOT`.

**Indexing correctness**
- Chunks recorded a bare filename, so `api/models.py` and `core/models.py`
  collided on chunk ID and module name.
- Windows path separators never converted to module names (the replacement
  matched a literal double backslash).
- Virtualenvs and tool caches were indexed alongside project code.
- The metadata header recorded the process working directory rather than the
  repository indexed.

**Generation quality**
- Cache keys ignored the prompt, so a re-indexed repository kept serving
  answers built from the stale index.
- Retrieval used the file *path string* as its query.
- Only ```` ```python ```` fences were stripped from responses.

---

## New in this release

- `index`, `run` and `info` CLI commands, with meaningful exit codes.
- `POST /index`, `GET /ready`, `GET /providers`.
- Pydantic schemas and an explicit error-to-status mapping (400 / 404 / 422 /
  500 / 502 / 503).
- Retrieved context is wrapped in a labelled block; chunks are embedded with a
  module and symbol header so names are searchable; the target file's own
  chunks are excluded from its context.
- `pyproject.toml`, `requirements-dev.txt`, `.dockerignore`, and GitHub
  Actions CI (tests on Linux and Windows across Python 3.10/3.12, lint, Docker
  build smoke test).

---

## Testing

**195 tests, all passing in about 15 seconds, at 91% statement coverage** — up from 107 tests of which
four failed and which could not be run at all without first deleting two
scratch scripts from the repository root that fired a live API call during
collection.

The suite is hermetic: no API keys, no Redis, no model downloads. The
indexing tests exercise the real scanner, parser, chunker, FAISS store and
retriever, substituting only a deterministic bag-of-words embedder — so the
index-then-retrieve path is genuinely covered rather than mocked away.

Three test modules had been replacing `faiss` and `sentence_transformers` in
`sys.modules` at import scope, leaking mocks into every test that ran
afterwards; two "import error" tests could not fail, because popping a name
from `sys.modules` does not stop an installed package from being re-imported.
Both are fixed.

---

## Operations

- Docker runs as a non-root user; the health check uses the interpreter rather
  than `curl`, which is not present in `python:*-slim`.
- `.dockerignore` keeps the local virtualenv and `.env` out of the build
  context — previously both were copied into the image.
- Compose mounts your working tree read-only at `/workspace` and sets
  `ALLOWED_ROOT` to match, instead of shadowing the installed application with
  the host directory.
- Dependencies carry version bounds.

---

## Known limitations

Python only. Indexing is a full rebuild with no incremental update. Chunking
is per top-level symbol, so a very large class is one chunk. Responses are not
streamed. The API is unauthenticated by design and expects a gateway in front.

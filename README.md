# GenAI Developer Productivity Assistant

Retrieval-augmented docstring, unit-test, and code-review generation for Python
repositories — with a CLI, a FastAPI service, and pluggable LLM backends.

Most AI coding helpers see one file at a time. This one indexes a whole
repository with Python's AST, retrieves the code that is actually related to
the file you are working on, and puts that in the prompt — so the output uses
your real helpers and follows your existing conventions instead of inventing
plausible-looking substitutes.

---

## How it works

```text
  index time                                query time
  ──────────                                ──────────
  repository                                target file
      │                                          │
      ▼                                          ▼
  scanner  ── walks *.py, skips venvs        build query
      │                                     (docstring + symbols)
      ▼                                          │
  parser   ── AST: functions, classes,           ▼
      │        imports, docstrings           embed query
      ▼                                          │
  chunker  ── one chunk per top-level            ▼
      │        symbol, with provenance      FAISS search ──► top-k chunks
      ▼                                          │
  embedder ── sentence-transformers              ▼
      │                                     context block
      ▼                                          │
  FAISS index (.genai_index/)  ─────────────────►│
                                                 ▼
                                        prompt ──► cache ──► LLM ──► output
                                                  (Redis or in-process)
```

Indexing writes to `<repo>/.genai_index/`. Retrieval reads from the same
place, and generation refuses to guess if the index is missing — it tells you
which command to run.

---

## Quick start

```bash
python -m venv venv && venv/Scripts/activate   # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your API key
```

Index a repository, then generate against it:

```bash
python main.py index /path/to/your/project
```

```bash
python main.py run /path/to/your/project/module.py --task review --repo /path/to/your/project
```

Check what is configured and which backends resolved:

```bash
python main.py info
```

---

## CLI

| Command | Purpose |
| ------- | ------- |
| `index REPO` | Scan, chunk, embed, and persist the search index. `--no-vectors` for a fast metadata-only pass. |
| `run FILE` | Generate output. `--task docstring\|tests\|review`, `--repo` for context, `--no-cache`, `-o FILE`, `-v`. |
| `info` | Print the resolved configuration and active backends. |

```bash
python main.py run app/services/generator.py --task tests --repo . -o tests/test_generated.py
```

Exit codes: `0` success, `1` runtime failure, `2` bad input.

---

## HTTP API

```bash
uvicorn app.api:app --reload
```

Interactive docs at `http://localhost:8000/docs`.

| Endpoint | Description |
| -------- | ----------- |
| `GET /health` | Liveness probe. |
| `GET /ready` | Readiness: resolved provider, model, cache backend. |
| `GET /providers` | Registered LLM providers. |
| `POST /index` | Build the index for a repository. |
| `POST /generate` | Generate docstrings, tests, or a review. |

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"file_path": "sample_code/calculator.py", "task": "review", "repo_path": "."}'
```

```json
{
  "result": "...",
  "task": "review",
  "file_path": "/abs/path/sample_code/calculator.py",
  "used_context": true
}
```

Status codes: `400` invalid path or missing index, `404` file not found,
`422` unsupported task, `502` provider failure, `503` no usable provider.

**Security.** The API reads only files under `ALLOWED_ROOT` (default: the
working directory); both `file_path` and `repo_path` are resolved and checked
against it. There is no authentication — put it behind a gateway before
exposing it beyond localhost.

---

## Configuration

Every setting is an environment variable, read from `.env` or the real
environment (the environment wins). See [`.env.example`](.env.example) for the
annotated list.

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `LLM_PROVIDER` | `groq` | `groq`, `openai`, or `ollama` |
| `GROQ_API_KEY` / `OPENAI_API_KEY` | — | Provider credentials |
| `GROQ_MODEL` / `OPENAI_MODEL` / `OLLAMA_MODEL` | see example | Model per provider |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `RETRIEVAL_TOP_K` | `5` | Chunks injected as context |
| `INDEX_DIRNAME` | `.genai_index` | Index directory inside a repository |
| `CACHE_ENABLED` | `1` | `0` forces the in-process cache |
| `REDIS_HOST` / `REDIS_PORT` / `CACHE_TTL` | `localhost` / `6379` / `0` | Redis cache |
| `ALLOWED_ROOT` | cwd | Directory the API may read from |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

Redis is optional. The application probes it at startup and silently falls
back to an in-process cache when it is unreachable.

---

## Docker

```bash
docker compose up --build
```

Brings up the API on port 8000 plus Redis. Your working tree is mounted
read-only at `/workspace`, and `ALLOWED_ROOT` is set to match. The embedding
model is cached in a named volume so it is downloaded once.

---

## Development

```bash
pip install -r requirements-dev.txt
pytest
```

195 tests, ~15 seconds, 91% statement coverage.

```bash
ruff check . && ruff format --check .
```

The suite is hermetic — no API keys, no Redis, no model downloads — so it runs
the same locally and in CI. GitHub Actions runs tests on Python 3.10 and 3.12
across Linux and Windows, plus lint and a Docker build smoke test.

Benchmarks measure the pipeline with the LLM stubbed out, so the numbers
reflect this code rather than a provider's queue:

```bash
python -m benchmarks.run_benchmarks --repo .
```

---

## Architecture notes

- **Provider abstraction.** `LLMProvider` has one method. Adding a backend
  means writing a subclass and adding one line to the registry in
  `app/providers/factory.py`. An unknown `LLM_PROVIDER` is an error, not a
  silent fallback — a typo should not quietly bill a different vendor.
- **Cache keys hash the rendered prompt**, not the file path. Re-indexing a
  repository changes the retrieved context, changes the prompt, and therefore
  changes the key, so a stale answer can never be served after the index moves
  on.
- **Chunk identity comes from the repository-relative path**, which keeps
  `api/models.py` and `core/models.py` distinct in the index.
- **Retrieval excludes the target file's own chunks.** That code is already in
  the prompt; repeating it as "related context" only wastes budget.
- **Heavy imports are deferred.** numpy, FAISS, and sentence-transformers load
  only when retrieval is actually used, so CLI startup stays fast.

More detail in [`docs/architecture.md`](docs/architecture.md) and
[`docs/api.md`](docs/api.md).

---

## Project layout

```text
app/
  api.py            FastAPI app: schemas, validation, error mapping
  config.py         Environment-driven settings
  cache/            Cache interface, Redis backend, in-memory fallback
  indexing/         scanner → parser → chunker → embedding → FAISS → retriever
  prompts/          Templates and retrieved-context formatting
  providers/        LLMProvider interface + Groq/OpenAI/Ollama
  services/         Generation orchestration
main.py             Typer CLI
tests/              Test suite
benchmarks/         Performance measurement
```

---

## Limitations

- Python only; the parser is built on the `ast` module.
- Indexing is a full rebuild. Incremental updates are not implemented.
- Chunking is per top-level symbol, so a very large class is a single chunk.
- Responses are not streamed.
- The API is unauthenticated by design; it expects a gateway in front.

---

## License

MIT — see [LICENSE](LICENSE).

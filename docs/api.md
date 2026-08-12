# API Reference

The service exposes a FastAPI HTTP API mirroring the CLI. An OpenAPI schema is
served at `/docs`.

Base URL: `http://localhost:8000`

---

## `GET /health`

Liveness probe. Returns while the process is serving; it performs no
dependency checks, so a container orchestrator will not restart the service
merely because Redis or a provider is down.

```json
{ "status": "ok" }
```

---

## `GET /ready`

Readiness probe. Resolves the configured provider and reports the active
backends.

```json
{
  "status": "ready",
  "provider": "GroqProvider",
  "model": "llama-3.1-8b-instant",
  "cache_backend": "InMemoryCache",
  "allowed_root": "/workspace"
}
```

* **503** — no usable LLM provider could be constructed (unknown
  `LLM_PROVIDER`, missing SDK).

---

## `GET /providers`

```json
{ "providers": ["groq", "ollama", "openai"], "configured": "groq" }
```

---

## `POST /index`

Scan, chunk, embed and persist the search index for a repository. This must
run before `repo_path` can be used with `/generate`.

**Request**

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `repo_path` | string | required | Repository to index. Must be inside `ALLOWED_ROOT`. |
| `build_vectors` | boolean | `true` | Set `false` for a metadata-only pass that skips embedding. |

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"repo_path": "/workspace"}'
```

**Response 200**

```json
{
  "repository": "/workspace",
  "scanned_files": 47,
  "parsed_files": 47,
  "failed_files": 0,
  "total_chunks": 271,
  "output_file": "/workspace/.genai_index/index.json",
  "index_dir": "/workspace/.genai_index",
  "vector_index": {
    "built": true,
    "vector_count": 271,
    "dimension": 384,
    "embedding_model": "all-MiniLM-L6-v2",
    "index_path": "/workspace/.genai_index/index"
  },
  "duration_seconds": 12.88
}
```

The first call downloads the embedding model and can take a minute; later
calls reuse the cached model.

* **400** — `repo_path` outside `ALLOWED_ROOT`, or not a directory.
* **500** — indexing failed (`IndexingError`).

---

## `POST /generate`

Generate documentation, tests, or a review for a Python file.

**Request**

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `file_path` | string | required | File to operate on. Must be inside `ALLOWED_ROOT`. |
| `task` | enum | `review` | `docstring`, `tests`, or `review`. |
| `repo_path` | string | `null` | Repository with a pre-built index; enables retrieval. |
| `use_cache` | boolean | `true` | `false` forces a fresh model call. |

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/workspace/app/config.py", "task": "docstring", "repo_path": "/workspace"}'
```

**Response 200**

```json
{
  "result": "<generated text>",
  "task": "docstring",
  "file_path": "/workspace/app/config.py",
  "used_context": true,
  "context_chunks": 5,
  "cached": false,
  "model": "llama-3.1-8b-instant"
}
```

`used_context` reports what actually happened, not what was asked for: it is
`false` when retrieval matched nothing, even if `repo_path` was supplied.
`context_chunks` gives the exact count. Retrieval deliberately excludes chunks
belonging to the target file, so requesting context for the only file in a
repository yields zero.

---

## Error mapping

| Condition | Status | Notes |
| --------- | ------ | ----- |
| Path outside `ALLOWED_ROOT` | 400 | The message names the rule, not the resolved path. |
| No index built for `repo_path` | 400 | `GenerationError`; the detail names the command to run. |
| Unknown `task` | 422 | Rejected by schema validation before any work starts. |
| File does not exist | 404 | |
| Provider failure | 502 | `LLMError`; the provider's message is passed through. |
| No usable provider (`/ready`) | 503 | |
| Anything else | 500 | Logged with a traceback server-side. |

Note that `HTTPException` is raised outside any `except Exception` block. When
it is raised inside one, FastAPI's own control-flow exception is caught and
re-reported as a 500 — which is how an unsupported task once surfaced as an
opaque server error instead of a client error.

---

## Security

* **`ALLOWED_ROOT`** — both `file_path` and `repo_path` are resolved to
  absolute paths and checked against it, so `../../etc/passwd` is rejected.
  Validating only `file_path` would still allow retrieval to be pointed at an
  arbitrary directory.
* **No authentication** — deliberately out of scope. Front the service with a
  gateway that enforces authentication and rate limiting before exposing it.
* **Secrets** — credentials come from the environment and are never echoed in
  responses; `/ready` reports provider and model names only.

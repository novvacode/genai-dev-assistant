# Architecture Overview

How the CLI, the HTTP service, the retrieval pipeline and the provider
abstraction fit together, and why the boundaries sit where they do.

---

## Component map

```mermaid
graph TD
    CLI[Typer CLI<br/>main.py] --> GEN[Generator service]
    API[FastAPI<br/>app/api.py] --> GEN

    CLI --> IDX[RepositoryIndexer]
    API --> IDX

    subgraph write["Index time"]
        IDX --> SCAN[Scanner]
        SCAN --> PARSE[AST parser]
        PARSE --> CHUNK[Chunker]
        CHUNK --> EMBED[Embedding provider]
        EMBED --> STORE[(FAISS index<br/>.genai_index/)]
        CHUNK --> META[(index.json)]
    end

    subgraph read["Query time"]
        GEN --> RETR[Retriever]
        RETR --> STORE
        RETR --> CTX[Context builder]
        CTX --> GEN
    end

    GEN --> CACHE[(Cache<br/>Redis or in-process)]
    GEN --> FACT[Provider factory]
    FACT --> LLM[Groq / OpenAI / Ollama]
```

The two halves meet at exactly one place: the index directory. Both sides
derive its location from `resolve_index_dir` in `app/indexing/indexer.py`, so
writer and reader cannot drift apart.

---

## Components

| Component | Responsibility |
| --------- | -------------- |
| `main.py` | Typer CLI: `index`, `run`, `info`. Maps failures to exit codes. |
| `app/api.py` | HTTP layer: Pydantic schemas, `ALLOWED_ROOT` validation, error→status mapping. |
| `app/services/generator.py` | Orchestration: read file, retrieve context, render prompt, check cache, call provider, clean output. |
| `app/indexing/scanner.py` | Walks a repository for `.py` files, skipping VCS dirs, virtualenvs and tool caches. |
| `app/indexing/parser.py` | `ast`-based extraction of functions, classes, imports and docstrings. |
| `app/indexing/chunker.py` | One chunk per top-level symbol, with provenance metadata. |
| `app/indexing/embedding.py` | `EmbeddingProvider` interface + sentence-transformers implementation. |
| `app/indexing/faiss_store.py` | FAISS `IndexFlatL2` plus a parallel JSON metadata file. |
| `app/indexing/retriever.py` | Embeds a query and returns ranked chunks. |
| `app/prompts/` | Task templates and the retrieved-context block. |
| `app/providers/` | `LLMProvider` interface, factory, and three backends. |
| `app/cache/` | Cache interface, Redis backend, in-process fallback. |

---

## Request flow

1. **Validate.** The API resolves `file_path` and `repo_path` and confirms both
   sit under `ALLOWED_ROOT`.
2. **Read** the target file as UTF-8.
3. **Retrieve** (only when `repo_path` is given). A query is built from the
   file's module docstring, symbol names and imports, embedded, and matched
   against the FAISS index. Chunks belonging to the target file itself are
   dropped — that code is already in the prompt.
4. **Render** the task template, wrapping any retrieved context in a labelled
   block so the model can tell reference material from the file under work.
5. **Check the cache**, keyed on a hash of the rendered prompt plus task,
   provider and model.
6. **Call the provider**, which wraps any SDK error in `LLMError`.
7. **Store and clean** — strip the code fence the model wrapped its answer in
   and return.

---

## Design decisions

**Cache keys hash the prompt, not the file.** The prompt already encodes the
file contents, the retrieved context, the task and the model. Keying on the
file path or its bytes alone means a re-indexed repository keeps serving the
answer built from the old context, which is exactly when a stale answer is
most misleading.

**Indexing owns the vector build.** Writing chunk metadata and leaving the
vector index to some other caller splits an invariant across two places. One
call produces an index that is immediately loadable; there is no valid
intermediate state where metadata exists and vectors do not — the `built:
false` reasons are explicit and reported.

**Chunk IDs derive from the repository-relative path.** Same-named modules in
different packages are extremely common (`api/models.py`, `core/models.py`).
Identifying a chunk by bare filename collides them and corrupts retrieval.

**An unknown provider is an error.** Falling back to a default turns
`LLM_PROVIDER=opneai` into silently calling a different vendor with different
costs and different data handling.

**Redis is probed, not assumed.** `redis.StrictRedis` connects lazily, so
construction succeeds against a dead server and the failure surfaces later, on
a real request. A `PING` during construction moves the decision to startup,
where the in-process fallback can take over cleanly.

**Cache failures are never request failures.** A cache exists to make things
faster; a Redis outage degrades to a miss and a regenerated response.

**Heavy imports are deferred.** numpy, FAISS and sentence-transformers are
imported inside the functions that need them, and `app/indexing/__init__.py`
resolves its exports lazily via `__getattr__` — importing any submodule
executes the package `__init__` first, so eager re-exports there would undo
every other deferral.

---

## Extending

* **New LLM backend** — subclass `LLMProvider`, implement `generate` and
  `model_name`, add one entry to `_PROVIDERS` in `app/providers/factory.py`.
* **New embedding backend** — subclass `EmbeddingProvider` and pass it to
  `RepositoryIndexer(embedding_provider=...)`. The test suite does exactly
  this to run the pipeline without downloading a model.
* **New task** — add a template in `app/prompts/templates.py`, a builder in
  `_PROMPT_BUILDERS`, and the name to `VALID_TASKS` and the API's `TaskName`.
* **Approximate search** — `FAISSVectorStore` hides the index type. Swapping
  `IndexFlatL2` for IVF or HNSW is an internal change; the public API is
  unchanged.

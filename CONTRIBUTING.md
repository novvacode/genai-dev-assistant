# Contributing to GenAI Dev Assistant

Thanks for your interest in improving this project. These guidelines keep the
codebase consistent and make changes easy to review.

## Getting started

1. **Fork and clone** the repository.
2. **Create a virtual environment** (Python 3.10 or newer):
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
3. **Install the development dependencies** (this includes the runtime ones):
   ```bash
   pip install -r requirements-dev.txt
   ```
4. **Copy the example environment file:**
   ```bash
   cp .env.example .env
   ```
   A key is only needed to make real model calls. The test suite does not use
   one.

## Running the tests

```bash
pytest
```

The suite is hermetic by design: no API keys, no Redis, and no model
downloads. An autouse fixture in `conftest.py` forces the in-memory cache and a
neutral environment, and the indexing tests substitute a deterministic
bag-of-words embedder for sentence-transformers. If a change makes a test
require network access, that is a signal to inject a fake rather than to skip
the test.

With coverage:

```bash
pytest --cov=app --cov-report=term-missing
```

## Code style

Formatting and linting are handled by [ruff](https://docs.astral.sh/ruff/),
configured in `pyproject.toml`:

```bash
ruff format . && ruff check --fix .
```

Beyond that:

* Type-annotate public functions.
* Write Google-style docstrings on anything public.
* Comment the *why*, not the *what* — especially where a non-obvious choice
  prevents a specific failure.

## Things worth knowing

* **Never mutate `sys.modules` at test-module scope.** It leaks into every
  test that runs afterwards. Use `monkeypatch.setitem` so it is undone.
* **Do not add `test_*.py` files outside `tests/`.** `pyproject.toml` limits
  collection to that directory precisely because stray scripts at the root
  once fired a live API call during collection.
* **Keep heavy imports deferred.** numpy, FAISS and sentence-transformers are
  imported inside the functions that need them so CLI startup stays fast.

## Pull requests

1. Branch from `main`.
2. Make sure `pytest` and `ruff check .` both pass.
3. Add tests for behaviour you change or add.
4. Write a commit message that explains the reasoning, not just the diff.
5. Open the PR; CI runs tests on Linux and Windows across Python 3.10 and
   3.12, plus lint and a Docker build.

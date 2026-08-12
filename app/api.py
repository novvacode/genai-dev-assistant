"""FastAPI entry point for the GenAI Developer Productivity Assistant.

Exposes repository-aware code generation over HTTP:

* ``GET  /health``   - liveness probe
* ``GET  /ready``    - readiness probe (provider + cache reachable)
* ``POST /index``    - build the search index for a repository
* ``POST /generate`` - generate docstrings, tests, or a code review
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app.cache.cache import cache
from app.config import settings
from app.providers.factory import available_providers, get_provider
from app.providers.provider import LLMError
from app.services.generator import VALID_TASKS, GenerationError, generate_detailed

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TaskName = Literal["docstring", "tests", "review"]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    """Body of a ``POST /generate`` call."""

    file_path: str = Field(
        ...,
        description="Path to the Python file, inside ALLOWED_ROOT.",
        examples=["sample_code/calculator.py"],
    )
    task: TaskName = Field(
        default="review",
        description="Which generation task to run.",
    )
    repo_path: str | None = Field(
        default=None,
        description=(
            "Repository with a pre-built index. Supplying it enables "
            "retrieval-augmented context. Build the index via POST /index."
        ),
    )
    use_cache: bool = Field(
        default=True,
        description="Set to false to bypass the cache and force a fresh call.",
    )


class GenerateResponse(BaseModel):
    """Successful ``POST /generate`` response."""

    result: str = Field(..., description="The generated output.")
    task: str = Field(..., description="Task that produced the result.")
    file_path: str = Field(..., description="File the task was run against.")
    used_context: bool = Field(
        ...,
        description=(
            "Whether repository context was actually injected. False when no "
            "repo_path was given, and also when retrieval matched nothing."
        ),
    )
    context_chunks: int = Field(
        ..., description="Number of repository code chunks included in the prompt."
    )
    cached: bool = Field(..., description="Whether the response came from the cache.")
    model: str = Field(..., description="Model that produced the result.")


class IndexRequest(BaseModel):
    """Body of a ``POST /index`` call."""

    repo_path: str = Field(..., description="Repository to index, inside ALLOWED_ROOT.")
    build_vectors: bool = Field(
        default=True,
        description=(
            "Build embeddings and the FAISS index. Set to false for a fast metadata-only pass."
        ),
    )


class HealthResponse(BaseModel):
    """Liveness response."""

    status: str


class ReadyResponse(BaseModel):
    """Readiness response."""

    status: str
    provider: str
    model: str
    cache_backend: str
    allowed_root: str


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="GenAI Developer Productivity Assistant",
    description=(
        "Retrieval-Augmented Generation assistant for Python repositories.\n\n"
        "Index a repository with `POST /index`, then pass its path as "
        "`repo_path` to `POST /generate` for repository-aware output.\n\n"
        "**Supported tasks:** `docstring`, `tests`, `review`."
    ),
    version="1.1.0",
    contact={"name": "Daksh", "url": "https://github.com/novvacode"},
    license_info={"name": "MIT License"},
)


def _validate_under_allowed_root(candidate: str, label: str) -> Path:
    """Resolve *candidate* and confirm it sits under ``ALLOWED_ROOT``.

    Args:
        candidate: The user-supplied path.
        label: Field name, used in the error message.

    Returns:
        The resolved absolute path.

    Raises:
        HTTPException: 400 if the path escapes ``ALLOWED_ROOT``.
    """
    allowed_root = Path(settings.ALLOWED_ROOT).resolve()
    resolved = Path(candidate).resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError:
        # Report the rule, not the resolved filesystem layout: echoing the
        # absolute path back would confirm directory structure to a caller
        # probing for traversal.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{label} must be inside the configured ALLOWED_ROOT.",
        ) from None
    return resolved


@app.get(
    "/health",
    tags=["System"],
    summary="Health check",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    """Liveness probe: returns as long as the process is serving."""
    return HealthResponse(status="ok")


@app.get(
    "/ready",
    tags=["System"],
    summary="Readiness check",
    response_model=ReadyResponse,
)
def ready() -> ReadyResponse:
    """Readiness probe: reports the resolved provider and cache backend.

    Raises:
        HTTPException: 503 if no usable LLM provider can be constructed.
    """
    try:
        provider = get_provider()
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return ReadyResponse(
        status="ready",
        provider=provider.__class__.__name__,
        model=provider.model_name,
        cache_backend=cache.__class__.__name__,
        allowed_root=str(Path(settings.ALLOWED_ROOT).resolve()),
    )


@app.get(
    "/providers",
    tags=["System"],
    summary="List supported LLM providers",
)
def providers() -> dict[str, Any]:
    """Return the registered provider names and the configured default."""
    return {"providers": available_providers(), "configured": settings.LLM_PROVIDER}


@app.post(
    "/index",
    tags=["Indexing"],
    summary="Build a repository search index",
    status_code=status.HTTP_200_OK,
)
def index_repository(request: IndexRequest) -> dict[str, Any]:
    """Scan, chunk, embed and index a repository.

    The index is written under ``<repo_path>/.genai_index`` and must exist
    before ``repo_path`` can be used with ``POST /generate``.

    Raises:
        HTTPException: 400 for an invalid path, 500 if indexing fails.
    """
    repo = _validate_under_allowed_root(request.repo_path, "repo_path")
    if not repo.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"repo_path is not a directory: {request.repo_path}",
        )

    from app.indexing.indexer import IndexingError, RepositoryIndexer

    try:
        indexer = RepositoryIndexer(build_vectors=request.build_vectors)
        return indexer.index_repository(repo)
    except IndexingError as exc:
        logger.exception("Indexing failed for %s", repo)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc


@app.post(
    "/generate",
    tags=["Generation"],
    summary="Generate docstrings, tests, or a code review",
    response_model=GenerateResponse,
)
def generate_endpoint(request: GenerateRequest) -> GenerateResponse:
    """Generate output for a Python source file.

    Raises:
        HTTPException: 400 for invalid input, 404 for a missing file,
            502 for provider failures, 500 otherwise.
    """
    target = _validate_under_allowed_root(request.file_path, "file_path")

    repo_path: str | None = None
    if request.repo_path:
        repo_path = str(_validate_under_allowed_root(request.repo_path, "repo_path"))

    try:
        result = generate_detailed(
            task=request.task,
            file_path=str(target),
            repo_path=repo_path,
            use_cache=request.use_cache,
        )
    except FileNotFoundError:
        # Raised outside the generic handler below so a missing file is a 404
        # rather than a 500. Note that HTTPException must never be raised
        # inside a block guarded by `except Exception`, or FastAPI's own
        # control-flow exception gets swallowed and re-reported as a 500 —
        # which is exactly how the previous version turned an unsupported
        # task into an opaque server error.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {request.file_path}",
        ) from None
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GenerationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LLMError as exc:
        logger.warning("Provider failure: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected failure handling /generate")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {exc}",
        ) from exc

    return GenerateResponse(
        result=result.text,
        task=request.task,
        file_path=str(target),
        # Report what happened, not what was requested: asking for context and
        # receiving none are different outcomes, and the caller can act on it.
        used_context=result.context_chunks > 0,
        context_chunks=result.context_chunks,
        cached=result.cached,
        model=result.model,
    )


__all__ = ["app", "VALID_TASKS"]

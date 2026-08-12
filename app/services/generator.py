"""Generation service: the orchestration layer behind the CLI and the API.

For each supported task the service reads a source file, optionally retrieves
related code from a pre-built repository index, renders a prompt, consults the
cache, and calls the configured LLM provider.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.cache.cache import cache as default_cache
from app.config import settings
from app.prompts.templates import (
    CODE_REVIEW_PROMPT,
    DOCSTRING_PROMPT,
    UNIT_TEST_PROMPT,
    format_context_block,
)
from app.providers.factory import get_provider

logger = logging.getLogger(__name__)

#: Cache used for generated responses.  Read through the module global inside
#: :func:`generate` (not captured in a local at import time) so tests and
#: callers can swap the implementation with a simple attribute assignment.
cache = default_cache

#: Tasks this service can perform.
VALID_TASKS: tuple[str, ...] = ("docstring", "tests", "review")

#: Matches an opening code fence with an optional language tag.
_OPENING_FENCE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*\n")


class GenerationError(Exception):
    """Raised when a generation request cannot be fulfilled."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def read_code(file_path: str | Path) -> str:
    """Read a source file as UTF-8 text.

    Raises:
        FileNotFoundError: If the file does not exist.
        GenerationError: If the file is not valid UTF-8.
    """
    try:
        return Path(file_path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise GenerationError(f"{file_path} is not a UTF-8 text file: {exc}") from exc


def clean_response(text: str) -> str:
    """Strip a surrounding Markdown code fence from an LLM response.

    Models wrap code in a fence regardless of instructions, and the tag varies
    (```python, ```py, or a bare ```).  Matching only the literal ```python
    left stray backticks in the output for every other spelling.
    """
    text = text.strip()
    match = _OPENING_FENCE.match(text)
    if match:
        text = text[match.end() :]
        # Only drop the closing fence if an opening one was actually removed,
        # so prose ending in a fenced example is left intact.
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    return text.strip()


def build_retrieval_query(code: str, file_path: str | Path, max_chars: int = 2000) -> str:
    """Build the natural-language query used to retrieve related code.

    The query is assembled from the module docstring, the names of the symbols
    the file defines, and its imports, falling back to the head of the source
    if the file cannot be parsed.

    The previous implementation passed the *file path string* as the query, so
    the embedding compared a path against code bodies and retrieval returned
    essentially arbitrary chunks.  Querying with what the file is *about*
    matches how the index was built.
    """
    path = Path(file_path)
    parts: list[str] = [f"Module: {path.stem}"]

    try:
        from app.indexing.parser import parse_file

        parsed = parse_file(path)
        if parsed.module_docstring:
            parts.append(parsed.module_docstring.strip())
        symbol_names = [s.name for s in parsed.symbols]
        if symbol_names:
            parts.append("Defines: " + ", ".join(symbol_names[:40]))
        if parsed.imports:
            parts.append("Imports: " + " ".join(parsed.imports[:20]))
    except Exception as exc:
        # A file that fails to parse (syntax error, partial edit) is still a
        # legitimate target for review; fall back to raw text.
        logger.debug("Falling back to raw-text query for %s: %s", path, exc)
        parts.append(code[:max_chars])

    query = "\n".join(parts).strip()
    return query[:max_chars] if query else path.name


def _retrieve_context(
    repo_path: str,
    query_file: str,
    code: str = "",
    top_k: int | None = None,
) -> str:
    """Retrieve relevant chunks for *query_file* from the index at *repo_path*.

    Heavy dependencies (FAISS, numpy, sentence-transformers) are imported
    inside the function so the non-RAG paths stay cheap.

    Raises:
        GenerationError: If no index has been built for *repo_path*.
    """
    from app.indexing.embedding import SentenceTransformerEmbeddingProvider
    from app.indexing.faiss_store import FAISSStoreError, FAISSVectorStore
    from app.indexing.indexer import resolve_index_base
    from app.indexing.retriever import Retriever
    from app.prompts.context_builder import build_context

    index_base = resolve_index_base(repo_path)
    try:
        store = FAISSVectorStore.load(index_base)
    except FAISSStoreError as exc:
        raise GenerationError(
            f"No search index found for repository {repo_path!r}. "
            f"Build one first with:  python main.py index {repo_path}  "
            f"(expected files under {index_base.parent})"
        ) from exc

    provider = SentenceTransformerEmbeddingProvider()
    retriever = Retriever(provider, store)

    query = build_retrieval_query(code, query_file)
    # Over-fetch so that dropping self-matches below still leaves top_k results.
    limit = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
    results = retriever.retrieve(query, top_k=limit + 3)

    # The target file's own code is already in the prompt; repeating it as
    # "related context" wastes the budget and biases the model toward
    # restating what it was given.
    target = str(Path(query_file).resolve())
    filtered = [r for r in results if str(Path(r.chunk.file_path)) != target][:limit]

    logger.info("Retrieved %d context chunks for %s.", len(filtered), query_file)
    return build_context(filtered)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _docstring_prompt(code: str, context: str, file_path: str) -> str:
    return DOCSTRING_PROMPT.format(context=context, code=code)


def _tests_prompt(code: str, context: str, file_path: str) -> str:
    filename = os.path.basename(file_path)
    return UNIT_TEST_PROMPT.format(
        context=context,
        code=code,
        filename=filename,
        module_name=Path(filename).stem,
    )


def _review_prompt(code: str, context: str, file_path: str) -> str:
    return CODE_REVIEW_PROMPT.format(context=context, code=code)


#: task name -> prompt builder taking ``(code, context, file_path)``.
_PROMPT_BUILDERS: dict[str, Callable[[str, str, str], str]] = {
    "docstring": _docstring_prompt,
    "tests": _tests_prompt,
    "review": _review_prompt,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationResult:
    """Model output plus what actually went into producing it.

    Attributes:
        text: The cleaned model output.
        context_chunks: Number of repository chunks injected into the prompt.
            Zero even when ``repo_path`` was given if retrieval matched
            nothing -- callers reporting "used context" need the real count,
            not merely whether retrieval was requested.
        cached: Whether the response came from the cache.
        provider: Class name of the provider consulted.
        model: Model identifier.
    """

    text: str
    context_chunks: int
    cached: bool
    provider: str
    model: str


def generate_detailed(
    task: str,
    file_path: str,
    repo_path: str | None = None,
    use_cache: bool = True,
) -> GenerationResult:
    """Run *task* against *file_path* and report how the answer was produced.

    Args:
        task: One of :data:`VALID_TASKS`.
        file_path: Path to the Python file to operate on.
        repo_path: Repository with a pre-built index, enabling retrieval.
        use_cache: Set to ``False`` to force a fresh model call.

    Returns:
        A :class:`GenerationResult`.

    Raises:
        ValueError: If *task* is not recognised.
        FileNotFoundError: If *file_path* does not exist.
        GenerationError: If the file cannot be read or the index is missing.
        LLMError: If the provider call fails.
    """
    builder = _PROMPT_BUILDERS.get(task)
    if builder is None:
        raise ValueError(f"Unknown task {task!r}. Valid tasks: {', '.join(VALID_TASKS)}.")

    code = read_code(file_path)
    context = _retrieve_context(repo_path, file_path, code) if repo_path else ""
    context_block = format_context_block(context)
    # The context builder joins chunks with a blank line; count the provenance
    # headers rather than the chunks list, which is local to retrieval.
    chunk_count = context.count("--- File:") if context else 0
    prompt = builder(code, context_block, file_path)

    provider = get_provider()
    provider_name = provider.__class__.__name__
    model_name = getattr(provider, "model_name", "")

    active_cache = cache
    key = active_cache.make_key(
        task=task,
        prompt=prompt,
        provider_name=provider_name,
        model_name=model_name,
    )

    if use_cache:
        cached = active_cache.get(key)
        if cached is not None:
            logger.info("Cache hit for task=%s file=%s.", task, file_path)
            return GenerationResult(
                text=clean_response(cached),
                context_chunks=chunk_count,
                cached=True,
                provider=provider_name,
                model=str(model_name),
            )

    logger.info(
        "Calling %s (%s) for task=%s file=%s.",
        provider_name,
        model_name or "?",
        task,
        file_path,
    )
    response = provider.generate(prompt)
    active_cache.set(key, response)
    return GenerationResult(
        text=clean_response(response),
        context_chunks=chunk_count,
        cached=False,
        provider=provider_name,
        model=str(model_name),
    )


def generate(
    task: str,
    file_path: str,
    repo_path: str | None = None,
    use_cache: bool = True,
) -> str:
    """Run *task* against *file_path* and return the model output.

    Thin wrapper over :func:`generate_detailed` for callers that only need the
    text. See that function for the full argument and exception contract.
    """
    return generate_detailed(task, file_path, repo_path, use_cache).text


def generate_docstrings(file_path: str, repo_path: str | None = None) -> str:
    """Generate Google-style docstrings for *file_path*."""
    return generate("docstring", file_path, repo_path=repo_path)


def generate_unit_tests(file_path: str, repo_path: str | None = None) -> str:
    """Generate pytest unit tests for *file_path*."""
    return generate("tests", file_path, repo_path=repo_path)


def generate_code_review(file_path: str, repo_path: str | None = None) -> str:
    """Produce a code review for *file_path*."""
    return generate("review", file_path, repo_path=repo_path)

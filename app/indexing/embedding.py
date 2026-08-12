"""Embedding layer for generating vector representations of text chunks.

This module defines the abstract contract that every embedding provider must
implement, as well as a concrete provider backed by *sentence-transformers*.
Downstream modules (indexer, retriever) depend only on the abstract interface
so that swapping providers requires zero changes to the pipeline.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from app.indexing.chunker import Chunk

logger = logging.getLogger(__name__)


def chunk_to_text(chunk: Chunk, max_chars: int | None = None) -> str:
    """Render a chunk as the text that will actually be embedded.

    A short provenance header (module, symbol name, symbol kind) is prepended
    to the source.  Those names carry most of the semantic signal a query
    matches against -- a search for "repository scanner" should find
    ``RepositoryScanner`` even when the body of the class never uses those
    words -- so embedding the bare code measurably weakens retrieval.

    This lives at module level rather than on the provider so alternative
    providers can render chunks identically without subclassing.

    Args:
        chunk: The chunk to render.
        max_chars: Optional truncation limit applied to the source body.

    Returns:
        The text to hand to the embedding model.
    """
    body = chunk.text
    if max_chars is not None and max_chars > 0 and len(body) > max_chars:
        body = body[:max_chars] + "\n# ... truncated ..."
    return f"Module: {chunk.module_name}\nSymbol: {chunk.symbol_name} ({chunk.symbol_type})\n{body}"


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk together with its vector embedding.

    Attributes:
        chunk: The original :class:Chunk.
        embedding: Dense vector representation of the chunk text.
        embedding_model: Name of the model that produced the embedding.
        embedding_dimension: Length of the embedding vector.
    """

    chunk: Chunk
    embedding: tuple[float, ...]
    embedding_model: str
    embedding_dimension: int


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers.

    Every provider must implement :meth:embed_text for single-text embedding
    (used for queries) and :meth:embed_chunks for batch embedding (used for
    indexing).
    """

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Embed a single piece of text.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.
        """
        ...

    @abstractmethod
    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Embed a list of chunks in batch.

        Args:
            chunks: The chunks to embed.

        Returns:
            A list of :class:EmbeddedChunk objects, one per input chunk.
        """
        ...


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by *sentence-transformers*.

    The model is loaded lazily on the first call to :meth:embed_text or
    :meth:embed_chunks, avoiding the import-time cost of loading a large
    transformer model.

    Args:
        model_name: Name of the sentence-transformer model to load.
            Defaults to the configured ``EMBEDDING_MODEL``.
        max_chars: Chunk text longer than this is truncated before encoding.
            Sentence-transformer models silently truncate at their own token
            limit anyway; doing it here keeps the behaviour explicit and stops
            one enormous generated file from dominating an indexing run.
    """

    def __init__(
        self,
        model_name: str | None = None,
        max_chars: int | None = None,
    ) -> None:
        from app.config import settings

        self._model_name = model_name or settings.EMBEDDING_MODEL
        self._max_chars = max_chars if max_chars is not None else settings.MAX_CHUNK_CHARS
        self._model: Any = None

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------
    def _load_model(self) -> Any:
        """Load and cache the sentence-transformer model.

        Raises:
            ImportError: If the `sentence-transformers` package is not
                installed.
            RuntimeError: If the model fails to load for any other reason.
        """
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for "
                "SentenceTransformerEmbeddingProvider. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        try:
            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            # `get_sentence_embedding_dimension` was renamed to
            # `get_embedding_dimension`; prefer the new name and fall back so
            # the provider works across sentence-transformers versions.
            dim_getter = getattr(
                self._model,
                "get_embedding_dimension",
                getattr(self._model, "get_sentence_embedding_dimension", None),
            )
            logger.info("Model loaded (dim=%s)", dim_getter() if dim_getter else "unknown")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc

        return self._model

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Return `True` if the model has been loaded."""
        return self._model is not None

    # ------------------------------------------------------------------
    # EmbeddingProvider interface
    # ------------------------------------------------------------------
    def embed_text(self, text: str) -> list[float]:
        """Embed a single piece of text.

        Args:
            text: The text to embed.

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            ValueError: If *text* is empty.
            RuntimeError: If the model fails to produce an embedding.
        """
        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        model = self._load_model()
        try:
            vector = model.encode(text, convert_to_numpy=True)
            return vector.tolist()
        except Exception as exc:
            raise RuntimeError(f"Embedding failed: {exc}") from exc

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Embed a batch of chunks.

        Uses the model's native batch encoding for efficiency.

        Args:
            chunks: The chunks to embed.

        Returns:
            A list of :class:EmbeddedChunk objects preserving input order.

        Raises:
            ValueError: If *chunks* is empty.
            RuntimeError: If batch encoding fails.
        """
        if not chunks:
            raise ValueError("Cannot embed an empty list of chunks.")

        texts = [chunk_to_text(chunk, self._max_chars) for chunk in chunks]
        model = self._load_model()

        try:
            logger.info("Encoding %d chunks...", len(chunks))
            vectors = model.encode(
                texts,
                convert_to_numpy=True,
                batch_size=32,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Batch embedding failed: {exc}") from exc

        dimension = vectors.shape[1]
        results: list[EmbeddedChunk] = []
        # strict=True: one vector per chunk is an invariant of batch encoding.
        for chunk, vector in zip(chunks, vectors, strict=True):
            results.append(
                EmbeddedChunk(
                    chunk=chunk,
                    embedding=tuple(vector.tolist()),
                    embedding_model=self._model_name,
                    embedding_dimension=dimension,
                )
            )

        logger.info("Encoded %d chunks (dim=%d).", len(chunks), dimension)
        return results

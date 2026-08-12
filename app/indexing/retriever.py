"""Retriever module for semantic code search.

This module connects an :class:EmbeddingProvider with a
:class:FAISSVectorStore to retrieve the most relevant code chunks
for a natural-language query.  It is the read-side counterpart of the
indexing pipeline and deliberately contains no LLM, prompt, or HTTP
logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.indexing.chunker import Chunk, ChunkMetadata
from app.indexing.embedding import EmbeddingProvider
from app.indexing.faiss_store import FAISSStoreError, FAISSVectorStore

logger = logging.getLogger(__name__)


class RetrieverError(Exception):
    """Base exception for :class:Retriever errors."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A code chunk returned by a retrieval query.

    Attributes:
        chunk: The original :class:Chunk from the index.
        similarity_score: L2 distance to the query embedding.
            Lower is more similar for L2 metric.
        rank: 1-based position in the result list.
    """

    chunk: Chunk
    similarity_score: float
    rank: int


def _deserialise_chunk(data: dict) -> Chunk:
    """Reconstruct a :class:Chunk from its serialised dict form.

    Args:
        data: Dict produced by `dataclasses.asdict(Chunk(...))`.

    Returns:
        A fully populated, frozen :class:Chunk.
    """
    meta = data["metadata"]
    return Chunk(
        chunk_id=data["chunk_id"],
        file_path=data["file_path"],
        relative_path=data["relative_path"],
        module_name=data["module_name"],
        symbol_name=data["symbol_name"],
        symbol_type=data["symbol_type"],
        start_line=data["start_line"],
        end_line=data["end_line"],
        text=data["text"],
        metadata=ChunkMetadata(
            parent_class=meta["parent_class"],
            decorators=tuple(meta["decorators"]),
            has_docstring=meta["has_docstring"],
            line_count=meta["line_count"],
        ),
    )


class Retriever:
    """Retrieve the most relevant code chunks for a user query.

    Args:
        embedding_provider: Provider used to embed the query text.
        vector_store: FAISS store containing pre-indexed chunk vectors.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: FAISSVectorStore,
    ) -> None:
        self._provider = embedding_provider
        self._store = vector_store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the top-k most relevant code chunks for *query*.

        Args:
            query: Natural-language search string.
            top_k: Maximum number of results to return.

        Returns:
            A list of :class:RetrievedChunk objects sorted by rank
            (rank 1 = most similar).

        Raises:
            ValueError: If *query* is empty or *top_k* is not positive.
            RetrieverError: If embedding or search fails.
        """
        if not query.strip():
            raise ValueError("Query must not be empty.")

        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        query_embedding = self._embed_query(query)
        raw_results = self._search_store(query_embedding, top_k)
        return self._build_retrieved_chunks(raw_results)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _embed_query(self, query: str) -> list[float]:
        """Embed the query string.

        Args:
            query: The search query.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            RetrieverError: If embedding generation fails.
        """
        try:
            embedding = self._provider.embed_text(query)
            logger.info("Query embedded (dim=%d).", len(embedding))
            return embedding
        except Exception as exc:
            raise RetrieverError(f"Failed to embed query: {exc}") from exc

    def _search_store(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[dict]:
        """Search the vector store.

        Args:
            query_embedding: Pre-computed query embedding.
            top_k: Number of results.

        Returns:
            Raw result dicts from :class:FAISSVectorStore.

        Raises:
            RetrieverError: If the search fails.
        """
        try:
            return self._store.search(query_embedding, top_k)
        except FAISSStoreError as exc:
            raise RetrieverError(f"Vector store search failed: {exc}") from exc
        except ValueError as exc:
            raise RetrieverError(f"Vector store search failed: {exc}") from exc

    @staticmethod
    def _build_retrieved_chunks(
        raw_results: list[dict],
    ) -> list[RetrievedChunk]:
        """Convert raw search results into :class:RetrievedChunk objects.

        Args:
            raw_results: Result dicts from the vector store.

        Returns:
            A ranked list of :class:RetrievedChunk objects.
        """
        results: list[RetrievedChunk] = []
        for rank, entry in enumerate(raw_results, start=1):
            chunk = _deserialise_chunk(entry["chunk"])
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    similarity_score=float(entry["distance"]),
                    rank=rank,
                )
            )
        return results

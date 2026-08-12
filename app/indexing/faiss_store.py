"""FAISS-backed vector store for persisting and searching embeddings.

This module wraps Facebook AI Similarity Search (FAISS) behind a clean
Python interface so that the rest of the pipeline never touches the
library directly.  Chunk metadata is stored side-by-side in a JSON file
to keep the vector index and its payload independently evolvable.

Design choices
--------------
* **IndexFlatL2** ? exact brute-force search, no tuning knobs, perfect
  for repos under ~100 k vectors.  Swapping to an approximate index
  (IVF, HNSW) later requires only an internal change; the public API
  stays the same.
* **Lazy import** ? `faiss` is imported inside the constructor so
  that the rest of the codebase can import this module without the
  C++ package installed.  Tests mock the import the same way they
  mock `sentence_transformers`.
* **Parallel files** ? vectors live in a FAISS binary file (`*.index`)
  while metadata lives in `*.meta.json`.  This avoids coupling the
  Chunk schema to the opaque binary format.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.indexing.chunker import Chunk
from app.indexing.embedding import EmbeddedChunk

logger = logging.getLogger(__name__)


class FAISSStoreError(Exception):
    """Base exception for :class:FAISSVectorStore errors."""


def _index_paths(base: str | Path) -> tuple[Path, Path]:
    """Return the ``(index, metadata)`` file paths for a base path.

    The suffixes are *appended* rather than substituted with
    ``Path.with_suffix``, which replaces any existing suffix: a base path such
    as ``build/v1.2/store`` is fine, but ``build/store.v2`` would have its
    ``.v2`` silently swallowed, and save/load would disagree about the
    filename the moment a caller used a dotted name.
    """
    base = Path(base)
    return (
        base.parent / f"{base.name}.index",
        base.parent / f"{base.name}.meta.json",
    )


class FAISSVectorStore:
    """Persist and search vector embeddings using FAISS.

    The store keeps a flat L2 index and a parallel list of metadata
    entries.  Each metadata entry is a serialisable dict representation
    of the :class:EmbeddedChunk (minus the large embedding tensor)
    together with its internal integer ID inside the FAISS index.

    Args:
        dimension: Dimensionality of the embedding vectors.  Every
            vector added to the store **must** match this dimension.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dimension}.")
        self._dimension = dimension
        self._index: Any = None
        self._metadata: list[dict[str, Any]] = []
        self._create_index()

    # ------------------------------------------------------------------
    # Lazy FAISS import & index creation
    # ------------------------------------------------------------------
    @staticmethod
    def _import_faiss() -> Any:
        """Import and return the `faiss` module.

        Raises:
            ImportError: If the `faiss-cpu` (or `faiss-gpu`) package
                is not installed.
        """
        try:
            import faiss  # type: ignore[import-untyped]

            return faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for FAISSVectorStore. Install it with: pip install faiss-cpu"
            ) from exc

    def _create_index(self) -> None:
        """Initialise an empty L2 index with the configured dimension."""
        faiss = self._import_faiss()
        self._index = faiss.IndexFlatL2(self._dimension)
        logger.info("Created FAISS IndexFlatL2 (dim=%d).", self._dimension)

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------
    @property
    def dimension(self) -> int:
        """Return the embedding dimension of this store."""
        return self._dimension

    @property
    def size(self) -> int:
        """Return the number of vectors currently in the index."""
        return self._index.ntotal if self._index is not None else 0

    # ------------------------------------------------------------------
    # Add embeddings
    # ------------------------------------------------------------------
    @staticmethod
    def _serialise_chunk(chunk: Chunk) -> dict[str, Any]:
        """Convert a :class:Chunk into a JSON-safe dict.

        Args:
            chunk: The chunk to serialise.

        Returns:
            A dict with all chunk fields recursively converted.
        """
        data = asdict(chunk)
        return data

    @staticmethod
    def _validate_embeddings(embedded_chunks: list[EmbeddedChunk]) -> None:
        """Validate embedded chunks before adding them to the index.

        Args:
            embedded_chunks: The chunks to validate.

        Raises:
            ValueError: If the list is empty, dimensions are inconsistent,
                or any embedding is the wrong length.
        """
        if not embedded_chunks:
            raise ValueError("Cannot add an empty list of embeddings.")

        dims = {ec.embedding_dimension for ec in embedded_chunks}
        if len(dims) > 1:
            raise ValueError(f"Inconsistent embedding dimensions in batch: {dims}.")

        # `embedding_dimension` is a declared value; verify it against the
        # vector actually carried by each chunk. A mismatch would otherwise
        # reach numpy as a ragged nested sequence and surface as an opaque
        # dtype error instead of naming the offending chunk.
        for ec in embedded_chunks:
            actual = len(ec.embedding)
            if actual != ec.embedding_dimension:
                raise ValueError(
                    f"Chunk {ec.chunk.chunk_id} declares dimension "
                    f"{ec.embedding_dimension} but its vector has length {actual}."
                )

    def add_embeddings(self, embedded_chunks: list[EmbeddedChunk]) -> None:
        """Add embedded chunks to the vector store.

        Args:
            embedded_chunks: List of :class:EmbeddedChunk objects to index.

        Raises:
            ValueError: If the list is empty, dimensions are inconsistent,
                or any embedding dimension does not match the store.
            FAISSStoreError: If FAISS rejects the vectors.
        """
        self._validate_embeddings(embedded_chunks)

        dim = embedded_chunks[0].embedding_dimension
        if dim != self._dimension:
            raise ValueError(
                f"Embedding dimension mismatch: store={self._dimension}, embedding={dim}."
            )

        vectors = np.array(
            [list(ec.embedding) for ec in embedded_chunks],
            dtype=np.float32,
        )

        try:
            self._index.add(vectors)
        except Exception as exc:
            raise FAISSStoreError(f"FAISS add failed: {exc}") from exc

        for ec in embedded_chunks:
            self._metadata.append(
                {
                    "chunk": self._serialise_chunk(ec.chunk),
                    "embedding_model": ec.embedding_model,
                    "embedding_dimension": ec.embedding_dimension,
                }
            )

        logger.info("Added %d vectors (total=%d).", len(embedded_chunks), self.size)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: list[float] | NDArray[np.float32],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search the index for the *top_k* nearest neighbours.

        Args:
            query_embedding: A single embedding vector (1-D).
            top_k: Number of results to return.

        Returns:
            A list of dicts, each containing `distance`, `chunk`,
            `embedding_model`, and `embedding_dimension`.

        Raises:
            ValueError: If the query dimension does not match the store.
            FAISSStoreError: If the index is empty or FAISS fails.
        """
        if self.size == 0:
            raise FAISSStoreError("Cannot search an empty index.")

        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        query = np.array([query_embedding], dtype=np.float32)
        if query.shape[1] != self._dimension:
            raise ValueError(
                f"Query dimension mismatch: store={self._dimension}, query={query.shape[1]}."
            )

        k = min(top_k, self.size)
        try:
            distances, indices = self._index.search(query, k)
        except Exception as exc:
            raise FAISSStoreError(f"FAISS search failed: {exc}") from exc

        results: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0], strict=True):
            if idx < 0:
                continue
            entry = dict(self._metadata[idx])
            entry["distance"] = float(dist)
            results.append(entry)

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the index and metadata to disk.

        Creates two files:
        * `<path>.index` ? FAISS binary index.
        * `<path>.meta.json` ? chunk metadata in pretty-printed JSON.

        Args:
            path: Base path (without extension).

        Raises:
            FAISSStoreError: If writing fails.
        """
        faiss = self._import_faiss()
        path = Path(path)
        index_path, meta_path = _index_paths(path)

        try:
            index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(index_path))
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "dimension": self._dimension,
                        "vector_count": self.size,
                        "metadata": self._metadata,
                    },
                    fh,
                    indent=2,
                    ensure_ascii=False,
                )
        except (OSError, TypeError) as exc:
            raise FAISSStoreError(f"Failed to save index: {exc}") from exc

        logger.info("Saved index (%d vectors) to %s.", self.size, path)

    @classmethod
    def load(cls, path: str | Path) -> FAISSVectorStore:
        """Load a store from disk.

        Args:
            path: Base path (without extension) previously passed to
                :meth:save.

        Returns:
            A reconstructed :class:FAISSVectorStore.

        Raises:
            FAISSStoreError: If the files are missing or corrupt.
        """
        faiss = cls._import_faiss()
        path = Path(path)
        index_path, meta_path = _index_paths(path)

        if not index_path.exists():
            raise FAISSStoreError(f"Index file not found: {index_path}")
        if not meta_path.exists():
            raise FAISSStoreError(f"Metadata file not found: {meta_path}")

        try:
            with open(meta_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise FAISSStoreError(f"Failed to read metadata: {exc}") from exc

        dimension = manifest.get("dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            raise FAISSStoreError(f"Invalid dimension in metadata: {dimension}")

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise FAISSStoreError(f"Failed to read FAISS index: {exc}") from exc

        store = cls.__new__(cls)
        store._dimension = dimension
        store._index = index
        store._metadata = manifest.get("metadata", [])
        logger.info("Loaded index (%d vectors) from %s.", store.size, path)
        return store

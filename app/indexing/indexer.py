"""Repository indexer - orchestrates the full indexing pipeline.

This module wires the scanner, parser, chunker, embedding provider, FAISS
store and metadata store into a single call:
:meth:`RepositoryIndexer.index_repository`.

The indexer is intentionally *lenient*: if an individual file cannot be parsed
or chunked it is logged and skipped so one bad file never aborts the run.

Note on scope
-------------
Building the vector index belongs here.  Previously this class stopped after
writing ``index.json`` and nothing anywhere called ``embed_chunks`` or
``FAISSVectorStore.add_embeddings``, so the FAISS index the retriever tries to
load was never created by any code path and every repository-aware request
failed on a missing file.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from app.config import settings
from app.indexing.chunker import Chunk, chunk_file
from app.indexing.embedding import EmbeddingProvider
from app.indexing.metadata_store import MetadataStore
from app.indexing.parser import ParserError, parse_file
from app.indexing.scanner import FileMetadata, RepositoryScanner

logger = logging.getLogger(__name__)

#: Base name (without extension) of the FAISS index inside the index dir.
INDEX_BASENAME = "index"


class IndexingError(Exception):
    """Raised when a repository cannot be indexed at all."""


def resolve_index_dir(repo_path: str | Path) -> Path:
    """Return the directory holding the built index for *repo_path*.

    Writer and reader must agree on this location, so both
    :class:`RepositoryIndexer` and the retrieval path in
    ``app.services.generator`` derive it from this single function.
    """
    return Path(repo_path).resolve() / settings.INDEX_DIRNAME


def resolve_index_base(repo_path: str | Path) -> Path:
    """Return the base path (no extension) of the FAISS index files."""
    return resolve_index_dir(repo_path) / INDEX_BASENAME


class RepositoryIndexer:
    """Orchestrate scanning, parsing, chunking, embedding and persistence.

    Args:
        output_dir: Directory for the generated index files.  Defaults to
            ``<repo>/.genai_index`` resolved at indexing time.
        embedding_provider: Provider used to embed chunks.  Defaults to the
            configured sentence-transformers model, constructed lazily so
            metadata-only indexing never loads a transformer.
        build_vectors: When ``False`` only ``index.json`` is written and the
            embedding/FAISS step is skipped.  Useful for fast structural
            inspection and for tests that must not download a model.
    """

    def __init__(
        self,
        output_dir: str | Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        build_vectors: bool = True,
    ) -> None:
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._embedding_provider = embedding_provider
        self._build_vectors = build_vectors

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _scan(repo_path: Path) -> list[FileMetadata]:
        """Scan the repository for Python files.

        Raises:
            IndexingError: If the scanner cannot be constructed.
        """
        try:
            scanner = RepositoryScanner(repo_path)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise IndexingError(str(exc)) from exc
        return scanner.scan()

    @staticmethod
    def _parse(file_meta: FileMetadata, repo_root: Path) -> list[Chunk] | None:
        """Parse and chunk a single file, returning ``None`` on failure."""
        try:
            parsed = parse_file(Path(file_meta.file_path), repo_root=repo_root)
        except ParserError as exc:
            logger.warning("Skipping %s: %s", file_meta.file_path, exc)
            return None
        return chunk_file(parsed)

    def _get_embedding_provider(self) -> EmbeddingProvider:
        """Return the embedding provider, constructing the default on demand."""
        if self._embedding_provider is None:
            from app.indexing.embedding import SentenceTransformerEmbeddingProvider

            self._embedding_provider = SentenceTransformerEmbeddingProvider()
        return self._embedding_provider

    def _build_vector_index(self, chunks: list[Chunk], index_base: Path) -> dict[str, Any]:
        """Embed *chunks* and persist a FAISS index at *index_base*.

        Returns:
            A dict describing the vector index, or a ``{"built": False}``
            marker with a ``reason`` when the step was skipped.
        """
        from app.indexing.faiss_store import FAISSVectorStore

        provider = self._get_embedding_provider()
        embedded = provider.embed_chunks(chunks)
        dimension = embedded[0].embedding_dimension

        store = FAISSVectorStore(dimension=dimension)
        store.add_embeddings(embedded)
        index_base.parent.mkdir(parents=True, exist_ok=True)
        store.save(index_base)

        return {
            "built": True,
            "vector_count": store.size,
            "dimension": dimension,
            "embedding_model": embedded[0].embedding_model,
            "index_path": str(index_base),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_repository(self, repo_path: str | Path) -> dict[str, Any]:
        """Index an entire repository and persist the results.

        Scans *repo_path*, parses and chunks every Python file, writes the
        chunk metadata, and (unless disabled) embeds the chunks into a FAISS
        index that :class:`~app.indexing.retriever.Retriever` can load.

        Args:
            repo_path: Path to the repository to index.

        Returns:
            A statistics dictionary with ``repository``, ``scanned_files``,
            ``parsed_files``, ``failed_files``, ``total_chunks``,
            ``output_file``, ``index_dir``, ``vector_index`` and
            ``duration_seconds``.

        Raises:
            IndexingError: If the repository path is invalid, or if vector
                index construction fails.
        """
        start = time.perf_counter()
        repo = Path(repo_path).resolve()

        index_dir = Path(self._output_dir) if self._output_dir else resolve_index_dir(repo)
        store = MetadataStore(index_dir)

        scanned = self._scan(repo)
        all_chunks: list[Chunk] = []
        parsed_count = 0
        failed_count = 0

        for file_meta in scanned:
            chunks = self._parse(file_meta, repo)
            if chunks is None:
                failed_count += 1
            else:
                parsed_count += 1
                all_chunks.extend(chunks)

        store.save(all_chunks, repository=repo)
        logger.info(
            "Indexed %d chunks from %d/%d files.",
            len(all_chunks),
            parsed_count,
            len(scanned),
        )

        vector_info: dict[str, Any] = {"built": False, "reason": "disabled"}
        if self._build_vectors:
            if not all_chunks:
                # FAISS cannot build an index from nothing, and an empty index
                # would fail at search time with a less obvious message.
                vector_info = {"built": False, "reason": "no chunks to embed"}
                logger.warning("No chunks found in %s; skipping vector index.", repo)
            else:
                try:
                    vector_info = self._build_vector_index(all_chunks, index_dir / INDEX_BASENAME)
                except Exception as exc:
                    raise IndexingError(
                        f"Failed to build the vector index for {repo}: {exc}"
                    ) from exc

        return {
            "repository": str(repo),
            "scanned_files": len(scanned),
            "parsed_files": parsed_count,
            "failed_files": failed_count,
            "total_chunks": len(all_chunks),
            "output_file": str(store.index_path),
            "index_dir": str(index_dir),
            "vector_index": vector_info,
            "duration_seconds": round(time.perf_counter() - start, 4),
        }

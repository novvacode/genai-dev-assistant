"""Repository indexing package for code understanding and RAG.

Attributes are resolved lazily (PEP 562) so that importing any single
submodule does not drag in the heavy optional dependencies.  Importing a
submodule executes this file first, so eagerly re-exporting everything here
would load numpy, faiss and sentence-transformers on every CLI invocation —
defeating the deferred imports the rest of the package is careful to use.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

#: Public name -> module that defines it.
_EXPORTS: dict[str, str] = {
    # scanner
    "DEFAULT_IGNORE_PATTERNS": "app.indexing.scanner",
    "FileMetadata": "app.indexing.scanner",
    "RepositoryScanError": "app.indexing.scanner",
    "RepositoryScanner": "app.indexing.scanner",
    # parser
    "CodeSymbol": "app.indexing.parser",
    "ParsedFile": "app.indexing.parser",
    "ParserError": "app.indexing.parser",
    "parse_file": "app.indexing.parser",
    # chunker
    "Chunk": "app.indexing.chunker",
    "ChunkMetadata": "app.indexing.chunker",
    "chunk_file": "app.indexing.chunker",
    # metadata store
    "MetadataStore": "app.indexing.metadata_store",
    "MetadataStoreError": "app.indexing.metadata_store",
    # indexer
    "INDEX_BASENAME": "app.indexing.indexer",
    "IndexingError": "app.indexing.indexer",
    "RepositoryIndexer": "app.indexing.indexer",
    "resolve_index_base": "app.indexing.indexer",
    "resolve_index_dir": "app.indexing.indexer",
    # embedding (heavy)
    "EmbeddedChunk": "app.indexing.embedding",
    "EmbeddingProvider": "app.indexing.embedding",
    "SentenceTransformerEmbeddingProvider": "app.indexing.embedding",
    # vector store (heavy)
    "FAISSStoreError": "app.indexing.faiss_store",
    "FAISSVectorStore": "app.indexing.faiss_store",
    # retriever (heavy)
    "RetrievedChunk": "app.indexing.retriever",
    "Retriever": "app.indexing.retriever",
    "RetrieverError": "app.indexing.retriever",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve a public name to its defining submodule on first access."""
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_path), name)


def __dir__() -> list[str]:
    return __all__


if TYPE_CHECKING:  # pragma: no cover - import-time hints for type checkers
    from app.indexing.chunker import Chunk, ChunkMetadata, chunk_file
    from app.indexing.embedding import (
        EmbeddedChunk,
        EmbeddingProvider,
        SentenceTransformerEmbeddingProvider,
    )
    from app.indexing.faiss_store import FAISSStoreError, FAISSVectorStore
    from app.indexing.indexer import (
        INDEX_BASENAME,
        IndexingError,
        RepositoryIndexer,
        resolve_index_base,
        resolve_index_dir,
    )
    from app.indexing.metadata_store import MetadataStore, MetadataStoreError
    from app.indexing.parser import CodeSymbol, ParsedFile, ParserError, parse_file
    from app.indexing.retriever import RetrievedChunk, Retriever, RetrieverError
    from app.indexing.scanner import (
        DEFAULT_IGNORE_PATTERNS,
        FileMetadata,
        RepositoryScanError,
        RepositoryScanner,
    )

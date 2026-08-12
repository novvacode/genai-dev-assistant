"""Metadata store for persisting indexed chunks to disk.

The store serialises a list of :class:`~app.indexing.chunker.Chunk` objects to a
single JSON file under a configurable directory (default ``data``).  The file
contains a small header with versioning information, creation timestamp and
repository identifier, followed by the full list of chunk dictionaries.

Only the Python standard library is used -- ``pathlib`` for filesystem paths
and ``json`` for serialisation.  The implementation deliberately avoids any
external vector-database or embedding libraries, keeping the store lightweight
and portable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.indexing.chunker import Chunk, ChunkMetadata

__all__ = ["MetadataStore", "MetadataStoreError"]


class MetadataStoreError(Exception):
    """Raised for any error interacting with the metadata store."""

    pass


@dataclass(frozen=True)
class _Header:
    """Internal representation of the JSON header.

    Attributes:
        version: Store version -- currently ``"1.0"``.
        created_at: ISO-8601 timestamp of when the file was written.
        repository: Absolute path of the repository root at write time.
        chunk_count: Number of chunks stored.
        chunks: List of chunk dictionaries (plain ``dict`` objects).
    """

    version: str
    created_at: str
    repository: str
    chunk_count: int
    chunks: list[dict]


def _deserialize_chunk(raw: dict) -> Chunk:
    """Rebuild a :class:`Chunk` from its serialised dictionary form.

    Keeping deserialization in a standalone function means adding or removing
    a field on :class:`Chunk` or :class:`ChunkMetadata` requires changes in
    only one place.

    Args:
        raw: Dictionary produced by ``dataclasses.asdict(chunk)``.

    Returns:
        A fully reconstructed :class:`Chunk` instance.
    """
    meta_raw = raw["metadata"]
    metadata = ChunkMetadata(
        parent_class=meta_raw["parent_class"],
        decorators=tuple(meta_raw["decorators"]),
        has_docstring=meta_raw["has_docstring"],
        line_count=meta_raw["line_count"],
    )
    return Chunk(
        chunk_id=raw["chunk_id"],
        file_path=raw["file_path"],
        relative_path=raw["relative_path"],
        module_name=raw["module_name"],
        symbol_name=raw["symbol_name"],
        symbol_type=raw["symbol_type"],
        start_line=raw["start_line"],
        end_line=raw["end_line"],
        text=raw["text"],
        metadata=metadata,
    )


class MetadataStore:
    """Persist and retrieve chunks for a repository.

    The store writes an ``index.json`` file inside a directory (default ``data``
    located at the project root).  All paths are resolved absolute to avoid any
    ambiguity when loading on a different machine.
    """

    _FILENAME = "index.json"
    _VERSION = "1.0"

    def __init__(self, base_dir: str | Path = "data") -> None:
        """Create a new ``MetadataStore``.

        Args:
            base_dir: Directory where the ``index.json`` file will be stored.
                It is created on first ``save`` if it does not exist.
        """
        self.base_dir = Path(base_dir).resolve()
        self.index_path = self.base_dir / self._FILENAME

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------
    def save(self, chunks: list[Chunk], repository: str | Path | None = None) -> None:
        """Serialise *chunks* to ``index.json``.

        The method overwrites any existing file.  The directory is created if
        necessary.  All chunk data -- including nested ``metadata`` -- is stored
        using ``dataclasses.asdict`` to ensure a plain-JSON representation.

        Args:
            chunks: The chunks to persist.
            repository: Root of the repository these chunks came from.  This
                used to be hard-coded to ``Path.cwd()``, which recorded
                whatever directory the process happened to start in rather
                than the directory that was actually indexed -- the header
                claimed the wrong provenance whenever the two differed.

        Raises:
            MetadataStoreError: If the file cannot be written.
        """
        header = _Header(
            version=self._VERSION,
            created_at=datetime.now(timezone.utc).isoformat(),
            repository=str(Path(repository).resolve()) if repository else str(Path.cwd().resolve()),
            chunk_count=len(chunks),
            chunks=[asdict(chunk) for chunk in chunks],
        )

        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            with self.index_path.open("w", encoding="utf-8") as fp:
                json.dump(asdict(header), fp, indent=2, ensure_ascii=False)
        except OSError as exc:
            raise MetadataStoreError(f"Failed to write index file: {exc}") from exc

    def load(self) -> list[Chunk]:
        """Load the stored chunks.

        Returns:
            List of :class:`Chunk` objects.

        Raises:
            MetadataStoreError: If the file does not exist or cannot be parsed.
        """
        if not self.index_path.is_file():
            raise MetadataStoreError("Index file does not exist.")
        try:
            with self.index_path.open("r", encoding="utf-8") as fp:
                raw = json.load(fp)
        except (OSError, json.JSONDecodeError) as exc:
            raise MetadataStoreError(f"Failed to read index file: {exc}") from exc

        # Minimal validation -- version must match expected.
        if raw.get("version") != self._VERSION:
            raise MetadataStoreError("Unsupported index version.")

        return [_deserialize_chunk(c) for c in raw.get("chunks", [])]

    def exists(self) -> bool:
        """Return ``True`` if an index file exists on disk."""
        return self.index_path.is_file()

    def clear(self) -> None:
        """Delete the index file if it exists.

        Raises:
            MetadataStoreError: If the file cannot be removed.
        """
        try:
            if self.index_path.is_file():
                self.index_path.unlink()
        except OSError as exc:
            raise MetadataStoreError(f"Failed to delete index file: {exc}") from exc

    def stats(self) -> dict[str, Any]:
        """Return basic statistics about the stored index.

        If the file does not exist, a ``MetadataStoreError`` is raised.
        """
        if not self.index_path.is_file():
            raise MetadataStoreError("Index file does not exist.")
        try:
            with self.index_path.open("r", encoding="utf-8") as fp:
                raw = json.load(fp)
        except (OSError, json.JSONDecodeError) as exc:
            raise MetadataStoreError(f"Failed to read index for stats: {exc}") from exc
        return {
            "version": raw.get("version"),
            "created_at": raw.get("created_at"),
            "repository": raw.get("repository"),
            "chunk_count": raw.get("chunk_count"),
        }

"""Tests for the ``MetadataStore`` persistence layer.

The store serialises a list of :class:`app.indexing.chunker.Chunk` objects to a
JSON file and can later read them back.  The tests exercise all public methods
and error handling.
"""

from pathlib import Path

import pytest

from app.indexing.chunker import chunk_file
from app.indexing.metadata_store import MetadataStore, MetadataStoreError
from app.indexing.parser import parse_file


def _make_chunks(tmp_path: Path) -> list:
    """Create a simple file with one function and return its chunks."""
    src = "def hello():\n    pass\n"
    path = tmp_path / "mod.py"
    path.write_text(src, encoding="utf-8", newline="")
    parsed = parse_file(path)
    return chunk_file(parsed)


def test_save_and_load(tmp_path: Path) -> None:
    """Saving then loading should return identical chunk data."""
    store = MetadataStore(tmp_path / "store")
    chunks = _make_chunks(tmp_path)
    store.save(chunks)
    loaded = store.load()
    assert len(loaded) == len(chunks)
    # Compare a few representative fields for equality
    for a, b in zip(chunks, loaded, strict=True):
        assert a.chunk_id == b.chunk_id
        assert a.text == b.text
        assert a.metadata == b.metadata

    # Stats should reflect the correct count
    stats = store.stats()
    assert stats["chunk_count"] == len(chunks)
    assert stats["version"] == "1.0"
    assert isinstance(stats["created_at"], str)


def test_overwrite(tmp_path: Path) -> None:
    """Saving twice overwrites the previous index file."""
    store = MetadataStore(tmp_path / "store")
    first = _make_chunks(tmp_path)
    store.save(first)
    # Overwrite with an empty list
    store.save([])
    loaded = store.load()
    assert loaded == []
    assert store.stats()["chunk_count"] == 0


def test_exists_and_clear(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "store")
    assert not store.exists()
    store.save(_make_chunks(tmp_path))
    assert store.exists()
    store.clear()
    assert not store.exists()


def test_missing_file_load(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "store")
    with pytest.raises(MetadataStoreError):
        store.load()


def test_invalid_json(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "store")
    # Manually write malformed JSON
    store.base_dir.mkdir(parents=True, exist_ok=True)
    with (store.base_dir / "index.json").open("w", encoding="utf-8") as f:
        f.write("{ not valid json }")
    with pytest.raises(MetadataStoreError):
        store.load()


def test_stats_missing_file(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "store")
    with pytest.raises(MetadataStoreError):
        store.stats()

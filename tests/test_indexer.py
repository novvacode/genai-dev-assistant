"""End-to-end tests for the indexing pipeline.

These exercise the real scanner, parser, chunker, FAISS store and retriever.
Only the embedding model is replaced -- by a deterministic bag-of-words
provider -- so the suite needs no model download and no network, while still
proving that a repository can be indexed and then searched.

This path had no coverage at all previously, which is how the pipeline came to
be wired up only halfway: the indexer wrote chunk metadata and stopped, and the
FAISS index that retrieval loads was never produced by any code path.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from app.indexing.chunker import Chunk
from app.indexing.embedding import EmbeddedChunk, EmbeddingProvider, chunk_to_text
from app.indexing.indexer import (
    IndexingError,
    RepositoryIndexer,
    resolve_index_base,
    resolve_index_dir,
)

DIMENSION = 24


class HashingEmbeddingProvider(EmbeddingProvider):
    """A tiny deterministic embedder: no model, no network, stable output.

    Each token is hashed into one of ``DIMENSION`` buckets, so texts sharing
    vocabulary land near one another -- crude, but enough for retrieval
    assertions to be meaningful rather than arbitrary.
    """

    model_name = "hashing-test-embedder"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSION
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            vector[digest[0] % DIMENSION] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Cannot embed empty text.")
        return self._vector(text)

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        if not chunks:
            raise ValueError("Cannot embed an empty list of chunks.")
        return [
            EmbeddedChunk(
                chunk=chunk,
                embedding=tuple(self._vector(chunk_to_text(chunk))),
                embedding_model=self.model_name,
                embedding_dimension=DIMENSION,
            )
            for chunk in chunks
        ]


@pytest.fixture
def indexer():
    return RepositoryIndexer(embedding_provider=HashingEmbeddingProvider())


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def test_index_repository_builds_a_vector_index(indexer, sample_repo):
    """The whole point: indexing must leave a loadable FAISS index behind."""
    stats = indexer.index_repository(sample_repo)

    assert stats["parsed_files"] >= 3
    assert stats["failed_files"] == 0
    assert stats["total_chunks"] == 3  # add, divide, TextCleaner

    vectors = stats["vector_index"]
    assert vectors["built"] is True
    assert vectors["vector_count"] == stats["total_chunks"]
    assert vectors["dimension"] == DIMENSION

    base = resolve_index_base(sample_repo)
    assert base.parent.joinpath("index.index").exists()
    assert base.parent.joinpath("index.meta.json").exists()
    assert resolve_index_dir(sample_repo).joinpath("index.json").exists()


def test_metadata_records_the_indexed_repository(indexer, sample_repo):
    """The header must name the repository, not the process's cwd."""
    indexer.index_repository(sample_repo)
    raw = json.loads((resolve_index_dir(sample_repo) / "index.json").read_text(encoding="utf-8"))
    assert raw["repository"] == str(sample_repo.resolve())


def test_relative_paths_keep_their_package_directory(indexer, sample_repo):
    """Chunks must record `mypkg/math_utils.py`, not a bare `math_utils.py`."""
    indexer.index_repository(sample_repo)
    raw = json.loads((resolve_index_dir(sample_repo) / "index.json").read_text(encoding="utf-8"))
    relatives = {chunk["relative_path"].replace("\\", "/") for chunk in raw["chunks"]}
    assert "mypkg/math_utils.py" in relatives

    modules = {chunk["module_name"] for chunk in raw["chunks"]}
    assert "mypkg.math_utils" in modules


def test_same_named_files_in_different_packages_get_distinct_ids(indexer, tmp_path):
    """Chunk IDs derive from the relative path, so they must not collide."""
    for package in ("alpha", "beta"):
        directory = tmp_path / package
        directory.mkdir()
        (directory / "models.py").write_text("def load():\n    return 1\n", encoding="utf-8")

    indexer.index_repository(tmp_path)
    raw = json.loads((resolve_index_dir(tmp_path) / "index.json").read_text(encoding="utf-8"))
    ids = [chunk["chunk_id"] for chunk in raw["chunks"]]
    assert len(ids) == 2
    assert len(set(ids)) == 2


def test_a_broken_file_does_not_abort_the_run(indexer, sample_repo):
    (sample_repo / "mypkg" / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    stats = indexer.index_repository(sample_repo)
    assert stats["failed_files"] == 1
    assert stats["vector_index"]["built"] is True


def test_virtualenvs_are_not_indexed(indexer, sample_repo):
    """A venv inside the repo would otherwise swamp the index."""
    site_packages = sample_repo / "venv" / "Lib" / "site-packages" / "thirdparty"
    site_packages.mkdir(parents=True)
    (site_packages / "huge.py").write_text("def vendored():\n    return 0\n", encoding="utf-8")
    stats = indexer.index_repository(sample_repo)

    raw = json.loads((resolve_index_dir(sample_repo) / "index.json").read_text(encoding="utf-8"))
    assert all(chunk["symbol_name"] != "vendored" for chunk in raw["chunks"])
    assert stats["scanned_files"] == 3


def test_build_vectors_false_writes_metadata_only(sample_repo):
    stats = RepositoryIndexer(build_vectors=False).index_repository(sample_repo)
    assert stats["total_chunks"] == 3  # add, divide, TextCleaner
    assert stats["vector_index"] == {"built": False, "reason": "disabled"}
    assert not resolve_index_base(sample_repo).with_name("index.index").exists()


def test_empty_repository_skips_the_vector_step(indexer, tmp_path):
    """FAISS cannot index zero vectors; that must not raise."""
    (tmp_path / "notes.txt").write_text("no python here", encoding="utf-8")
    stats = indexer.index_repository(tmp_path)
    assert stats["total_chunks"] == 0
    assert stats["vector_index"]["built"] is False
    assert "no chunks" in stats["vector_index"]["reason"]


def test_missing_repository_raises_indexing_error(indexer, tmp_path):
    with pytest.raises(IndexingError):
        indexer.index_repository(tmp_path / "does-not-exist")


# ---------------------------------------------------------------------------
# Retrieval over a real index
# ---------------------------------------------------------------------------


def test_index_can_be_searched_after_being_built(indexer, sample_repo):
    from app.indexing.faiss_store import FAISSVectorStore
    from app.indexing.retriever import Retriever

    indexer.index_repository(sample_repo)

    store = FAISSVectorStore.load(resolve_index_base(sample_repo))
    retriever = Retriever(HashingEmbeddingProvider(), store)
    results = retriever.retrieve("strip_all TextCleaner", top_k=3)

    assert results
    assert results[0].rank == 1
    assert any("TextCleaner" in r.chunk.symbol_name for r in results)


def test_generator_retrieval_uses_the_built_index(indexer, sample_repo, monkeypatch):
    """`generate` must find the index the indexer just wrote."""
    from app.services import generator

    monkeypatch.setattr(
        "app.indexing.embedding.SentenceTransformerEmbeddingProvider",
        HashingEmbeddingProvider,
    )
    indexer.index_repository(sample_repo)

    target = sample_repo / "mypkg" / "text_utils.py"
    context = generator._retrieve_context(
        str(sample_repo), str(target), target.read_text(encoding="utf-8")
    )

    assert context
    assert "--- File:" in context
    # The target file's own chunks are excluded: they are already in the prompt.
    assert "text_utils.py" not in context


def test_retrieval_without_an_index_explains_how_to_build_one(sample_repo):
    from app.services.generator import GenerationError, _retrieve_context

    target = sample_repo / "mypkg" / "math_utils.py"
    with pytest.raises(GenerationError, match="index"):
        _retrieve_context(str(sample_repo), str(target), "code")

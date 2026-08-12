# NOTE: the real packages are used here. Replacing them in sys.modules at
# module scope leaks into every test that runs afterwards -- it silently broke
# the end-to-end indexing tests, which need a working FAISS. Tests that want a
# stub patch it locally instead.
import json
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.indexing.chunker import Chunk, ChunkMetadata
from app.indexing.embedding import EmbeddedChunk
from app.indexing.faiss_store import FAISSStoreError, FAISSVectorStore


@pytest.fixture
def mock_faiss(monkeypatch):
    """Install a stub `faiss` module for the duration of one test.

    Scoped via monkeypatch so the real library is restored afterwards; a
    module-level replacement would leak into every later test.
    """
    stub = MagicMock(name="faiss")
    monkeypatch.setitem(sys.modules, "faiss", stub)
    return stub


def _make_chunk(name="foo", text="def foo(): pass"):
    return Chunk(
        chunk_id="id1",
        file_path="/tmp/test.py",
        relative_path="test.py",
        module_name="test",
        symbol_name=name,
        symbol_type="function",
        start_line=1,
        end_line=2,
        text=text,
        metadata=ChunkMetadata(
            parent_class=None,
            decorators=(),
            has_docstring=False,
            line_count=1,
        ),
    )


def _make_embedded_chunk(name="foo", embedding=(0.1, 0.2, 0.3)):
    return EmbeddedChunk(
        chunk=_make_chunk(name),
        embedding=embedding,
        embedding_model="test-model",
        embedding_dimension=len(embedding),
    )


class TestFAISSVectorStoreInit:
    def test_positive_dimension(self, mock_faiss):
        mock_index = MagicMock()
        mock_index.ntotal = 0
        mock_faiss.IndexFlatL2 = MagicMock(return_value=mock_index)
        store = FAISSVectorStore(3)
        mock_faiss.IndexFlatL2.assert_called_once_with(3)
        assert store.dimension == 3
        assert store.size == 0

    def test_zero_dimension_raises(self):
        with pytest.raises(ValueError, match="positive"):
            FAISSVectorStore(0)

    def test_negative_dimension_raises(self):
        with pytest.raises(ValueError, match="positive"):
            FAISSVectorStore(-5)


class TestAddEmbeddings:
    @patch("app.indexing.faiss_store.FAISSVectorStore._import_faiss")
    def test_add_increases_size(self, mock_import):
        mock_faiss = MagicMock()
        mock_import.return_value = mock_faiss
        mock_index = MagicMock()
        mock_index.ntotal = 0
        mock_faiss.IndexFlatL2.return_value = mock_index
        store = FAISSVectorStore(3)
        mock_index.add = MagicMock()
        mock_index.ntotal = 2
        chunks = [_make_embedded_chunk("a"), _make_embedded_chunk("b")]
        store.add_embeddings(chunks)
        mock_index.add.assert_called_once()

    @patch("app.indexing.faiss_store.FAISSVectorStore._import_faiss")
    def test_empty_list_raises(self, mock_import):
        mock_import.return_value = MagicMock()
        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store._dimension = 3
        store._index = MagicMock()
        store._index.ntotal = 0
        store._metadata = []
        with pytest.raises(ValueError, match="empty"):
            store.add_embeddings([])

    @patch("app.indexing.faiss_store.FAISSVectorStore._import_faiss")
    def test_dimension_mismatch_raises(self, mock_import):
        mock_import.return_value = MagicMock()
        store = FAISSVectorStore(3)
        bad_chunk = EmbeddedChunk(
            chunk=_make_chunk(),
            embedding=(0.1, 0.2),
            embedding_model="m",
            embedding_dimension=2,
        )
        with pytest.raises(ValueError, match="mismatch"):
            store.add_embeddings([bad_chunk])

    @patch("app.indexing.faiss_store.FAISSVectorStore._import_faiss")
    def test_inconsistent_dimensions_in_batch_raises(self, mock_import):
        mock_import.return_value = MagicMock()
        store = FAISSVectorStore(3)
        c1 = _make_embedded_chunk("a", (0.1, 0.2, 0.3))
        c2 = EmbeddedChunk(
            chunk=_make_chunk("b"),
            embedding=(0.1, 0.2),
            embedding_model="m",
            embedding_dimension=2,
        )
        with pytest.raises(ValueError, match="Inconsistent"):
            store.add_embeddings([c1, c2])


class TestSearch:
    def _make_store_with_vectors(self):
        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store._dimension = 3
        mock_index = MagicMock()
        mock_index.ntotal = 2
        mock_index.search.return_value = (
            np.array([[0.5, 1.2]]),
            np.array([[0, 1]]),
        )
        store._index = mock_index
        store._metadata = [
            {"chunk": {"symbol_name": "a"}, "embedding_model": "m", "embedding_dimension": 3},
            {"chunk": {"symbol_name": "b"}, "embedding_model": "m", "embedding_dimension": 3},
        ]
        return store

    def test_search_returns_results(self):
        store = self._make_store_with_vectors()
        results = store.search([0.1, 0.2, 0.3], top_k=2)
        assert len(results) == 2
        assert results[0]["distance"] == 0.5
        assert results[1]["distance"] == 1.2

    def test_search_empty_index_raises(self):
        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store._dimension = 3
        mock_index = MagicMock()
        mock_index.ntotal = 0
        store._index = mock_index
        store._metadata = []
        with pytest.raises(FAISSStoreError, match="empty"):
            store.search([0.1, 0.2, 0.3])

    def test_search_bad_top_k_raises(self):
        store = self._make_store_with_vectors()
        with pytest.raises(ValueError, match="positive"):
            store.search([0.1, 0.2, 0.3], top_k=0)

    def test_search_dimension_mismatch_raises(self):
        store = self._make_store_with_vectors()
        with pytest.raises(ValueError, match="mismatch"):
            store.search([0.1, 0.2])

    def test_search_skips_negative_indices(self):
        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store._dimension = 3
        mock_index = MagicMock()
        mock_index.ntotal = 2
        mock_index.search.return_value = (
            np.array([[0.5, 999.0]]),
            np.array([[0, -1]]),
        )
        store._index = mock_index
        store._metadata = [{"chunk": {}, "embedding_model": "m", "embedding_dimension": 3}]
        results = store.search([0.1, 0.2, 0.3], top_k=2)
        assert len(results) == 1


class TestSaveAndLoad:
    def test_save_creates_both_files(self, tmp_path, mock_faiss):
        base = tmp_path / "my_index"

        store = FAISSVectorStore.__new__(FAISSVectorStore)
        store._dimension = 3
        mock_index = MagicMock()
        mock_index.ntotal = 1
        store._index = mock_index
        store._metadata = [
            {"chunk": {"symbol_name": "a"}, "embedding_model": "m", "embedding_dimension": 3}
        ]

        mock_faiss.write_index = MagicMock()
        store.save(base)

        mock_faiss.write_index.assert_called_once()
        meta_file = base.with_suffix(".meta.json")
        assert meta_file.exists()
        data = json.loads(meta_file.read_text())
        assert data["dimension"] == 3
        assert data["vector_count"] == 1

    def test_load_round_trip(self, tmp_path, mock_faiss):
        base = tmp_path / "roundtrip"

        index_path = base.with_suffix(".index")
        meta_path = base.with_suffix(".meta.json")
        index_path.write_text("fake")
        with open(meta_path, "w") as f:
            json.dump(
                {
                    "version": "1.0",
                    "dimension": 3,
                    "vector_count": 1,
                    "metadata": [
                        {
                            "chunk": {"symbol_name": "x"},
                            "embedding_model": "m",
                            "embedding_dimension": 3,
                        }
                    ],
                },
                f,
            )

        mock_index = MagicMock()
        mock_index.ntotal = 1
        mock_faiss.read_index = MagicMock(return_value=mock_index)
        store = FAISSVectorStore.load(base)
        assert store.dimension == 3
        assert len(store._metadata) == 1

    def test_load_missing_index_file_raises(self, tmp_path):
        base = tmp_path / "missing"
        meta_path = base.with_suffix(".meta.json")
        meta_path.write_text("{}")
        with pytest.raises(FAISSStoreError, match="Index file not found"):
            FAISSVectorStore.load(base)

    def test_load_missing_meta_file_raises(self, tmp_path):
        base = tmp_path / "missing_meta"
        index_path = base.with_suffix(".index")
        index_path.write_text("fake")
        with pytest.raises(FAISSStoreError, match="Metadata file not found"):
            FAISSVectorStore.load(base)

    def test_load_invalid_json_raises(self, tmp_path):
        base = tmp_path / "bad_json"
        base.with_suffix(".index").write_text("fake")
        meta_path = base.with_suffix(".meta.json")
        meta_path.write_text("{invalid json!!!")
        with pytest.raises(FAISSStoreError, match="Failed to read metadata"):
            FAISSVectorStore.load(base)

    def test_load_invalid_dimension_raises(self, tmp_path):
        base = tmp_path / "bad_dim"
        base.with_suffix(".index").write_text("fake")
        meta_path = base.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({"version": "1.0", "dimension": -1, "vector_count": 0, "metadata": []}, f)
        with pytest.raises(FAISSStoreError, match="Invalid dimension"):
            FAISSVectorStore.load(base)


class TestImportError:
    def test_import_error_when_faiss_missing(self, monkeypatch):
        # See the equivalent test in test_embedding.py: sys.modules[name] must
        # be set to None to make the import fail. Popping the key lets the
        # installed package be re-imported and the expected error never fires.
        monkeypatch.setitem(sys.modules, "faiss", None)
        with pytest.raises(ImportError, match="faiss-cpu"):
            FAISSVectorStore(3)

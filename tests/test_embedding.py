import sys
from dataclasses import FrozenInstanceError
from unittest.mock import patch

# NOTE: the real packages are used here. Replacing them in sys.modules at
# module scope leaks into every test that runs afterwards -- it silently broke
# the end-to-end indexing tests, which need a working FAISS. Tests that want a
# stub patch it locally instead.
import numpy as np
import pytest

from app.indexing.chunker import Chunk, ChunkMetadata
from app.indexing.embedding import (
    EmbeddedChunk,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)


class TestEmbeddingProvider:
    """Tests for the abstract EmbeddingProvider interface."""

    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            EmbeddingProvider()

    def test_partial_implementation_raises_type_error(self):
        class IncompleteProvider(EmbeddingProvider):
            def embed_text(self, text):
                return []

        with pytest.raises(TypeError):
            IncompleteProvider()


class TestSentenceTransformerEmbeddingProvider:
    def _create_chunk(self, symbol_name="foo", text="def foo():\n    pass"):
        return Chunk(
            chunk_id="abc123",
            file_path="/tmp/test.py",
            relative_path="test.py",
            module_name="test",
            symbol_name=symbol_name,
            symbol_type="function",
            start_line=1,
            end_line=2,
            text=text,
            metadata=ChunkMetadata(
                parent_class=None,
                decorators=(),
                has_docstring=False,
                line_count=2,
            ),
        )

    def test_lazy_loading(self):
        provider = SentenceTransformerEmbeddingProvider()
        assert not provider.is_loaded

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_text_returns_list_of_floats(self, mock_st_cls):
        mock_st_cls.return_value.encode.return_value = np.array([0.1, 0.2, 0.3])
        provider = SentenceTransformerEmbeddingProvider()
        result = provider.embed_text("hello world")
        assert isinstance(result, list)
        assert all(isinstance(x, float) for x in result)
        assert result == [0.1, 0.2, 0.3]
        assert provider.is_loaded

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_text_empty_string_raises(self, mock_st_cls):
        provider = SentenceTransformerEmbeddingProvider()
        with pytest.raises(ValueError, match="empty"):
            provider.embed_text("")
        mock_st_cls.assert_not_called()

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_chunks_returns_list(self, mock_st_cls):
        mock_st_cls.return_value.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        provider = SentenceTransformerEmbeddingProvider()
        chunks = [self._create_chunk("a"), self._create_chunk("b")]
        result = provider.embed_chunks(chunks)
        assert len(result) == 2
        assert all(isinstance(ec, EmbeddedChunk) for ec in result)

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_chunks_preserves_order(self, mock_st_cls):
        mock_st_cls.return_value.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]])
        provider = SentenceTransformerEmbeddingProvider()
        chunks = [self._create_chunk("first"), self._create_chunk("second")]
        result = provider.embed_chunks(chunks)
        assert [ec.chunk.symbol_name for ec in result] == ["first", "second"]

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_chunks_empty_list_raises(self, mock_st_cls):
        provider = SentenceTransformerEmbeddingProvider()
        with pytest.raises(ValueError, match="empty"):
            provider.embed_chunks([])
        mock_st_cls.assert_not_called()

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_chunks_single_batch_call(self, mock_st_cls):
        mock_encode = mock_st_cls.return_value.encode
        mock_encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        provider = SentenceTransformerEmbeddingProvider()
        chunks = [self._create_chunk("a", "text1"), self._create_chunk("b", "text2")]
        provider.embed_chunks(chunks)
        mock_encode.assert_called_once()
        call_args = mock_encode.call_args[0][0]
        assert len(call_args) == 2
        # The encoded text is the chunk source prefixed with a provenance
        # header (module and symbol name), which is what makes symbol names
        # searchable; assert on containment rather than exact equality.
        assert "text1" in call_args[0]
        assert "text2" in call_args[1]
        assert all("Symbol:" in text for text in call_args)

    @patch("sentence_transformers.SentenceTransformer")
    def test_embed_chunks_deterministic_shape(self, mock_st_cls):
        mock_st_cls.return_value.encode.return_value = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        )
        provider = SentenceTransformerEmbeddingProvider()
        chunks = [self._create_chunk("a"), self._create_chunk("b"), self._create_chunk("c")]
        result = provider.embed_chunks(chunks)
        assert len(result) == 3
        assert all(ec.embedding_dimension == 2 for ec in result)

    def test_embedded_chunk_immutability(self):
        chunk = self._create_chunk()
        ec = EmbeddedChunk(
            chunk=chunk,
            embedding=(0.1, 0.2),
            embedding_model="test",
            embedding_dimension=2,
        )
        with pytest.raises(FrozenInstanceError):
            ec.embedding = (0.2, 0.3)

    def test_import_error_when_sentence_transformers_missing(self, monkeypatch):
        # Binding the name to None in sys.modules is what actually makes
        # `import sentence_transformers` raise ImportError. Merely popping the
        # entry lets the import machinery find the installed package again, so
        # this test only ever passed where the package was absent.
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        provider = SentenceTransformerEmbeddingProvider()
        with pytest.raises(ImportError, match="sentence-transformers"):
            provider.embed_text("hello")

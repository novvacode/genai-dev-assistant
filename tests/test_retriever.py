from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

# NOTE: the real packages are used here. Replacing them in sys.modules at
# module scope leaks into every test that runs afterwards -- it silently broke
# the end-to-end indexing tests, which need a working FAISS. Tests that want a
# stub patch it locally instead.
import pytest

from app.indexing.chunker import Chunk, ChunkMetadata
from app.indexing.embedding import EmbeddingProvider
from app.indexing.faiss_store import FAISSStoreError, FAISSVectorStore
from app.indexing.retriever import RetrievedChunk, Retriever, RetrieverError


def _make_chunk(name="foo", start_line=1):
    return Chunk(
        chunk_id="id1",
        file_path="/tmp/test.py",
        relative_path="test.py",
        module_name="test",
        symbol_name=name,
        symbol_type="function",
        start_line=start_line,
        end_line=start_line + 5,
        text=f"def {name}(): pass",
        metadata=ChunkMetadata(
            parent_class=None,
            decorators=(),
            has_docstring=False,
            line_count=1,
        ),
    )


def _fake_search_result(name, distance, start_line=1):
    chunk = _make_chunk(name, start_line)
    from dataclasses import asdict

    return {
        "chunk": asdict(chunk),
        "embedding_model": "test-model",
        "embedding_dimension": 3,
        "distance": distance,
    }


class TestRetrievedChunk:
    def test_frozen(self):
        rc = RetrievedChunk(chunk=_make_chunk(), similarity_score=0.5, rank=1)
        with pytest.raises(FrozenInstanceError):
            rc.rank = 2

    def test_fields(self):
        chunk = _make_chunk("bar", start_line=10)
        rc = RetrievedChunk(chunk=chunk, similarity_score=1.23, rank=3)
        assert rc.chunk.symbol_name == "bar"
        assert rc.similarity_score == 1.23
        assert rc.rank == 3


class TestRetrieverValidation:
    def test_empty_query_raises(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        retriever = Retriever(provider, store)
        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve("")

    def test_whitespace_query_raises(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        retriever = Retriever(provider, store)
        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve("   ")

    def test_zero_top_k_raises(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        retriever = Retriever(provider, store)
        with pytest.raises(ValueError, match="positive"):
            retriever.retrieve("hello", top_k=0)


class TestRetrieverRetrieve:
    def test_returns_retrieved_chunks(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.return_value = [0.1, 0.2, 0.3]
        store.search.return_value = [
            _fake_search_result("func_a", 0.5),
            _fake_search_result("func_b", 1.2),
        ]
        retriever = Retriever(provider, store)
        results = retriever.retrieve("how does foo work?")
        assert len(results) == 2
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert results[0].chunk.symbol_name == "func_a"
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[1].similarity_score == 1.2

    def test_uses_top_k(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.return_value = [0.1] * 3
        store.search.return_value = []
        retriever = Retriever(provider, store)
        retriever.retrieve("test", top_k=10)
        store.search.assert_called_once_with([0.1] * 3, 10)

    def test_embedding_failure_raises_retriever_error(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.side_effect = RuntimeError("model crash")
        retriever = Retriever(provider, store)
        with pytest.raises(RetrieverError, match="embed query"):
            retriever.retrieve("hello")

    def test_search_failure_raises_retriever_error(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.return_value = [0.1] * 3
        store.search.side_effect = FAISSStoreError("empty index")
        retriever = Retriever(provider, store)
        with pytest.raises(RetrieverError, match="search failed"):
            retriever.retrieve("hello")

    def test_dimension_mismatch_raises_retriever_error(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.return_value = [0.1] * 3
        store.search.side_effect = ValueError("dimension mismatch")
        retriever = Retriever(provider, store)
        with pytest.raises(RetrieverError, match="search failed"):
            retriever.retrieve("hello")

    def test_empty_results(self):
        provider = MagicMock(spec=EmbeddingProvider)
        store = MagicMock(spec=FAISSVectorStore)
        provider.embed_text.return_value = [0.1] * 3
        store.search.return_value = []
        retriever = Retriever(provider, store)
        results = retriever.retrieve("nothing matches")
        assert results == []


class TestDeserialiseChunk:
    def test_round_trip(self):
        from dataclasses import asdict

        from app.indexing.retriever import _deserialise_chunk

        original = _make_chunk("roundtrip", start_line=42)
        data = asdict(original)
        restored = _deserialise_chunk(data)
        assert restored == original

    def test_metadata_preserved(self):
        from dataclasses import asdict

        from app.indexing.retriever import _deserialise_chunk

        chunk = Chunk(
            chunk_id="id2",
            file_path="/tmp/a.py",
            relative_path="a.py",
            module_name="a",
            symbol_name="MyClass",
            symbol_type="class",
            start_line=10,
            end_line=20,
            text="class MyClass: pass",
            metadata=ChunkMetadata(
                parent_class=None,
                decorators=("@dataclass",),
                has_docstring=True,
                line_count=11,
            ),
        )
        data = asdict(chunk)
        restored = _deserialise_chunk(data)
        assert restored.metadata.decorators == ("@dataclass",)
        assert restored.metadata.has_docstring is True
        assert restored.metadata.line_count == 11

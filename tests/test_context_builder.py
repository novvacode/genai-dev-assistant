"""Tests for app.prompts.context_builder."""


# NOTE: the real packages are used here. Replacing them in sys.modules at
# module scope leaks into every test that runs afterwards -- it silently broke
# the end-to-end indexing tests, which need a working FAISS. Tests that want a
# stub patch it locally instead.

from app.indexing.chunker import Chunk, ChunkMetadata
from app.indexing.retriever import RetrievedChunk
from app.prompts.context_builder import _format_chunk, build_context


def _make_chunk(
    name="foo",
    relative_path="src/test.py",
    start_line=1,
    text=None,
):
    return Chunk(
        chunk_id="id-" + name,
        file_path=f"/tmp/{relative_path}",
        relative_path=relative_path,
        module_name="test",
        symbol_name=name,
        symbol_type="function",
        start_line=start_line,
        end_line=start_line + 5,
        text=text or f"def {name}(): pass",
        metadata=ChunkMetadata(
            parent_class=None,
            decorators=(),
            has_docstring=False,
            line_count=1,
        ),
    )


def test_format_chunk_includes_provenance():
    chunk = _make_chunk(name="bar", start_line=10)
    rc = RetrievedChunk(chunk=chunk, similarity_score=0.5, rank=1)
    result = _format_chunk(rc)

    assert "File: src/test.py" in result
    assert "Lines: 10-15" in result
    assert "Symbol: bar (function)" in result
    assert "def bar(): pass" in result


def test_format_chunk_trims_whitespace():
    chunk = _make_chunk(text="   \n  def foo(): pass  \n   ")
    rc = RetrievedChunk(chunk=chunk, similarity_score=0.0, rank=1)
    result = _format_chunk(rc)

    assert result.count("def foo(): pass") == 1
    # verify no leading/trailing blank lines from original whitespace
    lines = result.split("\n")
    assert lines[-1] == "def foo(): pass"


def test_build_context_empty_list():
    assert build_context([]) == ""


def test_build_context_single_chunk():
    chunk = _make_chunk(name="baz", relative_path="a.py")
    rc = RetrievedChunk(chunk=chunk, similarity_score=0.1, rank=1)
    result = build_context([rc])

    assert "File: a.py" in result
    assert "Symbol: baz" in result
    assert "def baz(): pass" in result


def test_build_context_multiple_chunks_separated():
    rc1 = RetrievedChunk(chunk=_make_chunk(name="a"), similarity_score=0.1, rank=1)
    rc2 = RetrievedChunk(
        chunk=_make_chunk(name="b", text="class B: pass"), similarity_score=0.5, rank=2
    )
    result = build_context([rc1, rc2])

    parts = result.split("\n\n")
    assert len(parts) == 2
    assert "def a(): pass" in parts[0]
    assert "class B: pass" in parts[1]


def test_build_context_preserves_order():
    chunks = [
        RetrievedChunk(chunk=_make_chunk(name="first"), similarity_score=0.1, rank=1),
        RetrievedChunk(chunk=_make_chunk(name="second"), similarity_score=0.2, rank=2),
        RetrievedChunk(chunk=_make_chunk(name="third"), similarity_score=0.3, rank=3),
    ]
    result = build_context(chunks)

    first = result.index("first")
    second = result.index("second")
    third = result.index("third")
    assert first < second < third

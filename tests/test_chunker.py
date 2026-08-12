"""Tests for the code chunker module."""

from app.indexing.chunker import ChunkMetadata, chunk_file
from app.indexing.parser import parse_file


def _parse(tmp_path, name, source):
    """Write source to a temp file and return the ParsedFile."""
    path = tmp_path / name
    path.write_text(source, encoding="utf-8", newline="")
    return parse_file(path)


def test_function_chunk(tmp_path):
    """A top-level function produces exactly one chunk."""
    source = '"""mod doc."""\n\ndef hello(name: str) -> str:\n    pass\n'
    parsed = _parse(tmp_path, "func.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.symbol_name == "hello"
    assert c.symbol_type == "function"
    assert c.start_line == 3
    assert "def hello" in c.text


def test_async_function_chunk(tmp_path):
    """An async function produces exactly one chunk."""
    source = "async def fetch(url):\n    return url\n"
    parsed = _parse(tmp_path, "async_fn.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.symbol_name == "fetch"
    assert c.symbol_type == "async_function"
    assert "async" in c.text


def test_class_chunk(tmp_path):
    """A class definition produces one chunk containing its full body."""
    source = "class Calculator:\n    def add(self, a, b):\n        return a + b\n"
    parsed = _parse(tmp_path, "cls.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.symbol_name == "Calculator"
    assert c.symbol_type == "class"
    assert "add" in c.text
    assert c.start_line == 1


def test_empty_parsed_file(tmp_path):
    """A file with no top-level symbols yields no chunks."""
    parsed = _parse(tmp_path, "empty.py", "")
    assert chunk_file(parsed) == []


def test_no_symbols_file(tmp_path):
    """A file with only imports/docstring yields no chunks."""
    source = '"""Just a doc."""\nimport os\n'
    parsed = _parse(tmp_path, "imp_only.py", source)
    assert chunk_file(parsed) == []


def test_metadata_fields(tmp_path):
    """Some metadata fields are populated correctly."""
    source = '@decorator\ndef foo():\n    """A docstring."""\n    pass\n'
    parsed = _parse(tmp_path, "meta.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    c = chunks[0]
    assert isinstance(c.metadata, ChunkMetadata)
    assert c.metadata.has_docstring is True
    assert c.metadata.decorators == ("decorator",)
    assert c.metadata.parent_class is None
    assert c.metadata.line_count > 0


def test_class_method_not_separate(tmp_path):
    """Methods inside a class should not become standalone chunks."""
    source = "class A:\n    def m1(self):\n        pass\n    def m2(self):\n        pass\n"
    parsed = _parse(tmp_path, "class_methods.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    assert chunks[0].symbol_name == "A"


def test_preserved_formatting(tmp_path):
    """Original indentation and blank lines must be conserved."""
    source = "def aligned():\n    x = 1\n\n    y = 2\n    return x + y\n"
    parsed = _parse(tmp_path, "fmt.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 1
    text = chunks[0].text
    assert "    x = 1" in text
    assert "\n\n" in text
    assert text.startswith("def aligned()")


def test_chunk_id_determinism(tmp_path):
    """Repeating chunking on the same source yields identical IDs."""
    source = "def bar(): pass\n"
    parsed1 = _parse(tmp_path, "a.py", source)
    parsed2 = _parse(tmp_path, "a.py", source)
    ids1 = [c.chunk_id for c in chunk_file(parsed1)]
    ids2 = [c.chunk_id for c in chunk_file(parsed2)]
    assert ids1 == ids2


def test_different_symbols_different_ids(tmp_path):
    """Distinct symbols should not share chunk IDs."""
    source = "def a(): pass\n\ndef b(): pass\n"
    parsed = _parse(tmp_path, "multi.py", source)
    chunks = chunk_file(parsed)
    assert len(chunks) == 2
    assert chunks[0].chunk_id != chunks[1].chunk_id

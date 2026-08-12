"""Tests for the Python source parser.

The tests exercise ``parse_file`` and the associated data classes defined in
``app/indexing/parser.py``.  Temporary files are created using the ``tmp_path``
fixture so that the test suite never touches the real project files.
"""

from pathlib import Path

import pytest

from app.indexing.parser import (
    ParsedFile,
    ParserError,
    parse_file,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    """Helper that writes *content* to *name* under *tmp_path* and returns the Path."""
    file_path = tmp_path / name
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ---------------------------------------------------------------------------
# Module docstring
# ---------------------------------------------------------------------------


def test_module_docstring_extraction(tmp_path: Path) -> None:
    src = '"""Top level module docstring."""\n\n# No code\n'
    path = _write(tmp_path, "mod.py", src)
    parsed = parse_file(path)
    assert parsed.module_docstring == "Top level module docstring."


def test_no_module_docstring(tmp_path: Path) -> None:
    src = "x = 1\n"
    path = _write(tmp_path, "no_doc.py", src)
    parsed = parse_file(path)
    assert parsed.module_docstring is None


# ---------------------------------------------------------------------------
# Function extraction
# ---------------------------------------------------------------------------


def test_function_extraction(tmp_path: Path) -> None:
    src = 'def hello(name: str) -> str:\n    """Greet somebody."""\n    return f\'Hello {name}\'\n'
    path = _write(tmp_path, "func.py", src)
    parsed = parse_file(path)
    symbols = [s for s in parsed.symbols if s.symbol_type == "function"]
    assert len(symbols) == 1
    fn = symbols[0]
    assert fn.name == "hello"
    assert fn.docstring == "Greet somebody."
    assert fn.parent_class is None
    assert "def hello" in fn.source_code


def test_async_function_extraction(tmp_path: Path) -> None:
    src = "async def fetch(url):\n    return await something(url)\n"
    path = _write(tmp_path, "async_fn.py", src)
    parsed = parse_file(path)
    async_syms = [s for s in parsed.symbols if s.symbol_type == "async_function"]
    assert len(async_syms) == 1
    af = async_syms[0]
    assert af.name == "fetch"
    assert af.parent_class is None
    assert "async def fetch" in af.source_code


def test_function_line_numbers(tmp_path: Path) -> None:
    src = "x = 1\n\n\ndef target():\n    pass\n"
    path = _write(tmp_path, "lines.py", src)
    parsed = parse_file(path)
    fn = parsed.symbols[0]
    assert fn.start_line == 4
    assert fn.end_line == 5


# ---------------------------------------------------------------------------
# Class extraction
# ---------------------------------------------------------------------------


def test_class_extraction(tmp_path: Path) -> None:
    src = 'class Calculator:\n    """Calculator utilities."""\n    pass\n'
    path = _write(tmp_path, "cls.py", src)
    parsed = parse_file(path)
    class_syms = [s for s in parsed.symbols if s.symbol_type == "class"]
    assert len(class_syms) == 1
    cls = class_syms[0]
    assert cls.name == "Calculator"
    assert cls.parent_class is None
    assert "class Calculator" in cls.source_code


def test_parent_class_detection(tmp_path: Path) -> None:
    src = "class Calculator:\n    def add(self, a, b):\n        return a + b\n"
    path = _write(tmp_path, "parent.py", src)
    parsed = parse_file(path)
    fn_syms = [s for s in parsed.symbols if s.symbol_type == "function"]
    assert len(fn_syms) == 1
    assert fn_syms[0].parent_class == "Calculator"


def test_nested_class_methods(tmp_path: Path) -> None:
    src = (
        "class Calculator:\n"
        "    def add(self, a, b):\n"
        "        return a + b\n"
        "\n"
        "    def _private(self):\n"
        "        pass\n"
    )
    path = _write(tmp_path, "meth.py", src)
    parsed = parse_file(path)
    func_syms = [s for s in parsed.symbols if s.symbol_type == "function"]
    assert len(func_syms) == 2
    assert {s.parent_class for s in func_syms} == {"Calculator"}
    assert {s.name for s in func_syms} == {"add", "_private"}


# ---------------------------------------------------------------------------
# Decorator extraction
# ---------------------------------------------------------------------------


def test_decorator_extraction(tmp_path: Path) -> None:
    src = "@custom_decorator\n@pkg.other_deco(arg=1)\ndef decorated():\n    pass\n"
    path = _write(tmp_path, "decor.py", src)
    parsed = parse_file(path)
    sym = next(s for s in parsed.symbols if s.name == "decorated")
    assert sym.decorators == ("custom_decorator", "pkg.other_deco(arg=1)")


def test_no_decorators(tmp_path: Path) -> None:
    src = "def plain():\n    pass\n"
    path = _write(tmp_path, "plain.py", src)
    parsed = parse_file(path)
    sym = next(s for s in parsed.symbols if s.name == "plain")
    assert sym.decorators == ()


def test_class_decorator(tmp_path: Path) -> None:
    src = "@dataclass(frozen=True)\nclass Config:\n    value: int = 0\n"
    path = _write(tmp_path, "cdec.py", src)
    parsed = parse_file(path)
    cls = next(s for s in parsed.symbols if s.symbol_type == "class")
    assert cls.decorators == ("dataclass(frozen=True)",)


# ---------------------------------------------------------------------------
# Import extraction
# ---------------------------------------------------------------------------


def test_import_extraction(tmp_path: Path) -> None:
    src = "import os\nfrom sys import path as sys_path\n\ndef f():\n    pass\n"
    path = _write(tmp_path, "imp.py", src)
    parsed = parse_file(path)
    assert "import os" in parsed.imports
    assert "from sys import path as sys_path" in parsed.imports


def test_no_imports(tmp_path: Path) -> None:
    src = "x = 1\n"
    path = _write(tmp_path, "no_imp.py", src)
    parsed = parse_file(path)
    assert parsed.imports == ()


# ---------------------------------------------------------------------------
# Source code extraction
# ---------------------------------------------------------------------------


def test_source_code_extraction(tmp_path: Path) -> None:
    src = "def greet():\n    return 'hi'\n"
    path = _write(tmp_path, "src.py", src)
    parsed = parse_file(path)
    fn = parsed.symbols[0]
    assert "def greet" in fn.source_code
    assert "return 'hi'" in fn.source_code


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "empty.py", "")
    parsed = parse_file(path)
    assert isinstance(parsed, ParsedFile)
    assert parsed.symbols == ()
    assert parsed.imports == ()
    assert parsed.module_docstring is None


def test_syntax_error_handling(tmp_path: Path) -> None:
    src = "def broken("
    path = _write(tmp_path, "bad.py", src)
    with pytest.raises(ParserError) as exc:
        parse_file(path)
    assert "was never closed" in str(exc.value)


def test_bom_handling(tmp_path: Path) -> None:
    bom = "\ufeff"
    src = bom + '"""BOM docstring."""\n\ndef foo():\n    pass\n'
    path = _write(tmp_path, "bom.py", src)
    parsed = parse_file(path)
    assert parsed.module_docstring == "BOM docstring."
    fn = next(s for s in parsed.symbols if s.name == "foo")
    assert fn is not None


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ParserError):
        parse_file(tmp_path / "does_not_exist.py")


def test_path_is_directory(tmp_path: Path) -> None:
    with pytest.raises(ParserError):
        parse_file(tmp_path)


def test_unicode_decode_error(tmp_path: Path) -> None:
    bad_bytes = b"\xff\xfe\x00\x00"
    file_path = tmp_path / "bad_enc.py"
    file_path.write_bytes(bad_bytes)
    with pytest.raises(ParserError) as exc:
        parse_file(file_path)
    assert "decode" in str(exc.value).lower()


# ---------------------------------------------------------------------------
# ParsedFile and CodeSymbol dataclass properties
# ---------------------------------------------------------------------------


def test_parsed_file_is_frozen(tmp_path: Path) -> None:
    src = "x = 1\n"
    path = _write(tmp_path, "frozen.py", src)
    parsed = parse_file(path)
    with pytest.raises(AttributeError):
        parsed.module_docstring = "changed"


def test_code_symbol_is_frozen(tmp_path: Path) -> None:
    src = "def f():\n    pass\n"
    path = _write(tmp_path, "symfrozen.py", src)
    parsed = parse_file(path)
    sym = parsed.symbols[0]
    with pytest.raises(AttributeError):
        sym.name = "changed"


def test_file_metadata_in_parsed_file(tmp_path: Path) -> None:
    src = "pass\n"
    path = _write(tmp_path, "meta.py", src)
    parsed = parse_file(path)
    assert parsed.file_metadata.file_name == "meta.py"
    assert parsed.file_metadata.size > 0

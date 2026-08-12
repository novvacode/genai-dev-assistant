"""Tests for the repository scanner.

The tests use the ``tmp_path`` fixture provided by pytest to create isolated
temporary directories and files.  Each test verifies a specific behaviour of
``RepositoryScanner`` defined in ``app/indexing/scanner.py``.
"""

from datetime import datetime
from pathlib import Path

import pytest

from app.indexing import RepositoryScanner

# ---------------------------------------------------------------------------
# Happy-path behaviours
# ---------------------------------------------------------------------------


def test_empty_repository(tmp_path: Path) -> None:
    """Scanning an empty directory should return an empty list."""
    scanner = RepositoryScanner(tmp_path)
    assert scanner.scan() == []


def test_nested_directories(tmp_path: Path) -> None:
    """Files in nested directories are discovered with correct relative paths."""
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    (nested / "mod.py").write_text("x = 1", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    results = scanner.scan()
    assert len(results) == 1
    meta = results[0]
    assert meta.relative_path.replace("\\", "/") == "a/b/mod.py"
    assert meta.file_name == "mod.py"


def test_ignored_folders(tmp_path: Path) -> None:
    """Files inside ignored directories are not returned."""
    ignored_names = [".git", "__pycache__", ".venv", "node_modules"]
    for name in ignored_names:
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}_mod.py").write_text("# ignored", encoding="utf-8")

    # A regular .py file that *should* be detected.
    (tmp_path / "good.py").write_text("y = 2", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    results = scanner.scan()
    assert len(results) == 1
    assert results[0].file_name == "good.py"


def test_multiple_python_and_non_python_files(tmp_path: Path) -> None:
    """Only ``.py`` files should be listed, irrespective of other file types."""
    (tmp_path / "a.py").write_text("a = 1", encoding="utf-8")
    (tmp_path / "b.txt").write_text("not python", encoding="utf-8")
    (tmp_path / "c.py").write_text("c = 3", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    results = scanner.scan()
    assert {r.file_name for r in results} == {"a.py", "c.py"}


def test_non_python_files_excluded(tmp_path: Path) -> None:
    """Non-Python files should not appear in scan results at all."""
    (tmp_path / "readme.md").write_text("# Project", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    assert scanner.scan() == []


# ---------------------------------------------------------------------------
# Metadata correctness
# ---------------------------------------------------------------------------


def test_file_metadata_fields(tmp_path: Path) -> None:
    """Metadata fields should correctly reflect the underlying file."""
    content = "x = 10\n"
    file_path = tmp_path / "sample.py"
    file_path.write_text(content, encoding="utf-8", newline="")

    scanner = RepositoryScanner(tmp_path)
    meta = scanner.scan()[0]

    assert meta.size == len(content.encode("utf-8"))
    assert isinstance(meta.file_path, str)
    assert isinstance(meta.relative_path, str)
    assert meta.file_name == "sample.py"
    assert isinstance(meta.last_modified, datetime)


def test_file_metadata_absolute_path(tmp_path: Path) -> None:
    """file_path should be an absolute, resolved path."""
    file_path = tmp_path / "abs_test.py"
    file_path.write_text("pass", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    meta = scanner.scan()[0]
    assert Path(meta.file_path).is_absolute()
    assert Path(meta.file_path).exists()


# ---------------------------------------------------------------------------
# Dual API: scan() vs scan_iter()
# ---------------------------------------------------------------------------


def test_scan_iter_yields_correct_count(tmp_path: Path) -> None:
    """scan_iter should yield the same items as scan(), one at a time."""
    for i in range(5):
        (tmp_path / f"mod{i}.py").write_text(f"x{i} = {i}", encoding="utf-8")

    scanner = RepositoryScanner(tmp_path)
    from_list = scanner.scan()
    from_iter = list(scanner.scan_iter())
    assert len(from_list) == len(from_iter) == 5
    assert {s.file_name for s in from_list} == {s.file_name for s in from_iter}


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_invalid_repository_path(tmp_path: Path) -> None:
    """Providing a non-existent path should raise ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        RepositoryScanner(tmp_path / "does_not_exist")


def test_file_instead_of_directory(tmp_path: Path) -> None:
    """Providing a file instead of a directory should raise ``NotADirectoryError``."""
    file_path = tmp_path / "not_a_dir.py"
    file_path.write_text("pass", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        RepositoryScanner(file_path)


# ---------------------------------------------------------------------------
# Custom ignore patterns
# ---------------------------------------------------------------------------


def test_custom_ignore_patterns(tmp_path: Path) -> None:
    """Custom ignore patterns override the defaults."""
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cache.py").write_text("# cached", encoding="utf-8")
    (tmp_path / "custom_ignore").mkdir()
    (tmp_path / "custom_ignore" / "skip.py").write_text("# skip", encoding="utf-8")
    (tmp_path / "keep.py").write_text("# keep", encoding="utf-8")

    custom = frozenset({"custom_ignore"})
    scanner = RepositoryScanner(tmp_path, ignore_patterns=custom)
    names = {m.file_name for m in scanner.scan()}
    assert "cache.py" in names  # __pycache__ not ignored with custom set
    assert "skip.py" not in names  # custom_ignore is ignored
    assert "keep.py" in names

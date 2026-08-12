"""Tests for the generation service's own logic.

Provider calls are stubbed; what is under test is response cleaning, prompt
assembly, cache-key identity, and task validation.
"""

from __future__ import annotations

import pytest

from app.services import generator
from app.services.generator import (
    GenerationError,
    build_retrieval_query,
    clean_response,
    generate,
)


@pytest.fixture
def py_file(tmp_path):
    path = tmp_path / "widget.py"
    path.write_text(
        '"""Widget helpers."""\n\n'
        "import json\n\n\n"
        "def build_widget(name):\n"
        "    return {'name': name}\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# clean_response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("```python\ndef f():\n    pass\n```", "def f():\n    pass"),
        # A bare fence and non-`python` tags are just as common as ```python,
        # and matching only the latter left stray backticks in the output.
        ("```\ndef f():\n    pass\n```", "def f():\n    pass"),
        ("```py\ndef f():\n    pass\n```", "def f():\n    pass"),
        ("```Python\nx = 1\n```", "x = 1"),
        ("no fence at all", "no fence at all"),
        ("  \n  spaced  \n ", "spaced"),
    ],
)
def test_clean_response_strips_code_fences(raw, expected):
    assert clean_response(raw) == expected


def test_clean_response_keeps_a_trailing_fence_without_an_opening_one():
    """Prose that merely ends in a fence must not be truncated."""
    text = "Here is the review.\n\nExample:\n```"
    assert clean_response(text).endswith("```")


# ---------------------------------------------------------------------------
# Retrieval query construction
# ---------------------------------------------------------------------------


def test_retrieval_query_describes_the_file(py_file):
    """The query must describe the code, not merely repeat its path.

    Passing the file path string as the query compared a path against code
    bodies, which made retrieval close to arbitrary.
    """
    query = build_retrieval_query(py_file.read_text(encoding="utf-8"), py_file)
    assert "Widget helpers" in query
    assert "build_widget" in query


def test_retrieval_query_falls_back_for_unparsable_files(tmp_path):
    broken = tmp_path / "broken.py"
    broken.write_text("def oops(:\n", encoding="utf-8")
    query = build_retrieval_query(broken.read_text(encoding="utf-8"), broken)
    assert query
    assert "oops" in query


def test_retrieval_query_is_bounded(tmp_path):
    big = tmp_path / "big.py"
    big.write_text("x = 1\n" * 20000, encoding="utf-8")
    query = build_retrieval_query(big.read_text(encoding="utf-8"), big, max_chars=500)
    assert len(query) <= 500


# ---------------------------------------------------------------------------
# generate()
# ---------------------------------------------------------------------------


def test_unknown_task_raises_value_error(py_file):
    with pytest.raises(ValueError, match="Unknown task"):
        generate("translate", str(py_file))


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate("review", str(tmp_path / "nope.py"))


def test_non_utf8_file_raises_generation_error(tmp_path):
    binary = tmp_path / "binary.py"
    binary.write_bytes(b"\xff\xfe\x00\x01 not text")
    with pytest.raises(GenerationError, match="UTF-8"):
        generate("review", str(binary))


def test_prompt_contains_the_source(py_file, echo_provider):
    result = generate("review", str(py_file))
    assert "build_widget" in result


def test_no_context_block_without_a_repo(py_file, echo_provider):
    result = generate("docstring", str(py_file))
    assert "repository_context" not in result


def test_context_block_is_framed_when_present(py_file, echo_provider, monkeypatch):
    monkeypatch.setattr(
        generator, "_retrieve_context", lambda *a, **k: "--- File: other.py ---\ncode"
    )
    result = generate("review", str(py_file), repo_path="/some/repo")
    assert "<repository_context>" in result
    assert "other.py" in result


def test_tests_task_supplies_the_module_name(py_file, echo_provider):
    result = generate("tests", str(py_file))
    assert "from widget import" in result


# ---------------------------------------------------------------------------
# Cache identity
# ---------------------------------------------------------------------------


def test_second_call_is_served_from_cache(py_file, echo_provider):
    generate("review", str(py_file))
    generate("review", str(py_file))
    assert echo_provider.generate.call_count == 1


def test_no_cache_forces_a_fresh_call(py_file, echo_provider):
    generate("review", str(py_file))
    generate("review", str(py_file), use_cache=False)
    assert echo_provider.generate.call_count == 2


def test_different_tasks_do_not_share_an_entry(py_file, echo_provider):
    generate("review", str(py_file))
    generate("docstring", str(py_file))
    assert echo_provider.generate.call_count == 2


def test_changed_context_invalidates_the_cache(py_file, echo_provider, monkeypatch):
    """Re-indexing changes the context, so the cached answer must not be reused.

    Keying on the file's contents alone would return the answer built from the
    stale index.
    """
    monkeypatch.setattr(generator, "_retrieve_context", lambda *a, **k: "context v1")
    generate("review", str(py_file), repo_path="/repo")

    monkeypatch.setattr(generator, "_retrieve_context", lambda *a, **k: "context v2")
    generate("review", str(py_file), repo_path="/repo")

    assert echo_provider.generate.call_count == 2


def test_changed_file_contents_invalidate_the_cache(py_file, echo_provider):
    generate("review", str(py_file))
    py_file.write_text("def different():\n    return 0\n", encoding="utf-8")
    generate("review", str(py_file))
    assert echo_provider.generate.call_count == 2


# ---------------------------------------------------------------------------
# GenerationResult
# ---------------------------------------------------------------------------


def test_detailed_result_reports_zero_chunks_without_a_repo(py_file, echo_provider):
    from app.services.generator import generate_detailed

    result = generate_detailed("review", str(py_file))
    assert result.context_chunks == 0
    assert result.cached is False
    assert result.model == "echo-model"


def test_detailed_result_counts_injected_chunks(py_file, echo_provider, monkeypatch):
    from app.services.generator import generate_detailed

    two_chunks = (
        "--- File: a.py, Lines: 1-2, Symbol: a (function) ---\ncode\n\n"
        "--- File: b.py, Lines: 3-4, Symbol: b (function) ---\ncode"
    )
    monkeypatch.setattr(generator, "_retrieve_context", lambda *a, **k: two_chunks)
    result = generate_detailed("review", str(py_file), repo_path="/repo")
    assert result.context_chunks == 2


def test_detailed_result_flags_a_cache_hit(py_file, echo_provider):
    from app.services.generator import generate_detailed

    assert generate_detailed("review", str(py_file)).cached is False
    assert generate_detailed("review", str(py_file)).cached is True

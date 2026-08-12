"""Tests for repository‑aware generation functions in ``app.services.generator``.

The real retrieval pipeline requires a FAISS index on disk, which we avoid in
unit tests.  Instead we mock ``_retrieve_context`` to return a deterministic
string and we mock the LLM provider selected by ``app.providers.factory`` so
that ``generate`` simply echoes the prompt it receives.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from app.services import generator


@pytest.fixture
def temp_py_file():
    """Create a temporary Python file containing a simple function."""
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    os.write(fd, b"def foo():\n    return 42\n")
    os.close(fd)
    yield path
    os.remove(path)


def test_generate_docstrings_with_repo_injects_context(temp_py_file):
    dummy_context = "--- CONTEXT DUMMY ---"
    # Mock the internal context retrieval.
    with patch.object(generator, "_retrieve_context", return_value=dummy_context):
        # Mock the provider factory to return a provider whose ``generate``
        # echoes the prompt.
        import app.services.generator as gen_mod

        mock_provider = MagicMock()
        mock_provider.generate.side_effect = lambda p: p
        with patch.object(gen_mod, "get_provider", return_value=mock_provider):
            result = generator.generate_docstrings(temp_py_file, repo_path="/some/repo")
            assert dummy_context in result
            assert "def foo():" in result


def test_generate_docstrings_without_repo_no_context(temp_py_file):
    import app.services.generator as gen_mod

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = lambda p: p
    with patch.object(gen_mod, "get_provider", return_value=mock_provider):
        result = generator.generate_docstrings(temp_py_file, repo_path=None)
        # No context placeholder should appear.
        assert "---" not in result
        assert "def foo():" in result

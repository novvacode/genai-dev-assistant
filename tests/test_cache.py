"""Tests for the caching layer used by the generator.

The tests replace the module‑level ``cache`` with a fresh :class:`InMemoryCache`
instance and mock the LLM provider to verify that a cache hit skips the provider
call.
"""

import os
import tempfile
from unittest.mock import MagicMock

import pytest

from app.cache.cache import InMemoryCache
from app.services import generator


@pytest.fixture
def temp_file_one():
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    os.write(fd, b"def foo():\n    return 1\n")
    os.close(fd)
    yield path
    os.remove(path)


@pytest.fixture
def temp_file_two():
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    os.write(fd, b"def bar():\n    return 2\n")
    os.close(fd)
    yield path
    os.remove(path)


def test_cache_hits_prevent_provider_call(monkeypatch, temp_file_one):
    # Use a clean in‑memory cache for this test.
    test_cache = InMemoryCache()
    monkeypatch.setattr(generator, "cache", test_cache, raising=False)

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = lambda p: f"RESULT:{p}"
    mock_provider.__class__.__name__ = "MockProvider"
    mock_provider.model_name = "mock-model"
    monkeypatch.setattr(generator, "get_provider", lambda: mock_provider)

    # First call – cache miss, provider invoked.
    result1 = generator.generate_docstrings(temp_file_one, repo_path=None)
    assert result1.startswith("RESULT")
    assert mock_provider.generate.call_count == 1

    # Second call – should be a cache hit, provider not called again.
    result2 = generator.generate_docstrings(temp_file_one, repo_path=None)
    assert result2 == result1
    assert mock_provider.generate.call_count == 1  # unchanged


def test_cache_separate_keys_for_different_files(monkeypatch, temp_file_one, temp_file_two):
    test_cache = InMemoryCache()
    monkeypatch.setattr(generator, "cache", test_cache, raising=False)

    mock_provider = MagicMock()
    mock_provider.generate.side_effect = lambda p: f"OUT:{p}"
    mock_provider.__class__.__name__ = "MockProvider"
    mock_provider.model_name = "mock-model"
    monkeypatch.setattr(generator, "get_provider", lambda: mock_provider)

    res1 = generator.generate_docstrings(temp_file_one, repo_path=None)
    res2 = generator.generate_docstrings(temp_file_two, repo_path=None)
    # Different files should produce different cache entries, thus two provider calls.
    assert mock_provider.generate.call_count == 2
    assert res1 != res2

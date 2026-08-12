"""Shared pytest configuration.

Two things are arranged here for every test:

1. The ``groq`` SDK is replaced with a stub.  Constructing a real client is a
   network-capable object built from a real API key, and no unit test should
   depend on either.
2. Redis and any developer ``.env`` values are neutralised, so the suite
   behaves identically on a laptop with a running Redis and in CI without one.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Stub the Groq SDK before any application module imports it.
# ---------------------------------------------------------------------------
_mock_groq = MagicMock(name="groq")
_mock_client = MagicMock(name="GroqClient")
_mock_groq.Groq.return_value = _mock_client
_mock_client.chat.completions.create.return_value = MagicMock(
    choices=[MagicMock(message=MagicMock(content="mocked LLM response"))]
)
sys.modules["groq"] = _mock_groq


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch):
    """Give every test a predictable, offline configuration.

    ``CACHE_ENABLED=0`` forces the in-memory cache.  Without it the suite
    picks up a developer's live Redis (or hangs on connection timeouts), and
    results leak between test runs through a shared server.
    """
    monkeypatch.setenv("CACHE_ENABLED", "0")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    # The cache singleton is built at import time, before this fixture runs,
    # so the environment variable alone cannot undo a Redis backend that was
    # already selected. Rebind it explicitly, and give each test a clean
    # store so cached responses never leak across tests.
    import app.cache.cache as cache_module
    from app.services import generator

    fresh = cache_module.InMemoryCache()
    monkeypatch.setattr(cache_module, "cache", fresh)
    monkeypatch.setattr(generator, "cache", fresh)


@pytest.fixture
def in_memory_cache():
    """Return the per-test :class:`InMemoryCache` bound by the autouse fixture."""
    from app.services import generator

    return generator.cache


@pytest.fixture
def echo_provider(monkeypatch):
    """Replace the provider factory with one that echoes the prompt back."""
    from app.services import generator

    provider = MagicMock()
    provider.generate.side_effect = lambda prompt: prompt
    provider.model_name = "echo-model"
    monkeypatch.setattr(generator, "get_provider", lambda: provider)
    return provider


@pytest.fixture
def sample_repo(tmp_path):
    """Create a small two-package repository for indexing tests."""
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "math_utils.py").write_text(
        '"""Arithmetic helpers."""\n\n\n'
        "def add(a, b):\n"
        '    """Add two numbers."""\n'
        "    return a + b\n\n\n"
        "def divide(a, b):\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (pkg / "text_utils.py").write_text(
        '"""String helpers."""\n\n\n'
        "class TextCleaner:\n"
        "    def strip_all(self, value):\n"
        "        return value.strip()\n",
        encoding="utf-8",
    )
    return tmp_path

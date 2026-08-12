"""Tests for cache backend selection and the in-memory implementation."""

from __future__ import annotations

import sys
import time
from unittest.mock import MagicMock

import pytest

from app.cache.cache import Cache, InMemoryCache, get_cache

# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_unreachable_redis_falls_back_to_memory(monkeypatch):
    """The decisive bug: a dead Redis must not be selected.

    ``redis.StrictRedis`` connects lazily, so constructing it never fails.
    Without an explicit probe an unreachable server was chosen happily and
    every request then died with ConnectionError on the first cache read.
    """
    monkeypatch.setenv("CACHE_ENABLED", "1")
    monkeypatch.setenv("REDIS_HOST", "127.0.0.1")
    # An unassigned high port: nothing is listening.
    monkeypatch.setenv("REDIS_PORT", "6399")
    assert isinstance(get_cache(), InMemoryCache)


def test_cache_disabled_uses_memory(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "0")
    assert isinstance(get_cache(), InMemoryCache)


def test_reachable_redis_is_selected(monkeypatch):
    """When PING succeeds, RedisCache is used."""
    monkeypatch.setenv("CACHE_ENABLED", "1")

    fake_client = MagicMock()
    fake_client.ping.return_value = True
    fake_redis = MagicMock()
    fake_redis.StrictRedis.return_value = fake_client
    fake_redis.RedisError = Exception
    monkeypatch.setitem(sys.modules, "redis", fake_redis)
    monkeypatch.delitem(sys.modules, "app.cache.redis_cache", raising=False)

    backend = get_cache()
    assert backend.__class__.__name__ == "RedisCache"
    fake_client.ping.assert_called_once()


def test_redis_import_failure_falls_back(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "1")
    monkeypatch.setitem(sys.modules, "redis", None)
    monkeypatch.delitem(sys.modules, "app.cache.redis_cache", raising=False)
    assert isinstance(get_cache(), InMemoryCache)


# ---------------------------------------------------------------------------
# InMemoryCache
# ---------------------------------------------------------------------------


def test_round_trip():
    cache = InMemoryCache()
    cache.set("k", "v")
    assert cache.get("k") == "v"


def test_missing_key_returns_none():
    assert InMemoryCache().get("absent") is None


def test_entries_expire():
    cache = InMemoryCache()
    cache.set("k", "v", ttl=1)
    assert cache.get("k") == "v"
    time.sleep(1.1)
    assert cache.get("k") is None


def test_no_ttl_means_no_expiry():
    cache = InMemoryCache()
    cache.set("k", "v")
    time.sleep(0.05)
    assert cache.get("k") == "v"


def test_clear_empties_the_store():
    cache = InMemoryCache()
    cache.set("a", "1")
    cache.set("b", "2")
    cache.clear()
    assert len(cache) == 0
    assert cache.get("a") is None


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------


def _key(**overrides):
    params = {
        "task": "review",
        "prompt": "prompt body",
        "provider_name": "GroqProvider",
        "model_name": "llama-3.1-8b-instant",
    }
    params.update(overrides)
    return Cache.make_key(**params)


def test_identical_inputs_produce_identical_keys():
    assert _key() == _key()


@pytest.mark.parametrize(
    "field, value",
    [
        ("task", "docstring"),
        ("prompt", "a different prompt"),
        ("provider_name", "OpenAIProvider"),
        ("model_name", "gpt-4o-mini"),
    ],
)
def test_every_component_changes_the_key(field, value):
    assert _key() != _key(**{field: value})


def test_keys_are_namespaced():
    """A shared Redis database must be clearable without collateral damage."""
    assert _key().startswith("genai:")


def test_non_string_model_name_does_not_raise():
    assert _key(model_name=MagicMock())

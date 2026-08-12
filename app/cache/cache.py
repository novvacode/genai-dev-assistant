"""Caching abstraction for expensive LLM responses.

Two implementations are provided: :class:`RedisCache` (in ``redis_cache.py``)
and an :class:`InMemoryCache` fallback.  :func:`get_cache` picks Redis when a
server is actually reachable and silently degrades to the in-memory store
otherwise, so the application never hard-depends on Redis being up.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

#: Prefix applied to every key so the cache can be cleared without touching
#: unrelated keys in a shared Redis database.
KEY_PREFIX = "genai:v1:"


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------


class Cache(ABC):
    """Abstract cache interface used by the generator."""

    @abstractmethod
    def get(self, key: str) -> str | None:
        """Return the cached value for *key* or ``None`` if missing/expired."""
        ...

    @abstractmethod
    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        """Store *value* under *key* with an optional *ttl* (seconds)."""
        ...

    @abstractmethod
    def clear(self) -> None:
        """Remove every entry owned by this cache."""
        ...

    @staticmethod
    def make_key(
        task: str,
        prompt: str,
        provider_name: str,
        model_name: str,
    ) -> str:
        """Create a reproducible cache key for a generation request.

        The key is derived from the **fully rendered prompt**, not from the
        source file alone.  Hashing the prompt means retrieved repository
        context is part of the identity of the request: re-indexing a
        repository changes the context, changes the prompt, and therefore
        changes the key.  Keying on the file path or its contents alone would
        serve a stale answer built from an outdated index.
        """
        # Coerce each component: callers pass provider attributes straight
        # through, and a provider whose `model_name` is not a plain string
        # should degrade to a stable key rather than raise from `join`.
        raw = "|".join(str(part) for part in (task, provider_name, model_name, prompt))
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{KEY_PREFIX}{digest}"


# ---------------------------------------------------------------------------
# In-memory implementation (fallback)
# ---------------------------------------------------------------------------


class InMemoryCache(Cache):
    """A process-local cache guarded by a lock.

    Entries are ``(value, expires_at)`` tuples where ``expires_at`` is ``None``
    for entries without a TTL.  A lock is used because the FastAPI app serves
    synchronous endpoints from a thread pool, so several requests can touch the
    dict concurrently.
    """

    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float | None]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            value, expires = entry
            if expires is not None and expires < time.time():
                del self._store[key]
                return None
            return value

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        expires = None if ttl is None else time.time() + ttl
        with self._lock:
            self._store[key] = (value, expires)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_cache() -> Cache:
    """Return the best available :class:`Cache` implementation.

    Redis is used only when a connection can genuinely be established.  The
    ``redis`` client connects lazily, so merely constructing ``StrictRedis``
    never fails — :class:`RedisCache` therefore issues a ``PING`` in its
    constructor.  Without that check an unreachable Redis would be selected
    happily and then raise ``ConnectionError`` on the first real request.
    """
    # Re-read the environment rather than using the import-time snapshot, so
    # that calling this after a configuration change actually reconsiders the
    # backend (this is what `reset_cache` is for).
    from app.config import load_settings

    settings = load_settings()

    if not settings.CACHE_ENABLED:
        logger.info("Caching disabled via CACHE_ENABLED; using in-memory cache.")
        return InMemoryCache()

    try:
        from .redis_cache import RedisCache

        cache_impl = RedisCache()
    except Exception as exc:  # ImportError, ConnectionError, auth failure, ...
        logger.info("Redis unavailable (%s); falling back to in-memory cache.", exc)
        return InMemoryCache()

    logger.info("Using Redis cache at %s:%s.", settings.REDIS_HOST, settings.REDIS_PORT)
    return cache_impl


#: Module-level instance for convenient import.
cache: Cache = get_cache()


def reset_cache() -> Cache:
    """Re-run backend selection and rebind the module-level :data:`cache`.

    Useful after configuration changes (and in tests) since the singleton is
    otherwise created once at import time.
    """
    global cache
    cache = get_cache()
    return cache

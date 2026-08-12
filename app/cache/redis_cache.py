"""Redis-backed cache implementation.

Values are stored as plain strings under a namespaced key with an optional TTL
taken from ``CACHE_TTL`` (default: no expiry).
"""

from __future__ import annotations

import logging

import redis

from app.config import load_settings

from .cache import KEY_PREFIX, Cache

logger = logging.getLogger(__name__)


def _no_retry() -> object | None:
    """Return a zero-retry policy, or ``None`` if this redis-py lacks one.

    redis-py retries connection failures with backoff by default.  During the
    startup probe that turns a two-second timeout against a dead server into
    tens of seconds of blocking before the in-memory fallback kicks in.
    """
    try:
        from redis.backoff import NoBackoff
        from redis.retry import Retry

        return Retry(NoBackoff(), 0)
    except Exception:  # pragma: no cover - older/newer redis-py layouts
        return None


class RedisCache(Cache):
    """Cache backed by a Redis server.

    Connection parameters come from ``REDIS_HOST``, ``REDIS_PORT``,
    ``REDIS_DB``, ``REDIS_PASSWORD`` and ``CACHE_TTL``.

    Raises:
        redis.exceptions.RedisError: If the server cannot be reached during
            construction.  ``get_cache`` relies on this to fall back to the
            in-memory cache instead of failing on the first request.
    """

    #: Seconds to wait when establishing the initial connection.
    CONNECT_TIMEOUT = 2

    def __init__(self) -> None:
        settings = load_settings()
        kwargs: dict[str, object] = {
            "host": settings.REDIS_HOST,
            "port": settings.REDIS_PORT,
            "db": settings.REDIS_DB,
            "password": settings.REDIS_PASSWORD,
            "decode_responses": True,
            "socket_connect_timeout": self.CONNECT_TIMEOUT,
            "socket_timeout": self.CONNECT_TIMEOUT,
        }
        retry = _no_retry()
        if retry is not None:
            kwargs["retry"] = retry

        self._client = redis.StrictRedis(**kwargs)
        # The client connects lazily, so probe it now: a dead server must be
        # discovered here, not halfway through serving a request.
        self._client.ping()
        self._ttl: int | None = settings.CACHE_TTL

    def get(self, key: str) -> str | None:
        try:
            return self._client.get(key)
        except redis.RedisError as exc:
            # A cache outage must never fail the request it is meant to speed
            # up; report a miss and let the caller regenerate.
            logger.warning("Redis GET failed (%s); treating as a cache miss.", exc)
            return None

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        effective_ttl = ttl if ttl is not None else self._ttl
        try:
            if effective_ttl is None:
                self._client.set(key, value)
            else:
                self._client.setex(key, effective_ttl, value)
        except redis.RedisError as exc:
            logger.warning("Redis SET failed (%s); response not cached.", exc)

    def clear(self) -> None:
        """Delete every key written by this application.

        Only namespaced keys are removed, so a shared Redis database is left
        otherwise intact.  ``scan_iter`` is used rather than ``KEYS`` to avoid
        blocking the server on large keyspaces.
        """
        try:
            for key in self._client.scan_iter(match=f"{KEY_PREFIX}*", count=500):
                self._client.delete(key)
        except redis.RedisError as exc:
            logger.warning("Redis CLEAR failed: %s", exc)

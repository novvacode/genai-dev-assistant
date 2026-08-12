"""Caching layer: a small abstraction over Redis with an in-memory fallback.

Note that the cache *instance* is deliberately not re-exported here.  Binding
the name ``cache`` in this package would shadow the ``app.cache.cache``
submodule, so ``import app.cache.cache as m`` would hand back the instance
instead of the module.  Import the instance explicitly:

    from app.cache.cache import cache
"""

from app.cache.cache import Cache, InMemoryCache, get_cache, reset_cache

__all__ = ["Cache", "InMemoryCache", "get_cache", "reset_cache"]

"""Central configuration module.

All runtime configuration is read from environment variables (with a ``.env``
file loaded first, if present) into a frozen :class:`Settings` dataclass.  The
rest of the codebase imports :data:`settings` instead of scattering
``os.getenv`` calls.

The values are resolved inside :func:`load_settings` rather than as dataclass
field defaults.  Field defaults are evaluated once, at class-definition time,
which meant configuration was frozen at *import* time and could not be
reloaded — that made the module untestable and caused ``.env`` values to be
missed whenever ``load_dotenv`` ran after the first import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

# Load ``.env`` from the project root before any value is read.  ``override``
# is False so real environment variables always win over the file.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back on bad input."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the application configuration."""

    # ---- LLM provider credentials -------------------------------------
    GROQ_API_KEY: str = ""
    OPENAI_API_KEY: str = ""

    # ---- Provider selection and models --------------------------------
    LLM_PROVIDER: str = "groq"
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    OPENAI_MODEL: str = "gpt-4o-mini"
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # Seconds to wait on an LLM HTTP call before giving up.
    LLM_TIMEOUT: int = 120

    # ---- Redis / caching ----------------------------------------------
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str | None = None
    # Cache TTL in seconds. ``0`` means "never expire".
    CACHE_TTL: int | None = None
    # Set to "0"/"false" to skip Redis entirely and use the in-memory cache.
    CACHE_ENABLED: bool = True

    # ---- Retrieval / indexing ------------------------------------------
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    # Directory (relative to an indexed repository) holding the built index.
    INDEX_DIRNAME: str = ".genai_index"
    RETRIEVAL_TOP_K: int = 5
    # Chunks longer than this are truncated before embedding, so a single huge
    # function cannot blow the model's input window or the prompt budget.
    MAX_CHUNK_CHARS: int = 8000

    # ---- API safety -----------------------------------------------------
    # The API only reads files located under this directory.
    ALLOWED_ROOT: str = str(Path.cwd())

    # ---- Observability ---------------------------------------------------
    LOG_LEVEL: str = "INFO"

    def with_overrides(self, **kwargs: object) -> Settings:
        """Return a copy of these settings with *kwargs* replaced (test helper)."""
        return replace(self, **kwargs)  # type: ignore[arg-type]


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable using the usual truthy spellings."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    """Build a :class:`Settings` instance from the current environment.

    Call this again after mutating ``os.environ`` to pick up new values; the
    module-level :data:`settings` singleton is a snapshot taken at import time.
    """
    ttl = _env_int("CACHE_TTL", 0)
    return Settings(
        GROQ_API_KEY=os.getenv("GROQ_API_KEY", ""),
        OPENAI_API_KEY=os.getenv("OPENAI_API_KEY", ""),
        LLM_PROVIDER=os.getenv("LLM_PROVIDER", "groq"),
        GROQ_MODEL=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        OPENAI_MODEL=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        OLLAMA_HOST=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        OLLAMA_MODEL=os.getenv("OLLAMA_MODEL", "llama3"),
        LLM_TIMEOUT=_env_int("LLM_TIMEOUT", 120),
        REDIS_HOST=os.getenv("REDIS_HOST", "localhost"),
        REDIS_PORT=_env_int("REDIS_PORT", 6379),
        REDIS_DB=_env_int("REDIS_DB", 0),
        REDIS_PASSWORD=os.getenv("REDIS_PASSWORD") or None,
        CACHE_TTL=ttl or None,
        CACHE_ENABLED=_env_bool("CACHE_ENABLED", True),
        EMBEDDING_MODEL=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        INDEX_DIRNAME=os.getenv("INDEX_DIRNAME", ".genai_index"),
        RETRIEVAL_TOP_K=_env_int("RETRIEVAL_TOP_K", 5),
        MAX_CHUNK_CHARS=_env_int("MAX_CHUNK_CHARS", 8000),
        ALLOWED_ROOT=os.getenv("ALLOWED_ROOT", str(Path.cwd())),
        LOG_LEVEL=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


# Singleton imported throughout the project.
settings = load_settings()

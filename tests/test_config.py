"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings, load_settings


def test_values_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GROQ_API_KEY", "abc123")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "9")
    settings = load_settings()
    assert settings.LLM_PROVIDER == "ollama"
    assert settings.GROQ_API_KEY == "abc123"
    assert settings.RETRIEVAL_TOP_K == 9


def test_settings_are_reloadable(monkeypatch):
    """Configuration must not be frozen at import time.

    Reading env vars as dataclass *field defaults* evaluates them once, when
    the class is defined, so a later `.env` load or environment change could
    never be picked up.
    """
    monkeypatch.setenv("EMBEDDING_MODEL", "model-one")
    assert load_settings().EMBEDDING_MODEL == "model-one"
    monkeypatch.setenv("EMBEDDING_MODEL", "model-two")
    assert load_settings().EMBEDDING_MODEL == "model-two"


def test_defaults_apply_when_unset(monkeypatch):
    for name in ("LLM_PROVIDER", "EMBEDDING_MODEL", "RETRIEVAL_TOP_K", "CACHE_TTL"):
        monkeypatch.delenv(name, raising=False)
    settings = load_settings()
    assert settings.LLM_PROVIDER == "groq"
    assert settings.EMBEDDING_MODEL == "all-MiniLM-L6-v2"
    assert settings.RETRIEVAL_TOP_K == 5
    assert settings.CACHE_TTL is None


def test_malformed_integer_falls_back_to_the_default(monkeypatch):
    """A typo in a numeric variable must not crash the whole application."""
    monkeypatch.setenv("REDIS_PORT", "not-a-number")
    assert load_settings().REDIS_PORT == 6379


def test_cache_ttl_zero_means_no_expiry(monkeypatch):
    monkeypatch.setenv("CACHE_TTL", "0")
    assert load_settings().CACHE_TTL is None
    monkeypatch.setenv("CACHE_TTL", "120")
    assert load_settings().CACHE_TTL == 120


def test_cache_enabled_accepts_common_spellings(monkeypatch):
    for value in ("0", "false", "no", "off"):
        monkeypatch.setenv("CACHE_ENABLED", value)
        assert load_settings().CACHE_ENABLED is False
    for value in ("1", "true", "YES", "on"):
        monkeypatch.setenv("CACHE_ENABLED", value)
        assert load_settings().CACHE_ENABLED is True


def test_ollama_host_trailing_slash_is_stripped(monkeypatch):
    """Otherwise request URLs end up with a doubled slash."""
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434/")
    assert load_settings().OLLAMA_HOST == "http://localhost:11434"


def test_settings_are_immutable():
    settings = load_settings()
    try:
        settings.LLM_PROVIDER = "openai"
    except Exception as exc:
        assert "frozen" in str(exc).lower() or isinstance(exc, AttributeError)
    else:
        raise AssertionError("Settings should be frozen.")


def test_with_overrides_returns_a_copy():
    original = Settings()
    modified = original.with_overrides(ALLOWED_ROOT=str(Path.cwd() / "sub"))
    assert modified.ALLOWED_ROOT != original.ALLOWED_ROOT
    assert modified.LLM_PROVIDER == original.LLM_PROVIDER

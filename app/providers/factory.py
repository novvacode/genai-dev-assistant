"""Factory for selecting an :class:`~app.providers.provider.LLMProvider`.

Selection is driven by the ``LLM_PROVIDER`` environment variable; valid values
are ``groq``, ``openai`` and ``ollama`` (case-insensitive).
"""

from __future__ import annotations

import os
from typing import Final

from app.config import settings

from .groq_provider import GroqProvider
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider
from .provider import LLMError, LLMProvider

_PROVIDERS: Final[dict[str, type[LLMProvider]]] = {
    "groq": GroqProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}

#: Provider used when nothing is configured.
DEFAULT_PROVIDER: Final[str] = "groq"


def available_providers() -> list[str]:
    """Return the sorted names of every registered provider."""
    return sorted(_PROVIDERS)


def get_provider(name: str | None = None) -> LLMProvider:
    """Return an instantiated provider.

    Args:
        name: Explicit provider name.  When omitted, ``LLM_PROVIDER`` is read
            from the environment at call time so tests and runtime overrides
            both take effect.

    Returns:
        An instance of a concrete :class:`LLMProvider`.

    Raises:
        LLMError: If *name* does not match a registered provider.  An unknown
            name is a configuration mistake and is reported as one — quietly
            defaulting to Groq would turn a typo such as ``opneai`` into
            silently billing the wrong vendor.
    """
    chosen = name or os.getenv("LLM_PROVIDER") or settings.LLM_PROVIDER or DEFAULT_PROVIDER
    chosen = chosen.strip().lower()

    provider_cls = _PROVIDERS.get(chosen)
    if provider_cls is None:
        raise LLMError(
            f"Unknown LLM provider {chosen!r}. "
            f"Valid options are: {', '.join(available_providers())}."
        )

    try:
        return provider_cls()
    except ImportError as exc:
        raise LLMError(f"The SDK for provider {chosen!r} is not installed: {exc}") from exc

"""Groq LLM provider implementation."""

from __future__ import annotations

from typing import Any

from .provider import LLMError, LLMProvider


class GroqProvider(LLMProvider):
    """Provider backed by the ``groq`` SDK.

    The client is constructed eagerly but the API key is only *validated* in
    :meth:`generate`.  Constructing a provider is a cheap, side-effect-free
    operation that the factory performs during startup and in tests; failing
    there would turn a missing key into an import-time crash rather than a
    clear error on the call that actually needs it.
    """

    def __init__(self) -> None:
        # Imported inside the constructor so the module stays importable when
        # the optional dependency is absent (tests substitute a stub).
        from groq import Groq

        from app.config import load_settings

        settings = load_settings()

        self._api_key = settings.GROQ_API_KEY
        self._model_name = settings.GROQ_MODEL
        self._timeout = settings.LLM_TIMEOUT
        self._client: Any = Groq(api_key=self._api_key or "missing")

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, prompt: str) -> str:
        if not self._api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Add it to your .env file or export it "
                "in the environment before using the Groq provider."
            )
        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                timeout=self._timeout,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise LLMError(f"Groq provider failed: {exc}") from exc

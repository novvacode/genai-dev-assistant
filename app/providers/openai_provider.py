"""OpenAI LLM provider implementation.

Targets the OpenAI Python SDK v1+ client interface
(``OpenAI().chat.completions.create``).  The pre-1.0 module-level
``openai.ChatCompletion.create`` helper this module previously used was
removed in the 1.0 release and raises ``APIRemovedInV1`` on any modern
install.
"""

from __future__ import annotations

from typing import Any

from .provider import LLMError, LLMProvider


class OpenAIProvider(LLMProvider):
    """Provider backed by the official ``openai`` SDK (v1+)."""

    def __init__(self) -> None:
        from openai import OpenAI

        from app.config import load_settings

        settings = load_settings()

        self._api_key = settings.OPENAI_API_KEY
        self._model_name = settings.OPENAI_MODEL
        # The SDK raises when api_key is empty, so pass a placeholder and let
        # `generate` report the missing credential with an actionable message.
        self._client: Any = OpenAI(
            api_key=self._api_key or "missing",
            timeout=settings.LLM_TIMEOUT,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, prompt: str) -> str:
        if not self._api_key:
            raise LLMError(
                "OPENAI_API_KEY is not set. Add it to your .env file or export "
                "it in the environment before using the OpenAI provider."
            )
        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise LLMError(f"OpenAI provider failed: {exc}") from exc

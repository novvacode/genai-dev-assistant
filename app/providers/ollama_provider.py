"""Ollama LLM provider implementation.

Talks to a local Ollama server over HTTP (default ``http://localhost:11434``).
"""

from __future__ import annotations

from .provider import LLMError, LLMProvider


class OllamaProvider(LLMProvider):
    """Provider that calls an Ollama server's ``/api/generate`` endpoint."""

    def __init__(self) -> None:
        from app.config import load_settings

        settings = load_settings()

        self._base_url = settings.OLLAMA_HOST.rstrip("/")
        self._model_name = settings.OLLAMA_MODEL
        self._timeout = settings.LLM_TIMEOUT

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, prompt: str) -> str:
        # Imported lazily so tests can substitute the module via sys.modules.
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is a hard dep
            raise LLMError(
                "The 'requests' package is required by the Ollama provider. "
                "Install it with: pip install requests"
            ) from exc

        payload = {
            "model": self._model_name,
            "prompt": prompt,
            # Ollama streams newline-delimited JSON by default, which would
            # make the single json() call below fail on everything after the
            # first line. Ask for one complete response instead.
            "stream": False,
            "options": {"temperature": 0.2},
        }

        try:
            resp = requests.post(
                f"{self._base_url}/api/generate",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise LLMError(f"Ollama provider failed: {exc}") from exc

        if not isinstance(data, dict) or "response" not in data:
            raise LLMError(f"Unexpected response from Ollama: {data!r}")
        return data["response"]

"""Tests for the LLM provider factory and concrete providers.

The real external libraries are mocked in ``conftest.py`` (groq) and will be
mocked here for OpenAI and Ollama to keep the test environment lightweight.
"""

from unittest.mock import MagicMock, patch

from app.providers.factory import get_provider


def test_default_provider_is_groq(monkeypatch):
    # Ensure no env var overrides
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    provider = get_provider()
    # The GroqProvider class lives in the module; we check the class name.
    assert provider.__class__.__name__ == "GroqProvider"


def test_openai_provider_selection(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # The provider targets the v1+ client surface,
    # `OpenAI().chat.completions.create`; the pre-1.0 module-level
    # `openai.ChatCompletion.create` was removed in the 1.0 release.
    mock_openai = MagicMock()
    mock_client = MagicMock()
    mock_choice = MagicMock(message=MagicMock(content="openai response"))
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    mock_openai.OpenAI.return_value = mock_client

    with patch.dict("sys.modules", {"openai": mock_openai}):
        provider = get_provider()
        assert provider.__class__.__name__ == "OpenAIProvider"
        assert provider.generate("test prompt") == "openai response"


def test_ollama_provider_selection(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    mock_requests = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ollama output"}
    mock_resp.raise_for_status.return_value = None
    mock_requests.post.return_value = mock_resp
    with patch.dict("sys.modules", {"requests": mock_requests}):
        provider = get_provider()
        assert provider.__class__.__name__ == "OllamaProvider"
        out = provider.generate("prompt")
        assert out == "ollama output"

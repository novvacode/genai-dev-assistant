"""Tests for the FastAPI layer.

The generator is stubbed out: these tests are about HTTP contract and input
validation, not model output.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import api as api_module
from app.api import app
from app.providers.provider import LLMError
from app.services.generator import GenerationError, GenerationResult


def _make_result(text: str, context_chunks: int = 0) -> GenerationResult:
    return GenerationResult(
        text=text,
        context_chunks=context_chunks,
        cached=False,
        provider="StubProvider",
        model="stub-model",
    )


def _result(text: str, context_chunks: int = 0):
    """Return a stub `generate_detailed` that ignores its arguments."""
    return lambda **kwargs: _make_result(text, context_chunks)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point ALLOWED_ROOT at a temp directory containing one Python file."""
    target = tmp_path / "calculator.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    monkeypatch.setattr(
        api_module,
        "settings",
        api_module.settings.with_overrides(ALLOWED_ROOT=str(tmp_path)),
    )
    return tmp_path


@pytest.fixture
def client(workspace):
    return TestClient(app)


# ---------------------------------------------------------------------------
# System endpoints
# ---------------------------------------------------------------------------


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_reports_backends(client):
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["provider"] == "GroqProvider"
    assert body["cache_backend"] == "InMemoryCache"


def test_ready_returns_503_when_provider_unresolvable(client, monkeypatch):
    monkeypatch.setattr(
        api_module,
        "get_provider",
        lambda: (_ for _ in ()).throw(LLMError("no provider")),
    )
    assert client.get("/ready").status_code == 503


def test_providers_lists_registered_backends(client):
    body = client.get("/providers").json()
    assert set(body["providers"]) == {"groq", "openai", "ollama"}


# ---------------------------------------------------------------------------
# /generate contract
# ---------------------------------------------------------------------------


def test_generate_accepts_a_json_body(client, workspace, monkeypatch):
    """The documented interface is a JSON body, not query parameters."""
    monkeypatch.setattr(api_module, "generate_detailed", _result("REVIEW OUTPUT"))
    response = client.post(
        "/generate",
        json={"file_path": str(workspace / "calculator.py"), "task": "review"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["result"] == "REVIEW OUTPUT"
    assert body["task"] == "review"
    assert body["used_context"] is False


def test_generate_defaults_to_review(client, workspace, monkeypatch):
    seen = {}

    def fake_generate(**kwargs):
        seen.update(kwargs)
        return _make_result("out")

    monkeypatch.setattr(api_module, "generate_detailed", fake_generate)
    client.post("/generate", json={"file_path": str(workspace / "calculator.py")})
    assert seen["task"] == "review"


def test_generate_rejects_unknown_task_with_422(client, workspace):
    """An unsupported task is a client error, never a 500."""
    response = client.post(
        "/generate",
        json={"file_path": str(workspace / "calculator.py"), "task": "translate"},
    )
    assert response.status_code == 422


def test_generate_rejects_path_outside_allowed_root(client):
    response = client.post("/generate", json={"file_path": "../../etc/passwd", "task": "review"})
    assert response.status_code == 400
    assert "ALLOWED_ROOT" in response.json()["detail"]


def test_generate_rejects_repo_path_outside_allowed_root(client, workspace):
    """repo_path is validated too, not only file_path."""
    response = client.post(
        "/generate",
        json={
            "file_path": str(workspace / "calculator.py"),
            "repo_path": "../../..",
        },
    )
    assert response.status_code == 400


def test_generate_returns_404_for_missing_file(client, workspace, monkeypatch):
    def boom(**kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(api_module, "generate_detailed", boom)
    response = client.post("/generate", json={"file_path": str(workspace / "nope.py")})
    assert response.status_code == 404


def test_generate_maps_provider_failure_to_502(client, workspace, monkeypatch):
    def boom(**kwargs):
        raise LLMError("upstream exploded")

    monkeypatch.setattr(api_module, "generate_detailed", boom)
    response = client.post("/generate", json={"file_path": str(workspace / "calculator.py")})
    assert response.status_code == 502
    assert "upstream exploded" in response.json()["detail"]


def test_generate_maps_missing_index_to_400(client, workspace, monkeypatch):
    def boom(**kwargs):
        raise GenerationError("No search index found")

    monkeypatch.setattr(api_module, "generate_detailed", boom)
    response = client.post(
        "/generate",
        json={
            "file_path": str(workspace / "calculator.py"),
            "repo_path": str(workspace),
        },
    )
    assert response.status_code == 400
    assert "No search index found" in response.json()["detail"]


def test_generate_reports_context_usage(client, workspace, monkeypatch):
    monkeypatch.setattr(api_module, "generate_detailed", _result("out", context_chunks=4))
    response = client.post(
        "/generate",
        json={
            "file_path": str(workspace / "calculator.py"),
            "repo_path": str(workspace),
        },
    )
    body = response.json()
    assert body["used_context"] is True
    assert body["context_chunks"] == 4


def test_used_context_is_false_when_retrieval_matched_nothing(client, workspace, monkeypatch):
    """Asking for context and receiving none is not the same as using it.

    Reporting `repo_path is not None` claimed context was used even when
    retrieval returned zero chunks.
    """
    monkeypatch.setattr(api_module, "generate_detailed", _result("out", context_chunks=0))
    response = client.post(
        "/generate",
        json={
            "file_path": str(workspace / "calculator.py"),
            "repo_path": str(workspace),
        },
    )
    body = response.json()
    assert body["used_context"] is False
    assert body["context_chunks"] == 0


# ---------------------------------------------------------------------------
# /index contract
# ---------------------------------------------------------------------------


def test_index_rejects_path_outside_allowed_root(client):
    response = client.post("/index", json={"repo_path": "/etc"})
    assert response.status_code == 400


def test_index_rejects_a_file_path(client, workspace):
    response = client.post("/index", json={"repo_path": str(workspace / "calculator.py")})
    assert response.status_code == 400
    assert "not a directory" in response.json()["detail"]


def test_index_metadata_only_run(client, workspace):
    """build_vectors=False skips embedding, so no model is needed."""
    response = client.post("/index", json={"repo_path": str(workspace), "build_vectors": False})
    assert response.status_code == 200
    body = response.json()
    assert body["total_chunks"] >= 1
    assert body["vector_index"]["built"] is False

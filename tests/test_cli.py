"""Tests for the Typer command line interface."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import main as cli_module
from main import cli

runner = CliRunner()


@pytest.fixture
def py_file(tmp_path):
    path = tmp_path / "calculator.py"
    path.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    return path


def test_help_lists_the_commands():
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("index", "run", "info"):
        assert command in result.stdout


def test_invalid_task_exits_non_zero(py_file):
    """A bare `typer.Exit()` reports success, hiding the failure from CI."""
    result = runner.invoke(cli, ["run", str(py_file), "--task", "translate"])
    assert result.exit_code != 0
    assert "Invalid task" in result.stdout


def test_missing_file_exits_non_zero(tmp_path):
    result = runner.invoke(cli, ["run", str(tmp_path / "nope.py")])
    assert result.exit_code != 0


def test_run_prints_the_result(py_file, monkeypatch):
    monkeypatch.setattr(cli_module, "generate", lambda *a, **k: "LGTM")
    result = runner.invoke(cli, ["run", str(py_file), "--task", "review"])
    assert result.exit_code == 0
    assert "LGTM" in result.stdout


def test_run_can_write_to_a_file(py_file, tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "generate", lambda *a, **k: "GENERATED")
    destination = tmp_path / "out.py"
    result = runner.invoke(cli, ["run", str(py_file), "--task", "tests", "-o", str(destination)])
    assert result.exit_code == 0
    assert destination.read_text(encoding="utf-8") == "GENERATED"


def test_run_forwards_the_no_cache_flag(py_file, monkeypatch):
    seen = {}

    def fake_generate(task, file_path, repo_path=None, use_cache=True):
        seen["use_cache"] = use_cache
        return "out"

    monkeypatch.setattr(cli_module, "generate", fake_generate)
    runner.invoke(cli, ["run", str(py_file), "--no-cache"])
    assert seen["use_cache"] is False


def test_index_rejects_a_non_directory(py_file):
    result = runner.invoke(cli, ["index", str(py_file)])
    assert result.exit_code != 0
    assert "Not a directory" in result.stdout


def test_index_metadata_only(sample_repo):
    """`index --no-vectors` must work without loading an embedding model."""
    result = runner.invoke(cli, ["index", str(sample_repo), "--no-vectors"])
    assert result.exit_code == 0
    assert "Index summary" in result.stdout
    assert (sample_repo / ".genai_index" / "index.json").exists()


def test_info_reports_the_configuration():
    result = runner.invoke(cli, ["info"])
    assert result.exit_code == 0
    assert "Cache backend" in result.stdout

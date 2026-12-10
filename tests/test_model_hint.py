"""G15 (D23 amended 12-01) — a fresh or Docker install can get the 16k analyser model.

The repo ships ``docker/ollama/qwen3-16k.Modelfile``; README + ``compose.yaml`` show how to build
it (plain ``ollama create`` and the ``docker compose exec`` form); ``info`` / ``analyse`` print one
line on how to build it when Ollama does not have it, and a prep run that fails on a missing model
says the same on the job page (EN + PL). No Ollama, no network: ``/api/tags`` is stubbed.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_compose import PROJECT, _load

from recruiter_copilot import cli, llm, ui_i18n
from recruiter_copilot.cli import main
from recruiter_copilot.config import (
    BUILT_MODELS,
    DEFAULT_ANALYSER_CONTEXT_TOKENS,
    DEFAULT_ANALYSER_MODEL,
    Settings,
    model_missing_hint,
)
from recruiter_copilot.workspace_app import with_model_hint

MODELFILE = PROJECT / "docker" / "ollama" / "qwen3-16k.Modelfile"
# taken at import, before conftest's autouse stub replaces cli.installed_models for each test
REAL_INSTALLED_MODELS = cli.installed_models


def test_the_modelfile_ships_and_bakes_the_default_window() -> None:
    text = MODELFILE.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    assert lines == ["FROM qwen3:14b", f"PARAMETER num_ctx {DEFAULT_ANALYSER_CONTEXT_TOKENS}"]
    base, in_repo, in_container = BUILT_MODELS[DEFAULT_ANALYSER_MODEL]
    assert (PROJECT / in_repo) == MODELFILE and in_container == "/modelfiles/qwen3-16k.Modelfile"
    assert base == "qwen3:14b"


def test_the_hint_is_one_line_with_both_forms() -> None:
    hint = model_missing_hint(DEFAULT_ANALYSER_MODEL)
    assert "\n" not in hint
    assert "ollama create qwen3-16k:14b -f docker/ollama/qwen3-16k.Modelfile" in hint
    assert (
        "docker compose exec ollama ollama create qwen3-16k:14b -f /modelfiles/qwen3-16k.Modelfile"
        in hint
    )
    assert "ollama pull qwen3:14b" in hint
    assert model_missing_hint("llama3.1:8b") == (
        "the model llama3.1:8b is not installed — pull it: ollama pull llama3.1:8b"
    )


def test_compose_and_readme_build_the_model() -> None:
    compose = _load("compose.yaml")
    env = compose["services"]["app"]["environment"]
    assert env["OLLAMA_MODEL"] == "${OLLAMA_MODEL:-qwen3-16k:14b}"
    mounts = [v for v in compose["services"]["ollama"]["volumes"] if isinstance(v, dict)]
    assert {
        "type": "bind",
        "source": "./docker/ollama",
        "target": "/modelfiles",
        "read_only": True,
    } in mounts
    header = (PROJECT / "compose.yaml").read_text(encoding="utf-8")
    cmd = (
        "docker compose exec ollama ollama create qwen3-16k:14b -f /modelfiles/qwen3-16k.Modelfile"
    )
    assert cmd in header
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    assert cmd in readme
    assert "ollama create qwen3-16k:14b -f docker/ollama/qwen3-16k.Modelfile" in readme
    assert not re.search(r"default `qwen3:14b`", readme)


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_docker_compose_config_parses() -> None:
    r = subprocess.run(
        ["docker", "compose", "config", "-q"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if r.returncode != 0 and "is not a docker command" in (r.stderr or ""):
        pytest.skip("docker has no compose plugin")
    assert r.returncode == 0, r.stderr


def _info(monkeypatch, tmp_path: Path, have: set[str] | None) -> str:
    monkeypatch.setattr(cli, "installed_models", lambda settings, timeout=1.5: have)
    out = io.StringIO()
    assert main(["info", "--env-file", str(tmp_path / "none")], out=out) == 0
    return out.getvalue()


def test_info_says_how_to_build_a_missing_model(monkeypatch, tmp_path: Path) -> None:
    text = _info(monkeypatch, tmp_path, {"qwen3:14b", "llama3.1:8b"})
    lines = [ln for ln in text.splitlines() if "is not installed" in ln]
    assert len(lines) == 1 and lines[0] == "!! " + model_missing_hint(DEFAULT_ANALYSER_MODEL)
    assert "is not installed" not in _info(monkeypatch, tmp_path, {"qwen3-16k:14b"})
    assert "is not installed" not in _info(monkeypatch, tmp_path, None)  # Ollama silent: no claim


def test_installed_models_reads_the_tags(monkeypatch) -> None:
    calls: list[str] = []

    def fake(url: str, body=None, timeout: float = 10.0) -> dict:
        calls.append(url)
        return {"models": [{"name": "qwen3-16k:14b", "model": "qwen3-16k:14b"}, {"name": "foo"}]}

    monkeypatch.setattr(llm, "_ollama_json", fake)
    settings = Settings(ollama_base_url="http://127.0.0.1:11434/v1")
    assert REAL_INSTALLED_MODELS(settings) == {"qwen3-16k:14b", "foo:latest"}
    assert calls == ["http://127.0.0.1:11434/api/tags"]

    def down(url: str, body=None, timeout: float = 10.0) -> dict:
        raise OSError("connection refused")

    monkeypatch.setattr(llm, "_ollama_json", down)
    assert REAL_INSTALLED_MODELS(settings) is None


OLLAMA_404 = (
    "ollama:qwen3-16k:14b unreachable: Error code: 404 - {'error': {'message': "
    "'model \"qwen3-16k:14b\" not found, try pulling it first', 'type': 'api_error'}}"
)


def test_a_prep_run_on_a_missing_model_says_how_to_build_it_in_both_languages() -> None:
    msg = with_model_hint(OLLAMA_404)
    assert msg.endswith(model_missing_hint("qwen3-16k:14b")) and msg.startswith(OLLAMA_404)
    assert with_model_hint(msg) == msg  # never twice
    assert with_model_hint("ollama:x unreachable: timed out") == "ollama:x unreachable: timed out"
    pl = ui_i18n.localize(msg, "pl")
    assert "model qwen3-16k:14b nie jest zainstalowany — zbuduj go raz: ollama pull" in pl
    assert "/modelfiles/qwen3-16k.Modelfile" in pl and "{" not in pl.split("Error code")[0]
    pulled = with_model_hint("x unreachable: model 'llama3.1:8b' not found")
    assert "pobierz go: ollama pull llama3.1:8b" in ui_i18n.localize(pulled, "pl")

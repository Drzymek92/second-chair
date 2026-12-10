"""The console entry point works without a GPU, a key, or a network."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from recruiter_copilot import config
from recruiter_copilot.cli import build_parser, main, settings_from_args
from recruiter_copilot.config import SettingsError


def test_info_on_sample_session(sample_session_dir: Path, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "cuda_device_count", lambda: 0)
    out = io.StringIO()
    rc = main(["info", str(sample_session_dir), "--env-file", str(tmp_path / "none")], out=out)
    text = out.getvalue()
    assert rc == 0
    assert "profile: local" in text and "faster-whisper[cpu]" in text
    assert "INCOMPLETE" in text and "cv=yes" in text


def test_info_json_is_machine_readable_and_redacted(sample_session_dir: Path, monkeypatch) -> None:
    monkeypatch.setenv("PROFILE", "api")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live")
    out = io.StringIO()
    rc = main(["info", str(sample_session_dir), "--json"], out=out)
    assert rc == 0
    payload = json.loads(out.getvalue())
    assert payload["effective"]["data_leaves_machine"] is True
    assert payload["settings"]["openai_api_key"] == "set"
    assert "sk-live" not in out.getvalue()
    assert payload["session"]["questions"]["pending"] == 6


def test_cli_flag_beats_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STT_DEVICE", "cuda")
    out = io.StringIO()
    main(["info", "--json", "--stt-device", "cpu", "--env-file", str(tmp_path / "none")], out=out)
    assert json.loads(out.getvalue())["settings"]["stt_device"] == "cpu"


def test_new_list_purge_flow(tmp_path: Path) -> None:
    out = io.StringIO()
    assert (
        main(
            ["new", "c1", "--job", "J", "--candidate", "C", "--sessions-dir", str(tmp_path)],
            out=out,
        )
        == 0
    )
    assert main(["list", "--sessions-dir", str(tmp_path)], out=out) == 0
    assert "c1" in out.getvalue()
    assert main(["purge", "c1", "--yes", "--sessions-dir", str(tmp_path)], out=out) == 0
    assert "purged c1" in out.getvalue()
    assert not (tmp_path / "c1").exists()


class _StubChat:
    """A ChatProvider stub for the CLI wiring test — no network, no Ollama, no key."""

    name = model_name = "stub"

    def complete(self, prompt, system=None, max_tokens=None):  # noqa: ARG002
        class _R:
            text = "{}"
            truncated = False

        return _R()


def _stub_posthoc(monkeypatch, tmp_path: Path):
    """Replace the heavy transcription path with a canned two-line transcript."""
    from recruiter_copilot import llm, pipeline
    from recruiter_copilot.models import Speaker, TranscriptLine
    from recruiter_copilot.pipeline import PipelineResult, PipelineStats

    lines = [
        TranscriptLine(0.0, 5.0, "Opowiedz o projekcie.", Speaker.INTERVIEWER, "pl"),
        TranscriptLine(6.0, 12.0, "Zbudowałem system wyszukiwania.", Speaker.CANDIDATE, "pl"),
    ]
    stats = PipelineStats(audio_seconds=12.0, segments=2, lines=2, decode_seconds=0.1)

    def fake_run(session, folder, audio_path, settings, provider=None, chat=None, channel_map=""):
        return PipelineResult(lines=lines, proposals=[], stats=stats)

    monkeypatch.setattr(pipeline, "run_posthoc", fake_run)
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: _StubChat())


def _make_session_dir(tmp_path: Path) -> Path:
    from recruiter_copilot.store import new_session

    _, folder = new_session(tmp_path, "cand1", "Engineer", "Candidate")
    return folder


def test_analyse_writes_a_report_into_the_session_folder_local_profile(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_posthoc(monkeypatch, tmp_path)
    folder = _make_session_dir(tmp_path)
    out = io.StringIO()
    rc = main(
        ["analyse", str(folder), "--audio", "x.wav", "--env-file", str(tmp_path / "none")],
        out=out,
    )
    assert rc == 0
    md = list(folder.glob("report_*.md"))
    html = list(folder.glob("report_*.html"))
    assert len(md) == 1 and len(html) == 1  # both files, in the session folder → purge reaches them
    assert md[0].stem == html[0].stem  # same timestamp for both
    assert "report →" in out.getvalue()
    text = md[0].read_text(encoding="utf-8")
    assert "profile: **local**" in text or "**local**" in text
    # D18 disclosure: local profile → nothing left the machine
    assert "no — all processing stayed on this machine" in text
    html_text = html[0].read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text


def test_analyse_report_discloses_egress_under_api_profile(tmp_path: Path, monkeypatch) -> None:
    _stub_posthoc(monkeypatch, tmp_path)
    monkeypatch.setenv("PROFILE", "api")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    folder = _make_session_dir(tmp_path)
    out = io.StringIO()
    rc = main(["analyse", str(folder), "--audio", "x.wav"], out=out)
    assert rc == 0
    text = list(folder.glob("report_*.md"))[0].read_text(encoding="utf-8")
    assert "**api**" in text
    # W3b: PROFILE=api = cloud mode; without the per-run tick the candidate documents stay here
    assert "analysis → openai-compatible (gpt-4o-mini): the transcript;" in text
    assert (
        "stt_posthoc → openai-compatible-transcription (whisper-1): the recording's audio" in text
    )
    assert "Candidate documents: NOT sent" in text and "Run mode: cloud" in text
    # the cloud lines are also printed to the console (SI1)
    assert "!! analysis runs in the cloud" in out.getvalue()
    assert "the candidate documents stay on this machine" in out.getvalue()
    assert "!! stt_posthoc runs in the cloud" in out.getvalue()
    # the key must never appear in the report
    assert "sk-live" not in text
    # with the per-run tick the documents go, and the report says so
    for old in folder.glob("report_*"):
        old.unlink()
    out = io.StringIO()
    assert main(["analyse", str(folder), "--audio", "x.wav", "--send-candidate-docs"], out=out) == 0
    text = list(folder.glob("report_*.md"))[0].read_text(encoding="utf-8")
    assert "analysis → openai-compatible (gpt-4o-mini): the transcript and the candidate" in text
    assert "Candidate documents: SENT" in text and "sk-live" not in text


def test_analyse_without_audio_uses_the_saved_transcript(tmp_path: Path, monkeypatch) -> None:
    """#988: a live call saved on Stop (or an earlier run) is analysed with no recording."""
    from recruiter_copilot import llm
    from recruiter_copilot.models import Speaker, TranscriptLine
    from recruiter_copilot.pipeline import PipelineStats, save_transcript

    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: _StubChat())
    folder = _make_session_dir(tmp_path)
    lines = [
        TranscriptLine(0.0, 5.0, "Opowiedz o projekcie.", Speaker.INTERVIEWER, "pl"),
        TranscriptLine(6.0, 12.0, "Zbudowałem system wyszukiwania.", Speaker.CANDIDATE, "pl"),
    ]
    save_transcript(folder, lines, PipelineStats(lines=2), [])
    out = io.StringIO()
    rc = main(["analyse", str(folder), "--env-file", str(tmp_path / "none")], out=out)
    assert rc == 0
    assert "saved transcript" in out.getvalue() and "(2 lines)" in out.getvalue()
    assert len(list(folder.glob("report_*.md"))) == 1


class _ResettableStubChat(_StubChat):
    """A local-profile stub that counts prompt-cache resets (#2006)."""

    def __init__(self) -> None:
        self.resets = 0
        self.prompts_at_reset: list[int] = []
        self.prompts = 0

    def reset_prompt_cache(self) -> bool:
        self.resets += 1
        self.prompts_at_reset.append(self.prompts)
        return True

    def complete(self, prompt, system=None, max_tokens=None):
        self.prompts += 1
        return super().complete(prompt, system=system, max_tokens=max_tokens)


def _saved_transcript_session(tmp_path: Path) -> Path:
    from recruiter_copilot.models import Speaker, TranscriptLine
    from recruiter_copilot.pipeline import PipelineStats, save_transcript

    folder = _make_session_dir(tmp_path)
    lines = [
        TranscriptLine(0.0, 5.0, "Opowiedz o projekcie.", Speaker.INTERVIEWER, "pl"),
        TranscriptLine(6.0, 12.0, "Zbudowałem system wyszukiwania.", Speaker.CANDIDATE, "pl"),
    ]
    save_transcript(folder, lines, PipelineStats(lines=2), [])
    return folder


def test_analyse_resets_the_ollama_prompt_cache_once_before_any_model_call(
    tmp_path: Path, monkeypatch
) -> None:
    """#2006: identical runs only match when each starts from the same (empty) prompt cache."""
    from recruiter_copilot import llm

    stub = _ResettableStubChat()
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: stub)
    monkeypatch.delenv("OLLAMA_RESET_BEFORE_ANALYSE", raising=False)
    folder = _saved_transcript_session(tmp_path)
    rc = main(["analyse", str(folder), "--env-file", str(tmp_path / "none")], out=io.StringIO())
    assert rc == 0
    assert stub.resets == 1 and stub.prompts_at_reset == [0]


def test_analyse_cache_reset_can_be_switched_off_by_flag_or_env(
    tmp_path: Path, monkeypatch
) -> None:
    from recruiter_copilot import llm

    folder = _saved_transcript_session(tmp_path)
    env_file = str(tmp_path / "none")
    stub = _ResettableStubChat()
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: stub)
    monkeypatch.delenv("OLLAMA_RESET_BEFORE_ANALYSE", raising=False)
    assert main(["analyse", str(folder), "--no-ollama-reset", "--env-file", env_file]) == 0
    assert stub.resets == 0
    monkeypatch.setenv("OLLAMA_RESET_BEFORE_ANALYSE", "0")
    assert main(["analyse", str(folder), "--env-file", env_file]) == 0
    assert stub.resets == 0
    assert main(["analyse", str(folder), "--ollama-reset", "--env-file", env_file]) == 0
    assert stub.resets == 1  # the CLI flag beats the env


def test_analyse_reasoning_effort_is_opt_in_by_flag_or_env(tmp_path: Path, monkeypatch) -> None:
    """#2012: unset by default; `--reasoning-effort` beats OLLAMA_REASONING_EFFORT."""
    from recruiter_copilot import llm

    folder = _saved_transcript_session(tmp_path)
    env_file = str(tmp_path / "none")
    seen: list[str] = []

    def build(settings):
        seen.append(settings.ollama_reasoning_effort)
        return _ResettableStubChat()

    monkeypatch.setattr(llm, "build_chat_provider", build)
    monkeypatch.delenv("OLLAMA_REASONING_EFFORT", raising=False)
    assert main(["analyse", str(folder), "--env-file", env_file]) == 0
    out = io.StringIO()
    assert (
        main(
            ["analyse", str(folder), "--reasoning-effort", "none", "--env-file", env_file], out=out
        )
        == 0
    )
    assert "reasoning_effort=none" in out.getvalue()
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "high")
    assert main(["analyse", str(folder), "--env-file", env_file]) == 0
    assert main(["analyse", str(folder), "--reasoning-effort", "none", "--env-file", env_file]) == 0
    assert seen == ["", "none", "high", "none"]


def test_analyse_without_audio_or_transcript_is_exit_1(tmp_path: Path, capsys) -> None:
    folder = _make_session_dir(tmp_path)
    assert main(["analyse", str(folder), "--env-file", str(tmp_path / "none")]) == 1
    err = capsys.readouterr().err
    assert "transcript.json" in err and "--audio" in err


def test_errors_are_exit_1(tmp_path: Path, capsys) -> None:
    assert main(["purge", "missing", "--yes", "--sessions-dir", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err
    # serve is built now (M3): a missing session bundle is a clean exit-1 error, not a crash
    assert main(["serve", "no_such_dir", "--env-file", str(tmp_path / "none")]) == 1
    assert "error:" in capsys.readouterr().err


def _serve_settings(tmp_path: Path, *host_argv: str):
    """Resolve the settings a ``serve`` command line would use — no server is launched."""
    args = build_parser().parse_args(
        ["serve", "any_dir", "--env-file", str(tmp_path / "none"), *host_argv]
    )
    return settings_from_args(args)


def test_serve_exposes_host_flag(tmp_path: Path) -> None:
    """#998: ``serve --host`` is a real option carried on the namespace (loopback default)."""
    args = build_parser().parse_args(["serve", "any_dir", "--host", "127.0.0.1"])
    assert args.host == "127.0.0.1"


def test_serve_host_flag_beats_env(monkeypatch, tmp_path: Path) -> None:
    """#998: ``--host`` is HIGHEST precedence — it overrides RECRUITER_COPILOT_HOST from the env."""
    monkeypatch.setenv("RECRUITER_COPILOT_HOST", "localhost")
    assert _serve_settings(tmp_path, "--host", "127.0.0.1").host == "127.0.0.1"


def test_serve_host_flag_defaults_to_env(monkeypatch, tmp_path: Path) -> None:
    """Without ``--host`` the env value still wins over the default (precedence unchanged)."""
    monkeypatch.setenv("RECRUITER_COPILOT_HOST", "localhost")
    assert _serve_settings(tmp_path).host == "localhost"


def test_serve_exposes_port_flag() -> None:
    """#1002: ``serve --port`` is a real int option; absent it stays None (no override)."""
    assert build_parser().parse_args(["serve", "any_dir", "--port", "9001"]).port == 9001
    assert build_parser().parse_args(["serve", "any_dir"]).port is None


def test_serve_port_flag_beats_env_and_config(monkeypatch, tmp_path: Path) -> None:
    """#1002: ``--port`` is HIGHEST precedence — over PORT in the env and in ``config/.env``."""
    env_file = tmp_path / ".env"
    env_file.write_text("PORT=9100\n", encoding="utf-8")
    monkeypatch.setenv("PORT", "9200")
    args = build_parser().parse_args(
        ["serve", "any_dir", "--env-file", str(env_file), "--port", "9001"]
    )
    assert settings_from_args(args).port == 9001
    monkeypatch.delenv("PORT")
    assert settings_from_args(args).port == 9001  # beats config/.env alone too


def test_serve_port_absent_falls_back_unchanged(monkeypatch, tmp_path: Path) -> None:
    """Without ``--port``: env > ``config/.env`` > default 8765 (precedence unchanged)."""
    env_file = tmp_path / ".env"
    env_file.write_text("PORT=9100\n", encoding="utf-8")
    monkeypatch.delenv("PORT", raising=False)
    assert _serve_settings(tmp_path).port == 8765
    args = build_parser().parse_args(["serve", "any_dir", "--env-file", str(env_file)])
    assert settings_from_args(args).port == 9100
    monkeypatch.setenv("PORT", "9200")
    assert settings_from_args(args).port == 9200


# ── #2048 F5: serve flags for #2063's opt-in STT settings ────────────────────────────────────

_STT_FLAG_VALUES = {
    "stt_context_prompt": ("--stt-context-prompt", "STT_CONTEXT_PROMPT", "1", True),
    "stt_context_max_chars": ("--stt-context-max-chars", "STT_CONTEXT_MAX_CHARS", "60", 60),
    "stt_context_max_seconds": ("--stt-context-max-seconds", "STT_CONTEXT_MAX_SECONDS", "4", 4.0),
    "stt_model_interviewer": ("--stt-model-interviewer", "STT_MODEL_INTERVIEWER", "small", "small"),
    "stt_model_candidate": ("--stt-model-candidate", "STT_MODEL_CANDIDATE", "medium", "medium"),
    "stt_language_unsure_mode": (
        "--stt-language-unsure-mode",
        "STT_LANGUAGE_UNSURE_MODE",
        "sticky",
        "sticky",
    ),
    "stt_language_unsure_seconds": (
        "--stt-language-unsure-seconds",
        "STT_LANGUAGE_UNSURE_SECONDS",
        "3",
        3.0,
    ),
    "stt_language_unsure_prob": (
        "--stt-language-unsure-prob",
        "STT_LANGUAGE_UNSURE_PROB",
        "0.8",
        0.8,
    ),
    "stt_language_sticky_override_prob": (
        "--stt-language-sticky-override-prob",
        "STT_LANGUAGE_STICKY_OVERRIDE_PROB",
        "0.95",
        0.95,
    ),
    "segment_merge_short_seconds": (
        "--segment-merge-short-seconds",
        "SEGMENT_MERGE_SHORT_SECONDS",
        "1.2",
        1.2,
    ),
    "segment_merge_max_gap_seconds": (
        "--segment-merge-max-gap-seconds",
        "SEGMENT_MERGE_MAX_GAP_SECONDS",
        "0.7",
        0.7,
    ),
    "segment_merge_max_wait_seconds": (
        "--segment-merge-max-wait-seconds",
        "SEGMENT_MERGE_MAX_WAIT_SECONDS",
        "5",
        5.0,
    ),
}


def test_every_2063_stt_setting_is_a_serve_flag_named_after_its_env_var() -> None:
    assert set(_STT_FLAG_VALUES) == set(config.STT_SERVE_FIELDS)
    for name, (flag, env, _raw, _want) in _STT_FLAG_VALUES.items():
        assert config.ENV_MAP[env] == name and flag == "--" + env.lower().replace("_", "-")


def test_serve_stt_flags_defaults_unchanged(monkeypatch, tmp_path: Path) -> None:
    for _flag, env, _raw, _want in _STT_FLAG_VALUES.values():
        monkeypatch.delenv(env, raising=False)
    s, d = _serve_settings(tmp_path), config.Settings()
    for name in config.STT_SERVE_FIELDS:
        assert getattr(s, name) == getattr(d, name), name
    assert s.stt_context_prompt is False and s.segment_merge_short_seconds == 0.0
    assert s.stt_language_unsure_mode == "off"


def test_serve_stt_flags_precedence_cli_env_config_default(monkeypatch, tmp_path: Path) -> None:
    """CLI > env > config file > default, for every #2063 STT setting."""
    other = {  # a second non-default value per setting: env differs from the config file
        "stt_context_prompt": ("0", False),
        "stt_context_max_chars": ("70", 70),
        "stt_context_max_seconds": ("5", 5.0),
        "stt_model_interviewer": ("base", "base"),
        "stt_model_candidate": ("base", "base"),
        "stt_language_unsure_mode": ("rescore", "rescore"),
        "stt_language_unsure_seconds": ("2", 2.0),
        "stt_language_unsure_prob": ("0.7", 0.7),
        "stt_language_sticky_override_prob": ("0.99", 0.99),
        "segment_merge_short_seconds": ("0.9", 0.9),
        "segment_merge_max_gap_seconds": ("0.4", 0.4),
        "segment_merge_max_wait_seconds": ("6", 6.0),
    }
    env_file = tmp_path / ".env"
    env_file.write_text(
        "".join(f"{env}={raw}\n" for _f, env, raw, _w in _STT_FLAG_VALUES.values()),
        encoding="utf-8",
    )
    for _flag, env, _raw, _want in _STT_FLAG_VALUES.values():
        monkeypatch.delenv(env, raising=False)
    base = ["serve", "any_dir", "--env-file", str(env_file)]
    from_file = settings_from_args(build_parser().parse_args(base))
    for name, (_flag, _env, _raw, want) in _STT_FLAG_VALUES.items():
        assert getattr(from_file, name) == want, name  # config file beats the default
    for name, (_flag, env, _raw, _want) in _STT_FLAG_VALUES.items():
        monkeypatch.setenv(env, other[name][0])
    from_env = settings_from_args(build_parser().parse_args(base))
    for name in config.STT_SERVE_FIELDS:
        assert getattr(from_env, name) == other[name][1], name  # env beats the file
    argv = list(base)
    for name, (flag, _env, raw, _want) in _STT_FLAG_VALUES.items():
        argv += [flag] if name == "stt_context_prompt" else [flag, raw]
    from_cli = settings_from_args(build_parser().parse_args(argv))
    for name, (_flag, _env, _raw, want) in _STT_FLAG_VALUES.items():
        assert getattr(from_cli, name) == want, name  # CLI beats env
    off = settings_from_args(build_parser().parse_args([*argv, "--no-stt-context-prompt"]))
    assert off.stt_context_prompt is False


def test_serve_stt_flags_are_validated_like_the_env(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):  # argparse: not a mode
        build_parser().parse_args(["serve", "--stt-language-unsure-mode", "maybe"])
    with pytest.raises(SettingsError, match="STT_LANGUAGE_UNSURE_PROB=1.5 must be within 0..1"):
        _serve_settings(tmp_path, "--stt-language-unsure-prob", "1.5")


def test_workspace_home_passes_the_effective_stt_values_to_each_cockpit(tmp_path: Path) -> None:
    from recruiter_copilot.workspace_app import CockpitChildren

    s = config.Settings(stt_context_prompt=True, segment_merge_short_seconds=1.2)
    cmd = CockpitChildren(s, popen=lambda cmd: None).command(tmp_path, 8766)
    assert "--stt-context-prompt" in cmd
    assert cmd[cmd.index("--segment-merge-short-seconds") + 1] == "1.2"
    child = settings_from_args(build_parser().parse_args(cmd[3:] + ["--env-file", "none"]))
    for name in config.STT_SERVE_FIELDS:
        assert getattr(child, name) == getattr(s, name), name
    plain = CockpitChildren(config.Settings(), popen=lambda cmd: None).command(tmp_path, 8766)
    assert "--no-stt-context-prompt" in plain


def test_serve_out_of_range_port_flag_is_refused(tmp_path: Path) -> None:
    """``--port`` goes through the same validation as PORT — no CLI bypass of the range check."""
    with pytest.raises(SettingsError, match="out of range"):
        _serve_settings(tmp_path, "--port", "70000")


def test_serve_help_lists_port(capsys) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve", "--help"])
    assert "--port" in capsys.readouterr().out


@pytest.mark.parametrize("host", ["0.0.0.0", "203.0.113.5"])
def test_serve_non_loopback_host_flag_is_refused(monkeypatch, tmp_path: Path, host: str) -> None:
    """D14: a non-loopback ``--host`` is refused at load — no CLI bypass, even over a valid env host."""
    monkeypatch.setenv("RECRUITER_COPILOT_HOST", "127.0.0.1")
    with pytest.raises(SettingsError, match="loopback"):
        _serve_settings(tmp_path, "--host", host)


def test_serve_container_flag_allows_only_the_wildcard(monkeypatch, tmp_path: Path) -> None:
    """D14 amendment 11-23: under SECOND_CHAIR_IN_CONTAINER=1 ``--host 0.0.0.0`` loads, a LAN IP
    is still refused; the cockpit port range flags reach the settings (CLI > env)."""
    monkeypatch.setenv("SECOND_CHAIR_IN_CONTAINER", "1")
    monkeypatch.setenv("COCKPIT_PORT_FIRST", "9000")
    s = _serve_settings(
        tmp_path, "--host", "0.0.0.0", "--cockpit-port-first", "8766", "--cockpit-port-count", "10"
    )
    assert s.host == "0.0.0.0" and s.in_container and s.cockpit_ports() == range(8766, 8776)
    with pytest.raises(SettingsError, match="container wildcard"):
        _serve_settings(tmp_path, "--host", "203.0.113.5")


# ── D27: public name Second Chair, `recruiter-copilot` kept as an alias ─────────────────────


def test_pyproject_declares_both_console_scripts_on_one_entry_point() -> None:
    """D27: `second-chair` is the distribution + command; `recruiter-copilot` stays an alias."""
    import tomllib

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert meta["name"] == "second-chair"
    scripts = meta["scripts"]
    assert scripts["second-chair"] == "recruiter_copilot.cli:main"
    assert scripts["recruiter-copilot"] == scripts["second-chair"]


def test_version_and_prog_show_second_chair(capsys) -> None:
    """D27: whichever alias launched it, help and --version name the product's command."""
    parser = build_parser()
    assert parser.prog == "second-chair"
    with pytest.raises(SystemExit):
        parser.parse_args(["--version"])
    assert capsys.readouterr().out.startswith("second-chair ")

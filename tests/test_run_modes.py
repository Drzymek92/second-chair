"""W3b (#2383 run modes + #2370 model per feature): local only / mix / cloud only, one route per
feature, the key refusals, the candidate-document tick for a cloud analysis, the model picker's
listing + warnings, and what reports / drafts / the SI1 line record.

Offline only: every cloud provider in the no-construction proof is a fake that FAILS the test when
built, and every socket connect fails too; the other tests use stub chats / STT, dummy keys and
stubbed Ollama / nvidia-smi answers. No GPU, no model, no network.
"""

from __future__ import annotations

import asyncio
import io
import json
import socket
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_prep import good_reply
from test_prep_profile import CV_LINES, Recorder, make, no_cv_in
from test_prepare_one_pass import prepare
from test_workspace_app import BASE, new_job, wait_task

from recruiter_copilot import analysis, cli, config, llm, pipeline, server, stt, ui_i18n
from recruiter_copilot.config import (
    FEATURE_NAMES,
    SETTINGS_FILE,
    Settings,
    SettingsError,
    effective_mode,
    load_settings,
    read_settings_file,
    route_for,
    routes,
)
from recruiter_copilot.llm import (
    AnthropicChatProvider,
    ChatError,
    OllamaProvider,
    OpenAIChatProvider,
    build_feature_chat,
    build_prep_chat_provider,
)
from recruiter_copilot.models import Profile, Speaker, TranscriptLine
from recruiter_copilot.report import build_report, render_html, render_markdown
from recruiter_copilot.store import load_session
from recruiter_copilot.stt import ApiSttProvider, LocalWhisperProvider, build_feature_stt
from recruiter_copilot.workspace_app import (
    create_workspace_app,
    model_catalogue,
    route_warnings,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPENAI = "sk-test-DUMMY-w3b-openai-0001"
ANTHROPIC = "sk-ant-test-DUMMY-w3b-0002"
SAME = {"origin": BASE}
CHAT = ("prep", "analysis", "matcher_llm")
STT = ("stt_live", "stt_posthoc")
CLOUD_CLASS = {"prep": AnthropicChatProvider, "analysis": AnthropicChatProvider}

# one mix table where every neighbour differs: the call sites must not share a route
MIX = {
    "prep": "cloud",
    "pl_wording": "local",  # W4b (#2374)
    "analysis": "local",
    "matcher_llm": "cloud",
    "stt_live": "cloud",
    "stt_posthoc": "local",
}


def keyed(**kw) -> Settings:
    return Settings(openai_api_key=OPENAI, anthropic_api_key=ANTHROPIC, **kw)


def mix_settings(**kw) -> Settings:
    return keyed(mode="mix", feature_backend=dict(MIX), matcher_route="hybrid", **kw)


# ── the matrix: mode × feature → the provider class ─────────────────────────────────────────


@pytest.mark.parametrize("mode", ["local", "mix", "cloud"])
@pytest.mark.parametrize("feature", FEATURE_NAMES)
def test_matrix_mode_by_feature_gives_the_provider_class(mode: str, feature: str) -> None:
    s = mix_settings() if mode == "mix" else keyed(mode=mode, matcher_route="hybrid")
    backend = {"local": "local", "cloud": "cloud", "mix": MIX[feature]}[mode]
    assert route_for(s, feature).backend == backend
    if feature in CHAT:
        built = build_feature_chat(s, feature)
        want = OllamaProvider if backend == "local" else AnthropicChatProvider  # anthropic key
        assert type(built) is want, (mode, feature, type(built))
    else:
        built = build_feature_stt(s, feature)
        want = LocalWhisperProvider if backend == "local" else ApiSttProvider
        assert type(built) is want, (mode, feature, type(built))


def test_an_openai_prefixed_model_goes_to_the_openai_endpoint_with_only_that_key() -> None:
    s = keyed(mode="cloud", feature_model={"analysis.cloud": "openai:gpt-4o"})
    r = route_for(s, "analysis")
    assert (r.provider, r.model) == ("openai-compatible", "gpt-4o")
    chat = build_feature_chat(s, "analysis")
    assert isinstance(chat, OpenAIChatProvider) and chat.model_name == "gpt-4o"
    assert chat.settings.anthropic_api_key == ""  # the copy never carries the other key
    assert s.anthropic_api_key == ANTHROPIC  # the original is untouched


def test_the_defaults_are_todays_models() -> None:
    s = Settings()
    assert effective_mode(s) == "local"
    got = {n: (r.backend, r.provider, r.model) for n, r in routes(s).items()}
    assert got == {
        "prep": ("local", "ollama", config.DEFAULT_ANALYSER_MODEL),
        "pl_wording": ("local", "ollama", config.DEFAULT_ANALYSER_MODEL),  # W4b: prep's model
        "analysis": ("local", "ollama", config.DEFAULT_ANALYSER_MODEL),
        "matcher_llm": ("local", "ollama", config.DEFAULT_ANALYSER_MODEL),
        "stt_live": ("local", "faster-whisper", config.DEFAULT_STT_MODEL),
        "stt_posthoc": ("local", "faster-whisper", config.DEFAULT_STT_MODEL),
    }
    a = Settings(anthropic_api_key=ANTHROPIC, prep_chat_model="claude-x")
    assert route_for(a, "prep", "cloud").model == "claude-x"  # PREP_CHAT_MODEL, as before
    assert route_for(a, "analysis", "cloud").model == config.DEFAULT_ANTHROPIC_MODEL
    o = Settings(openai_api_key=OPENAI)
    assert route_for(o, "analysis", "cloud").model == config.DEFAULT_OPENAI_CHAT_MODEL
    assert route_for(o, "stt_live", "cloud").model == "whisper-1"


# ── the call sites each ask for their own feature ───────────────────────────────────────────


def _session_dir(tmp_path: Path) -> Path:
    from recruiter_copilot.pipeline import PipelineStats, save_transcript
    from recruiter_copilot.store import new_session

    _, folder = new_session(tmp_path, "cand1", "Engineer", "Candidate")
    lines = [
        TranscriptLine(0.0, 5.0, "Tell me about the project.", Speaker.INTERVIEWER, "en"),
        TranscriptLine(6.0, 12.0, "I built the search service.", Speaker.CANDIDATE, "en"),
    ]
    save_transcript(folder, lines, PipelineStats(lines=2), [])
    return folder


class StubChat:
    def __init__(self, name: str = "stub:m") -> None:
        self.name = name
        self.model_name = name.partition(":")[2]
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, max_tokens=None):  # noqa: ARG002
        self.prompts.append(prompt)

        class _R:
            text = "{}"
            truncated = False
            truncation_signals = ()
            input_tokens = output_tokens = 1

        return _R()


def _silent_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 2 * 16000)
    return path


def test_each_call_site_asks_for_its_own_feature(tmp_path: Path, monkeypatch) -> None:
    """mix: analysis local, matcher cloud, stt_live cloud, stt_posthoc local, prep cloud — every
    call site builds from ITS route's settings copy (profile + model), never a neighbour's."""
    s = mix_settings(feature_model={"analysis.local": "llama3.1:8b"})
    chats: list[Settings] = []
    stts: list[Settings] = []

    def chat_spy(copy: Settings) -> StubChat:
        chats.append(copy)
        return StubChat()

    monkeypatch.setattr(llm, "build_chat_provider", chat_spy)
    monkeypatch.setattr(stt, "build_stt_provider", lambda copy, session=None: stts.append(copy))
    monkeypatch.setattr(server, "build_stt_provider", lambda copy, session=None: stts.append(copy))

    # analysis + the matcher (the CLI's _write_report)
    folder = _session_dir(tmp_path)
    session = load_session(folder)
    lines = pipeline.load_transcript(folder)
    cli._write_report(session, lines, s, folder, io.StringIO())
    assert [c.profile for c in chats] == [Profile.LOCAL, Profile.API]
    assert chats[0].ollama_model == "llama3.1:8b"  # the analysis row's own model
    assert chats[1].anthropic_model == config.DEFAULT_ANTHROPIC_MODEL
    # prep (the CLI's per-run line + provider)
    chats.clear()
    cli._prep_chat(s, io.StringIO())
    assert [c.profile for c in chats] == [Profile.API]
    # stt_posthoc (the pipeline)
    pipeline.transcribe_recording(session, _silent_wav(tmp_path / "x.wav"), s)
    assert [c.profile for c in stts] == [Profile.LOCAL]
    # stt_live (the cockpit's lazy provider)
    app = server.create_app(s, load_session(PROJECT_ROOT / "examples" / "demo_session"))
    asyncio.run(app.state.cockpit.live.ensure_provider())
    assert [c.profile for c in stts] == [Profile.LOCAL, Profile.API]


# ── local mode: no cloud provider is ever constructed ───────────────────────────────────────


class _Forbidden:
    built: list[str] = []

    def __init__(self, *a, **kw) -> None:  # noqa: ARG002
        _Forbidden.built.append(type(self).__name__)
        raise AssertionError(f"local mode built a cloud provider: {type(self).__name__}")


def test_local_mode_never_constructs_a_cloud_provider(tmp_path: Path, monkeypatch) -> None:
    """Keys are held (both), MATCHER_ROUTE=hybrid, and every call site runs: analysis + matcher
    (CLI analyse), prep (CLI + the workspace's "Draft with"), post-call STT, live STT. A cloud
    class or a socket connect fails the test."""
    _Forbidden.built = []
    for mod, name in (
        (llm, "AnthropicChatProvider"),
        (llm, "OpenAIChatProvider"),
        (stt, "ApiSttProvider"),
    ):
        monkeypatch.setattr(mod, name, type(name, (_Forbidden,), {}))

    def no_connect(*_a, **_k):
        raise AssertionError("a network connect in local mode")

    monkeypatch.setattr(socket.socket, "connect", no_connect)
    monkeypatch.setattr(socket, "create_connection", no_connect)
    monkeypatch.setattr(OllamaProvider, "complete", StubChat().complete)
    monkeypatch.setattr(OllamaProvider, "reset_prompt_cache", lambda self, **_k: True)
    monkeypatch.setattr(LocalWhisperProvider, "decode", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC)
    monkeypatch.setenv("MATCHER_ROUTE", "hybrid")
    env_file = str(tmp_path / "none.env")
    s = load_settings(env_file=Path(env_file))
    assert effective_mode(s) == "local" and s.api_key_present()

    folder = _session_dir(tmp_path)
    assert cli.main(["analyse", str(folder), "--env-file", env_file], out=io.StringIO()) == 0
    ticked = ["analyse", str(folder), "--send-candidate-docs", "--env-file", env_file]
    assert cli.main(ticked, out=io.StringIO()) == 0  # the tick changes nothing locally
    chat, _forced = cli._prep_chat(s, io.StringIO(), cv=True, send_docs=True)
    assert isinstance(chat, OllamaProvider)
    with pytest.raises(ChatError, match="local-only mode"):
        build_prep_chat_provider(s, True)
    session = load_session(folder)
    pipeline.transcribe_recording(session, _silent_wav(tmp_path / "x.wav"), s)
    app = server.create_app(s, load_session(PROJECT_ROOT / "examples" / "demo_session"))
    asyncio.run(app.state.cockpit.live.ensure_provider())
    assert isinstance(app.state.cockpit.live.provider, LocalWhisperProvider)
    # the workspace: no cloud "Draft with", and an api request is refused before anything
    c = TestClient(create_workspace_app(s, tmp_path / "ws"), base_url=BASE)
    slug = new_job(c)
    assert c.get(f"/api/jobs/{slug}").json()["prep"]["api_available"] is False
    r = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3, "draft_with": "api"})
    assert r.status_code == 422 and "local-only mode" in r.json()["error"]
    assert _Forbidden.built == []
    assert ui_i18n.si1_route_lines(s) == {"en": "", "pl": ""}


# ── refusals: never a silent fallback ───────────────────────────────────────────────────────


def test_cloud_without_a_key_is_refused_at_load_in_the_builders_and_on_the_page(
    tmp_path: Path,
) -> None:
    with pytest.raises(SettingsError, match="analysis is set to run in the cloud on"):
        load_settings(environ={"SECOND_CHAIR_MODE": "mix", "SECOND_CHAIR_BACKEND_ANALYSIS": "cloud",
                               "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""},
                      overrides={"anthropic_api_key": None})  # fmt: skip
    with pytest.raises(ChatError, match="no openai-compatible key is held"):
        build_feature_chat(Settings(mode="cloud"), "analysis")
    with pytest.raises(ValueError, match="needs an OpenAI-compatible key"):
        build_feature_stt(Settings(mode="cloud"), "stt_live")
    c = TestClient(create_workspace_app(Settings(), tmp_path / "ws"), base_url=BASE)
    r = c.put("/api/settings", json={"runs": {"mode": "cloud"}}, headers=SAME)
    assert r.status_code == 422 and "set to run in the cloud" in r.json()["error"]
    pl = c.put(
        "/api/settings", json={"runs": {"mode": "cloud"}}, headers={**SAME, "X-UI-Lang": "pl"}
    )
    assert "ma działać w chmurze" in pl.json()["message"]
    assert c.get("/api/settings").json()["runs"]["mode"] == "local"  # nothing applied
    assert read_settings_file(config.default_config_dir()) == {}


def test_cloud_stt_with_only_an_anthropic_key_is_refused_with_why(tmp_path: Path) -> None:
    msg = "Anthropic has no transcription endpoint"
    with pytest.raises(SettingsError, match=msg):
        load_settings(environ={"SECOND_CHAIR_MODE": "cloud", "ANTHROPIC_API_KEY": ANTHROPIC})
    with pytest.raises(ValueError, match=msg):
        build_feature_stt(Settings(mode="cloud", anthropic_api_key=ANTHROPIC), "stt_posthoc")
    s = Settings(anthropic_api_key=ANTHROPIC)
    c = TestClient(create_workspace_app(s, tmp_path / "ws"), base_url=BASE)
    runs = c.get("/api/settings").json()["runs"]
    assert runs["stt_anthropic_only"] is True
    body = {"runs": {"mode": "mix", "features": {"stt_live": {"backend": "cloud"}}}}
    r = c.put("/api/settings", json=body, headers=SAME)
    assert r.status_code == 422 and msg in r.json()["error"]
    # the chat rows CAN go to Anthropic: analysis in the cloud, STT kept here
    ok = {"runs": {"mode": "mix", "features": {"analysis": {"backend": "cloud"}}}}
    r = c.put("/api/settings", json=ok, headers=SAME)
    assert r.status_code == 200, r.text
    rows = {f["name"]: f for f in r.json()["runs"]["features"]}
    assert rows["analysis"]["backend"] == "cloud" and rows["analysis"]["provider"] == "anthropic"
    assert rows["stt_live"]["backend"] == "local"


def test_the_cli_refuses_a_cloud_route_without_a_key(tmp_path: Path, capsys) -> None:
    rc = cli.main(
        ["info", "--mode", "cloud", "--env-file", str(tmp_path / "none.env")], out=io.StringIO()
    )
    assert rc == 1 and "set to run in the cloud" in capsys.readouterr().err


# ── candidate documents: only with the per-run tick, in every mode ──────────────────────────

CV_MARK = "CVMARK-synthetic-0451"
LETTER_MARK = "LETTERMARK-synthetic-0452"
SUMMARY_MARK = "SUMMARYMARK-synthetic-0453"


def _marked_session():
    session = load_session(PROJECT_ROOT / "examples" / "sample_session")  # read only
    session.candidate.cv = f"{CV_MARK} worked on search."
    session.candidate.cover_letter = f"{LETTER_MARK} motivated."
    session.candidate.previous_summary = f"{SUMMARY_MARK} earlier call."
    q = session.questions[0]
    lines = [
        TranscriptLine(0.0, 5.0, q.wording("en"), Speaker.INTERVIEWER, "en"),
        TranscriptLine(6.0, 14.0, "I built the search service in Python.", Speaker.CANDIDATE, "en"),
    ]
    return session, lines


@pytest.mark.parametrize("docs", [False, True])
def test_analysis_sends_candidate_documents_only_when_told(docs: bool) -> None:
    session, lines = _marked_session()
    chat = StubChat("anthropic:claude-x")
    analysis.analyse(session, lines, chat, candidate_docs=docs)
    assert chat.prompts, "no analysis call was made"
    sent = "\n".join(chat.prompts)
    for mark in (CV_MARK, LETTER_MARK, SUMMARY_MARK):
        assert (mark in sent) is docs, (mark, docs)
    assert "search service" in sent  # the transcript-only analysis still runs


@pytest.mark.parametrize(
    "env",
    [
        {"SECOND_CHAIR_MODE": "cloud"},
        {"SECOND_CHAIR_MODE": "mix", "SECOND_CHAIR_BACKEND_ANALYSIS": "cloud"},
        {"PROFILE": "api"},
    ],
)
def test_cloud_analysis_via_the_cli_needs_the_tick_in_every_mode(
    tmp_path: Path, monkeypatch, env: dict
) -> None:
    session, lines = _marked_session()
    from recruiter_copilot.pipeline import PipelineStats, save_transcript
    from recruiter_copilot.store import save_session

    folder = tmp_path / "bundle"
    folder.mkdir()
    save_session(session, folder)
    save_transcript(folder, lines, PipelineStats(lines=2), [])
    seen: list[StubChat] = []

    def build(copy: Settings) -> StubChat:
        assert copy.profile is Profile.API  # the analysis route is the cloud one
        seen.append(StubChat("openai-compatible:gpt-4o-mini"))
        return seen[-1]

    monkeypatch.setattr(llm, "build_chat_provider", build)
    for k, v in {**env, "OPENAI_API_KEY": OPENAI}.items():
        monkeypatch.setenv(k, v)
    env_file = str(tmp_path / "none.env")
    out = io.StringIO()
    assert cli.main(["analyse", str(folder), "--env-file", env_file], out=out) == 0
    assert seen and not any(CV_MARK in p for p in seen[0].prompts)
    assert "the candidate documents stay on this machine" in out.getvalue()
    md = next(folder.glob("report_*.md")).read_text(encoding="utf-8")
    assert "Candidate documents: NOT sent" in md
    for old in folder.glob("report_*"):
        old.unlink()
    assert cli.main(["analyse", str(folder), "--send-candidate-docs", "--env-file", env_file]) == 0
    assert any(CV_MARK in p for p in seen[-1].prompts)
    assert "Candidate documents: SENT" in next(folder.glob("report_*.md")).read_text("utf-8")


@pytest.mark.parametrize(
    "kw",
    [{"mode": "cloud"}, {"mode": "mix", "feature_backend": {"prep": "cloud"}}],
    ids=["cloud", "mix-prep-cloud"],
)
def test_prep_never_sends_the_cv_without_the_tick_in_any_cloud_mode(tmp_path: Path, kw) -> None:
    from test_prep import _cv_reply

    s = Settings(openai_api_key=OPENAI, **kw)
    local = Recorder("ollama", "qwen3:14b", _cv_reply())  # the CV part stays here (no tick)
    api = Recorder("openai-compatible", "gpt-4o-mini", good_reply())
    c = make(tmp_path / "ws", s, local, api)
    slug = new_job(c)
    assert c.get(f"/api/jobs/{slug}").json()["prep"]["default"] == "api"  # the row's backend
    r = prepare(c, slug)  # draft_with = the route default (cloud); no tick
    assert r.status_code == 200, r.text
    wait_task(c, r.json()["task"])
    assert api.prompts and no_cv_in(api.prompts)
    assert any(CV_LINES[1] in p for p in local.prompts)


# ── records: report, draft, the SI1 line ───────────────────────────────────────────────────


def test_the_report_records_every_route_and_what_left(tmp_path: Path) -> None:
    session, lines = _marked_session()
    result = analysis.analyse(session, lines, StubChat(), candidate_docs=False)
    rep = build_report(session, result, mix_settings(), stt_feature="stt_live",
                       candidate_docs_sent=False)  # fmt: skip
    d = rep.disclosure
    assert d.mode == "mix" and d.data_left_machine and d.profile is Profile.API
    recs = {r["feature"]: r for r in d.routes}
    assert set(recs) == set(FEATURE_NAMES)
    assert recs["stt_live"] == {"feature": "stt_live", "backend": "cloud",
                                "provider": "openai-compatible-transcription",
                                "model": "whisper-1", "used": True}  # fmt: skip
    assert recs["prep"]["used"] is False and recs["stt_posthoc"]["used"] is False
    md, html = render_markdown(rep), render_html(rep)
    for text in (md, html):
        assert "Route analysis: local — ollama" in text
        assert "Route matcher_llm: cloud — anthropic (claude-sonnet-5-5)" in text
        assert "Route prep: cloud — anthropic (claude-sonnet-5-5) (not used in this run)" in text
        assert "Run mode: mix" in text
    assert "stt_live → openai-compatible-transcription (whisper-1): the live call audio" in md
    assert OPENAI not in md and ANTHROPIC not in md
    local = build_report(session, result, Settings())
    assert local.disclosure.candidate_docs == "local" and not local.disclosure.data_left_machine
    assert "no — all processing stayed on this machine" in render_markdown(local)


def test_a_draft_records_feature_backend_provider_and_model(tmp_path: Path) -> None:
    from recruiter_copilot import prep

    reply = good_reply() if isinstance(good_reply(), str) else json.dumps(good_reply())
    for name, backend in (("ollama:qwen3:14b", "local"), ("anthropic:claude-x", "cloud")):
        chat = StubChat(name)
        chat.complete = lambda *a, **k: type("R", (), {"text": reply, "input_tokens": 1,
                                                        "output_tokens": 1,
                                                        "truncation_signals": ()})()  # fmt: skip
        _v, stats = prep._generate(chat, "PROMPT", lambda obj: prep.PrepValidation(), 100)
        got = (stats.feature, stats.backend, stats.provider)
        assert got == ("prep", backend, name.split(":")[0])


@pytest.mark.parametrize(
    "s,named,absent",
    [
        (Settings(), [], list(FEATURE_NAMES)),
        (mix_settings(), ["prep", "matcher_llm", "stt_live"], ["analysis", "stt_posthoc"]),
        (keyed(mode="cloud"), ["prep", "analysis", "stt_live", "stt_posthoc"], ["matcher_llm"]),
    ],
    ids=["local", "mix", "cloud"],
)
def test_the_si1_line_names_exactly_the_cloud_features(s: Settings, named, absent) -> None:
    lines = ui_i18n.si1_route_lines(s)
    for lang in ("en", "pl"):
        line = lines[lang]
        if not named:
            assert line == ""
            continue
        assert "SI1" in line
        for n in named:
            assert ui_i18n.feature_label(n, lang) in line
        for n in absent:
            assert ui_i18n.feature_label(n, lang) not in line
    if named:
        assert lines["en"].startswith("!! cloud:") and lines["pl"].startswith("!! chmura:")


# ── aliases ─────────────────────────────────────────────────────────────────────────────────


def _routes(env: dict) -> dict:
    s = load_settings(environ={"OPENAI_API_KEY": OPENAI, **env})
    return {n: r.as_record() for n, r in routes(s).items()}, effective_mode(s)


def test_the_profile_aliases_give_the_same_routes_as_the_matching_mode() -> None:
    assert _routes({"PROFILE": "api"}) == _routes({"SECOND_CHAIR_MODE": "cloud"})
    assert _routes({"PROFILE": "api"})[1] == "cloud"
    alias = _routes({"PROFILE": "local", "PREP_PROFILE": "api"})
    # W4b: the pl_wording row follows PREP_PROFILE like prep (the review of prep's own draft)
    assert alias == _routes(
        {
            "SECOND_CHAIR_MODE": "mix",
            "SECOND_CHAIR_BACKEND_PREP": "cloud",
            "SECOND_CHAIR_BACKEND_PL_WORDING": "cloud",
        }
    )
    assert alias[1] == "mix" and alias[0]["prep"]["backend"] == "cloud"
    assert {n for n, r in alias[0].items() if r["backend"] == "cloud"} == {"prep", "pl_wording"}
    assert _routes({}) == _routes({"SECOND_CHAIR_MODE": "local"})
    # PROFILE=api + PREP_PROFILE=local → mix with everything but prep in the cloud
    rest = _routes({"PROFILE": "api", "PREP_PROFILE": "local"})
    assert rest[1] == "mix" and rest[0]["prep"]["backend"] == "local"


def test_an_environment_alias_beats_a_mode_saved_on_the_page(isolated_config_dir) -> None:
    config.write_settings_file(isolated_config_dir, {"mode": "local"})
    s = load_settings(environ={"PROFILE": "api", "OPENAI_API_KEY": OPENAI})
    assert effective_mode(s) == "cloud" and config.mode_source(s) == "env"
    s2 = load_settings(environ={"OPENAI_API_KEY": OPENAI})
    assert effective_mode(s2) == "local" and config.mode_source(s2) == "settings"


def test_cli_flags_set_the_mode_and_the_rows(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(
        ["info", "--mode", "mix", "--feature-backend", "analysis=cloud",
         "--feature-model", "analysis.cloud=openai:gpt-4o", "--env-file", str(tmp_path / "x")]
    )  # fmt: skip
    import os

    os.environ["OPENAI_API_KEY"] = OPENAI
    try:
        s = cli.settings_from_args(args)
    finally:
        del os.environ["OPENAI_API_KEY"]
    r = route_for(s, "analysis")
    assert (effective_mode(s), r.backend, r.provider, r.model) == (
        "mix",
        "cloud",
        "openai-compatible",
        "gpt-4o",
    )
    assert s.sources["feature_backend.analysis"] == "cli"
    assert config.route_flag_args(s)[:2] == ["--mode", "mix"]
    with pytest.raises(SettingsError, match="NAME=VALUE"):
        config.parse_feature_pairs(["analysis"], "feature-backend")


def test_a_cockpit_child_gets_the_effective_routes_as_flags() -> None:
    from recruiter_copilot.workspace_app import CockpitChildren

    s = mix_settings(feature_model={"stt_live.cloud": "gpt-4o-transcribe"})
    cmd = CockpitChildren(s, port_free=lambda p: True).command(Path("/x"), 9000)
    assert cmd[cmd.index("--mode") + 1] == "mix"
    pairs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--feature-backend"]
    assert "stt_live=cloud" in pairs and "analysis=local" in pairs
    assert "stt_live.cloud=gpt-4o-transcribe" in cmd
    assert OPENAI not in " ".join(cmd) and ANTHROPIC not in " ".join(cmd)
    # the child parses them back to the same routes
    child = cli.build_parser().parse_args(["serve", *cmd[cmd.index("/x") :]])
    overrides = {
        "feature_backend": config.parse_feature_pairs(child.feature_backend, "x"),
        "feature_model": config.parse_feature_pairs(child.feature_model, "x"),
        "mode": child.mode,
        "matcher_route": "hybrid",
    }
    back = load_settings(
        overrides=overrides,
        environ={"OPENAI_API_KEY": OPENAI, "ANTHROPIC_API_KEY": ANTHROPIC},
    )
    assert {n: r.as_record() for n, r in routes(back).items()} == {
        n: r.as_record() for n, r in routes(s).items()
    }


# ── settings: schema 1 → 2, locks ───────────────────────────────────────────────────────────


def test_a_schema_1_file_reads_and_a_save_writes_schema_2(tmp_path: Path, isolated_config_dir):
    isolated_config_dir.mkdir(mode=0o700, parents=True)
    old = {"schema": 1, "values": {"interviewer_name": "Ann", "keep_audio": True}}
    (isolated_config_dir / SETTINGS_FILE).write_text(json.dumps(old), encoding="utf-8")
    s = load_settings(environ={"OPENAI_API_KEY": OPENAI})
    assert s.interviewer_name == "Ann" and s.keep_audio and effective_mode(s) == "local"
    c = TestClient(create_workspace_app(s, tmp_path / "ws"), base_url=BASE)
    body = {
        "runs": {
            "mode": "mix",
            "features": {
                "analysis": {"backend": "cloud", "model": "openai:gpt-4o"},
                "stt_posthoc": {"backend": "local", "model": "small"},
            },
        }
    }
    r = c.put("/api/settings", json=body, headers=SAME)
    assert r.status_code == 200, r.text
    disk = json.loads((isolated_config_dir / SETTINGS_FILE).read_text(encoding="utf-8"))
    assert disk["schema"] == 2 and disk["values"]["interviewer_name"] == "Ann"
    assert disk["values"]["mode"] == "mix"
    assert disk["values"]["features"]["analysis"] == {"backend": "cloud", "cloud": "openai:gpt-4o"}
    assert disk["values"]["features"]["stt_posthoc"] == {"local": "small"}
    again = load_settings(environ={"OPENAI_API_KEY": OPENAI})  # a restart reads it back
    assert route_for(again, "analysis").as_record() == {
        "feature": "analysis",
        "backend": "cloud",
        "provider": "openai-compatible",
        "model": "gpt-4o",
    }
    assert route_for(again, "stt_posthoc").model == "small"
    bad = {"runs": {"features": {"stt_posthoc": {"backend": "local", "model": "distil-large-v3"}}}}
    assert c.put("/api/settings", json=bad, headers=SAME).status_code == 422


def test_environment_and_cli_values_are_locked(tmp_path: Path) -> None:
    s = load_settings(
        environ={
            "SECOND_CHAIR_MODE": "mix",
            "SECOND_CHAIR_BACKEND_PREP": "local",
            "SECOND_CHAIR_LOCAL_MODEL_ANALYSIS": "llama3.1:8b",
            "OPENAI_API_KEY": OPENAI,
        }
    )
    c = TestClient(create_workspace_app(s, tmp_path / "ws"), base_url=BASE)
    runs = c.get("/api/settings").json()["runs"]
    rows = {f["name"]: f for f in runs["features"]}
    assert runs["mode_locked"] and runs["mode_source"] == "env"
    assert rows["prep"]["backend_locked"] and not rows["analysis"]["backend_locked"]
    assert rows["analysis"]["models"]["local"] == {
        "value": "llama3.1:8b",
        "provider": "ollama",
        "source": "env",
        "locked": True,
    }
    for body, what in (
        ({"mode": "cloud"}, "the run mode is set by the environment"),
        ({"features": {"prep": {"backend": "cloud"}}}, "where prep runs is set by the environment"),
        (
            {"features": {"analysis": {"backend": "local", "model": "qwen3:14b"}}},
            "the analysis model is set by the environment",
        ),
    ):
        r = c.put("/api/settings", json={"runs": body}, headers=SAME)
        assert r.status_code == 409 and what in r.json()["error"], r.text
    # the same values sent back unchanged are fine (the page sends the whole table)
    same = {"mode": "mix", "features": {"prep": {"backend": "local"}}}
    assert c.put("/api/settings", json={"runs": same}, headers=SAME).status_code == 200
    cli_s = load_settings(overrides={"mode": "local"}, environ={"SECOND_CHAIR_MODE": "cloud"})
    assert effective_mode(cli_s) == "local" and config.mode_source(cli_s) == "cli"


# ── the model picker: listing + the three warnings ──────────────────────────────────────────


def test_ollama_listing_reads_tags_and_each_show(monkeypatch) -> None:
    calls: list[str] = []

    def fake(url, body=None, timeout=10.0):  # noqa: ARG001
        calls.append(url.rsplit("/", 1)[1])
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3-16k:14b", "size": 9_300 * 2**20},
                               {"name": "llama3.1:8b", "size": 4_900 * 2**20}]}  # fmt: skip
        if body["model"] == "qwen3-16k:14b":
            return {"parameters": "num_ctx                        16384\ntemperature 0"}
        return {"parameters": "temperature 0.6"}

    monkeypatch.setattr(llm, "_ollama_json", fake)
    real = _ORIGINAL_OLLAMA_MODELS  # conftest stubs the module attribute per test
    got = real(Settings())
    assert got == [
        {"name": "qwen3-16k:14b", "size_mib": 9300, "window": 16384, "window_source": "baked"},
        {
            "name": "llama3.1:8b",
            "size_mib": 4900,
            "window": 4096,
            "window_source": "ollama_default",
        },
    ]
    assert calls == ["tags", "show", "show"]

    def down(url, body=None, timeout=10.0):  # noqa: ARG001
        raise OSError("refused")

    monkeypatch.setattr(llm, "_ollama_json", down)
    assert real(Settings()) is None


_ORIGINAL_OLLAMA_MODELS = llm.ollama_models  # bound at import, before conftest's per-test stub


CATALOGUE_MODELS = [
    {"name": "qwen3-16k:14b", "size_mib": 11000, "window": 16384, "window_source": "baked"},
    {"name": "qwen3:14b", "size_mib": 9300, "window": 4096, "window_source": "ollama_default"},
    {"name": "llama3.1:8b", "size_mib": 4900, "window": 4096, "window_source": "ollama_default"},
]


def test_the_catalogue_lists_local_whisper_and_configured_cloud_models() -> None:
    cat = model_catalogue(Settings(), CATALOGUE_MODELS, 12000)
    assert [m["name"] for m in cat["local_chat"]] == ["qwen3-16k:14b", "qwen3:14b", "llama3.1:8b"]
    assert {m["name"] for m in cat["local_stt"]} >= {"large-v3-turbo", "small", "medium"}
    assert not any(m["name"].startswith("distil") for m in cat["local_stt"])
    assert cat["cloud_chat"]["anthropic"][0] == {
        "value": "anthropic:claude-sonnet-5-5",
        "name": "claude-sonnet-5-5",
        "window": 200000,
    }
    assert cat["cloud_stt"][0]["value"] == "whisper-1" and cat["vram_free_mib"] == 12000
    down = model_catalogue(Settings(ollama_model="mine:1b"), None, None)
    assert down["ollama_answered"] is False
    assert down["local_chat"] == [
        {"name": "mine:1b", "size_mib": None, "window": None, "installed": False}
    ]


def test_warning_vram_when_a_local_model_will_not_fit_and_unknown_says_so() -> None:
    s = Settings()
    warns = route_warnings(s, model_catalogue(s, CATALOGUE_MODELS, 8000))
    vram = {"code": "vram", "model": "qwen3-16k:14b", "need": 11000, "free": 8000}
    assert vram in warns["analysis"]
    assert not any(w["code"] == "vram" for w in warns.get("stt_live", []))  # 2250 MiB fits
    unknown = route_warnings(s, model_catalogue(s, CATALOGUE_MODELS, None))
    assert {"code": "vram_unknown", "model": "qwen3-16k:14b"} in unknown["analysis"]


def test_warning_when_the_analysis_window_is_below_16384() -> None:
    s = Settings(feature_model={"analysis.local": "qwen3:14b"})
    warns = route_warnings(s, model_catalogue(s, CATALOGUE_MODELS, 64000))
    assert warns["analysis"] == [
        {"code": "window", "model": "qwen3:14b", "window": 4096, "min": 16384}
    ]
    ok = route_warnings(Settings(), model_catalogue(Settings(), CATALOGUE_MODELS, 64000))
    assert "analysis" not in ok
    gone = route_warnings(Settings(), model_catalogue(Settings(), None, 64000))
    assert {"code": "window_unknown", "model": "qwen3-16k:14b"} in gone["analysis"]


def test_warning_when_prep_or_the_matcher_loads_a_second_large_model() -> None:
    s = Settings(
        matcher_route="llm",
        feature_model={"prep.local": "llama3.1:8b", "matcher_llm.local": "qwen3:14b"},
    )
    warns = route_warnings(s, model_catalogue(s, CATALOGUE_MODELS, 64000))
    assert warns["prep"] == [
        {
            "code": "second_model",
            "model": "llama3.1:8b",
            "analysis_model": "qwen3-16k:14b",
            "size": 4900,
        }
    ]
    assert warns["matcher_llm"][0]["code"] == "second_model"
    same = route_warnings(Settings(), model_catalogue(Settings(), CATALOGUE_MODELS, 64000))
    assert "prep" not in same  # same model as the analysis one: nothing to add


def test_the_models_endpoint_uses_the_probe_and_never_a_cloud_call(tmp_path: Path) -> None:
    asked: list[int] = []

    def probe():
        asked.append(1)
        return CATALOGUE_MODELS, 8000

    s = Settings(anthropic_api_key=ANTHROPIC)
    app = create_workspace_app(s, tmp_path / "ws", model_probe=probe)
    c = TestClient(app, base_url=BASE)
    body = c.get("/api/settings/models").json()
    assert asked == [1] and body["warnings"]["analysis"][0]["code"] == "vram"
    assert body["cloud_chat"]["anthropic"][0]["name"] == "claude-sonnet-5-5"
    assert ANTHROPIC not in json.dumps(body)


def test_saving_a_key_makes_no_cloud_request(tmp_path: Path, monkeypatch) -> None:
    _Forbidden.built = []
    for mod, name in ((llm, "AnthropicChatProvider"), (llm, "OpenAIChatProvider"),
                      (stt, "ApiSttProvider")):  # fmt: skip
        monkeypatch.setattr(mod, name, type(name, (_Forbidden,), {}))

    def no_connect(*_a, **_k):
        raise AssertionError("saving a key opened a connection")

    monkeypatch.setattr(socket.socket, "connect", no_connect)
    c = TestClient(create_workspace_app(Settings(), tmp_path / "ws"), base_url=BASE)
    keys = {"openai": {"value": OPENAI}, "anthropic": {"value": ANTHROPIC}}
    assert c.put("/api/settings", json={"keys": keys}, headers=SAME).status_code == 200
    assert c.get("/api/settings/models").status_code == 200
    assert _Forbidden.built == []

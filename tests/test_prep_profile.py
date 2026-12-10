"""#2055 — interview prep's own profile (D12 amendment 11-26, D29 note 11-26, SI1 amended 11-26).

Settings precedence (CLI > env > config file > default = follow PROFILE), the provider split (live
STT / analysis keep ``build_chat_provider``), and the workspace app's per-run ``draft_with`` +
``send_candidate_docs`` enforcement with stub chats that RECORD which provider got which prompt.
No model, no network, no real key: the keys below are dummies that never leave the process.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_prep import CV, OFFER, _cv_reply, good_reply
from test_prepare_one_pass import prepare
from test_workspace_app import BASE, new_job, wait_task

from recruiter_copilot import prep, ui_i18n
from recruiter_copilot.cli import main
from recruiter_copilot.config import (
    DEFAULT_ANALYSER_MODEL,
    Settings,
    SettingsError,
    load_settings,
)
from recruiter_copilot.llm import (
    AnthropicChatProvider,
    ChatError,
    OllamaProvider,
    OpenAIChatProvider,
    build_chat_provider,
    build_prep_chat_provider,
)
from recruiter_copilot.models import Profile
from recruiter_copilot.workspace_app import create_workspace_app, prep_view

KEY = "dummy-key-w31-not-real"
CV_LINES = [ln for ln in CV.splitlines() if ln.strip()]


def cv_reply_unlinked() -> dict:
    """The CV reply without requirement links (a bundle with no accepted requirements)."""
    reply = _cv_reply()
    for q in reply["questions"]:
        q["requirement_ids"] = []
    return reply


# ── settings ────────────────────────────────────────────────────────────────────────────────


def _load(tmp_path: Path, env: dict[str, str], file_text: str = "", **cli) -> Settings:
    env_file = tmp_path / "x.env"
    env_file.write_text(file_text, encoding="utf-8")
    return load_settings(overrides=cli, env_file=env_file, environ=env)


def test_prep_profile_precedence_cli_env_config_default(tmp_path: Path) -> None:
    keyed = {"OPENAI_API_KEY": KEY}
    # default: follow PROFILE
    assert _load(tmp_path, {}).effective_prep_profile() is Profile.LOCAL
    s = _load(tmp_path, {**keyed, "PROFILE": "api"})
    assert s.prep_profile is None and s.effective_prep_profile() is Profile.API
    # config file beats the default
    s = _load(tmp_path, keyed, "PREP_PROFILE=api\n")
    assert s.effective_prep_profile() is Profile.API and s.profile is Profile.LOCAL
    # env beats the config file
    s = _load(tmp_path, {**keyed, "PREP_PROFILE": "local"}, "PREP_PROFILE=api\n")
    assert s.effective_prep_profile() is Profile.LOCAL
    # CLI beats env (and an empty env value falls through to the file)
    s = _load(tmp_path, {**keyed, "PREP_PROFILE": "local"}, prep_profile="api")
    assert s.effective_prep_profile() is Profile.API
    s = _load(tmp_path, {**keyed, "PREP_PROFILE": ""}, "PREP_PROFILE=api\n")
    assert s.effective_prep_profile() is Profile.API
    s = _load(tmp_path, keyed, "PREP_CHAT_MODEL=llama3.1:8b\n")
    assert s.prep_chat_model == "llama3.1:8b" and s.prep_api_model() == "llama3.1:8b"
    assert s.redacted()["openai_api_key"] == "set" and KEY not in json.dumps(s.redacted())


def test_prep_thinking_precedence_cli_env_config_default(tmp_path: Path) -> None:
    """#2047 opt-in: default on; config file < env < CLI; the parser maps the flag pair."""
    from recruiter_copilot.cli import build_parser, settings_from_args

    assert _load(tmp_path, {}).prep_thinking is True and Settings().prep_thinking is True
    assert _load(tmp_path, {}, "PREP_THINKING=off\n").prep_thinking is False
    assert _load(tmp_path, {"PREP_THINKING": "on"}, "PREP_THINKING=off\n").prep_thinking is True
    assert _load(tmp_path, {"PREP_THINKING": "on"}, prep_thinking=False).prep_thinking is False
    assert _load(tmp_path, {"PREP_THINKING": "off"}, prep_thinking=True).prep_thinking is True
    env = tmp_path / "none.env"
    for argv, want in (([], None), (["--no-prep-thinking"], False), (["--prep-thinking"], True)):
        args = build_parser().parse_args(["job", "generate", "x", "--env-file", str(env), *argv])
        assert args.prep_thinking is want
    args = build_parser().parse_args(["job", "generate", "x", "--no-prep-thinking"])
    args.env_file = str(env)
    assert settings_from_args(args).prep_thinking is False


def test_prep_thinking_off_is_a_local_think_off_copy_and_the_api_ignores_it() -> None:
    on = build_prep_chat_provider(Settings(), use_api=False)
    assert isinstance(on, OllamaProvider) and on.reasoning_effort == ""  # default unchanged
    off = build_prep_chat_provider(Settings(prep_thinking=False), use_api=False)
    assert isinstance(off, OllamaProvider) and off.reasoning_effort == "none"
    api = build_prep_chat_provider(
        Settings(openai_api_key=KEY, prep_thinking=False, mode="mix"), use_api=True
    )
    assert isinstance(api, OpenAIChatProvider) and api.reasoning_effort == ""
    # live/analysis providers never read it
    assert build_chat_provider(Settings(prep_thinking=False)).reasoning_effort == ""


def test_prep_profile_api_without_a_key_is_a_plain_settings_error(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match=r"PREP_PROFILE=api needs OPENAI_API_KEY"):
        _load(tmp_path, {"PREP_PROFILE": "api"})
    with pytest.raises(SettingsError, match=r"PREP_PROFILE=api needs"):
        _load(tmp_path, {}, prep_profile="api")
    with pytest.raises(SettingsError, match=r"PREP_PROFILE='remote' must be 'local' or 'api'"):
        _load(tmp_path, {"PREP_PROFILE": "remote"})
    assert _load(tmp_path, {"PREP_PROFILE": "local"}).effective_prep_profile() is Profile.LOCAL


def test_cli_prep_profile_api_without_a_key_exits_1(tmp_path: Path, monkeypatch, capsys) -> None:
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "PREP_PROFILE", "PROFILE"):
        monkeypatch.delenv(var, raising=False)
    rc = main(
        ["job", "generate", "x", "--prep-profile", "api", "--workspace", str(tmp_path / "ws"),
         "--env-file", str(tmp_path / "none.env")],
        out=io.StringIO(),
    )  # fmt: skip
    assert rc == 1 and "PREP_PROFILE=api needs" in capsys.readouterr().err


# ── provider split ──────────────────────────────────────────────────────────────────────────


def test_local_runtime_with_api_prep_keeps_live_and_analysis_local(tmp_path: Path) -> None:
    s = _load(tmp_path, {"OPENAI_API_KEY": KEY, "PREP_PROFILE": "api"})
    live = build_chat_provider(s)  # what live / analyse / the matcher use
    assert isinstance(live, OllamaProvider) and live.name.startswith("ollama:")
    assert s.stt_provider_name().startswith("faster-whisper") and not s.data_leaves_machine()
    prep_api = build_prep_chat_provider(s, True)
    assert isinstance(prep_api, OpenAIChatProvider)
    assert prep_api.model_name == "gpt-4o-mini" and prep_api.name.startswith("openai-compatible")
    assert isinstance(build_prep_chat_provider(s, False), OllamaProvider)
    assert s.profile is Profile.LOCAL  # the copy for the api provider never touched the settings


def test_prep_chat_model_and_anthropic(tmp_path: Path) -> None:
    mix = {"SECOND_CHAIR_MODE": "mix"}  # W3b: a key alone never drafts in the cloud
    s = _load(
        tmp_path,
        {
            "OPENAI_API_KEY": KEY,
            "PREP_CHAT_MODEL": "llama3.1:8b",
            "OLLAMA_MODEL": "qwen3:14b",
            **mix,
        },
    )
    assert build_prep_chat_provider(s, True).model_name == "llama3.1:8b"
    assert build_prep_chat_provider(s, False).model_name == "qwen3:14b"  # local = OLLAMA_MODEL
    a = _load(tmp_path, {"ANTHROPIC_API_KEY": KEY, "PREP_CHAT_MODEL": "claude-x", **mix})
    chat = build_prep_chat_provider(a, True)
    assert isinstance(chat, AnthropicChatProvider) and chat.model_name == "claude-x"
    assert a.prep_api_provider_name() == "anthropic"
    with pytest.raises(ChatError, match="needs an API key"):  # G22: no "in the environment"
        build_prep_chat_provider(Settings(), True)
    with pytest.raises(ChatError, match="local-only mode"):  # a key in local mode: refused
        build_prep_chat_provider(Settings(openai_api_key=KEY), True)


def test_the_default_anthropic_model_is_claude_sonnet_5_5(tmp_path: Path) -> None:
    """#2048 F1: no ANTHROPIC_MODEL / PREP_CHAT_MODEL → claude-sonnet-5-5 (the id a real run
    worked with), for the runtime provider, prep and the picker's label alike."""
    a = _load(tmp_path, {"ANTHROPIC_API_KEY": KEY, "SECOND_CHAIR_MODE": "mix"})
    assert AnthropicChatProvider(a).model_name == "claude-sonnet-5-5"
    assert build_prep_chat_provider(a, True).model_name == "claude-sonnet-5-5"
    assert a.prep_api_model() == "claude-sonnet-5-5"
    example = (Path(__file__).resolve().parent.parent / "config" / ".env.example").read_text(
        encoding="utf-8"
    )
    assert "claude-sonnet-5-5" in example and "claude-sonnet-5\n" not in example


# ── the workspace app: per-run choice, tick enforcement ─────────────────────────────────────


class Recorder:
    """A stub provider that records every prompt; ``fail`` = unreachable (ChatError)."""

    def __init__(self, label: str, model: str, *replies: object, fail: bool = False) -> None:
        self.name = f"{label}:{model}"
        self.model_name = model
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.prompts: list[str] = []
        self.fail = fail

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        if self.fail:
            raise ChatError(f"{self.name} unreachable: connection refused")
        self.prompts.append(prompt)
        return SimpleNamespace(
            text=self.replies.pop(0), input_tokens=100, output_tokens=50, truncation_signals=()
        )


def keyed_settings(**kw) -> Settings:
    # W3b: the "Draft with" cloud choice exists in mix / cloud mode only (a key alone: none)
    return Settings(openai_api_key=KEY, prep_chat_model="big-model", **{"mode": "mix", **kw})


def make(root: Path, settings: Settings, local: Recorder, api: Recorder) -> TestClient:
    calls: list[bool] = []

    def factory(use_api: bool) -> Recorder:
        calls.append(use_api)
        return api if use_api else local

    app = create_workspace_app(settings, root, prep_chat_factory=factory, local_probe=lambda: True)
    client = TestClient(app, base_url=BASE)
    client.built = calls  # type: ignore[attr-defined]
    return client


def no_cv_in(prompts: list[str]) -> bool:
    return not any(line in p for p in prompts for line in CV_LINES)


def test_prep_view_shows_the_picker_only_with_a_key(tmp_path: Path) -> None:
    v = prep_view(Settings())
    assert v["api_available"] is False and v["api"] is None and v["default"] == "local"
    k = prep_view(keyed_settings(prep_profile=Profile.API))
    assert k["api_available"] and k["default"] == "api"
    assert k["api"] == {"provider": "openai-compatible", "model": "big-model"}
    local = DEFAULT_ANALYSER_MODEL  # follows OLLAMA_MODEL (#2381: qwen3-16k:14b)
    assert k["local"] == {"provider": "ollama", "model": local, "reachable": None}
    c = make(tmp_path / "ws", keyed_settings(), Recorder("ollama", "m"), Recorder("x", "y"))
    slug = new_job(c)
    for url in (f"/api/jobs/{slug}", "/api/workspace"):
        body = c.get(url).text
        assert KEY not in body and json.loads(body)["prep"]["api_available"] is True


def test_the_job_page_says_whether_the_local_model_answers(tmp_path: Path) -> None:
    """#2048 F2: with a key the job payload carries ``local.reachable`` (the probe, off the
    loop); without a key nothing is probed (no picker, no hint)."""
    asked: list[bool] = []

    def probe(answer: bool):
        def run() -> bool:
            asked.append(answer)
            return answer

        return run

    for i, (settings, answer, want) in enumerate(
        [
            (keyed_settings(), False, False),
            (keyed_settings(), True, True),
            (Settings(), False, None),
        ]
    ):
        app = create_workspace_app(settings, tmp_path / f"ws{i}", local_probe=probe(answer))
        c = TestClient(app, base_url=BASE)
        slug = new_job(c)
        assert c.get(f"/api/jobs/{slug}").json()["prep"]["local"]["reachable"] is want
    assert asked == [False, True]  # the keyless app never probed


def test_local_model_reachable_is_one_bounded_get_and_never_raises(monkeypatch) -> None:
    from recruiter_copilot import llm

    seen: list[tuple[str, float]] = []

    def fake(url: str, body=None, timeout: float = 10.0):  # noqa: ANN001
        seen.append((url, timeout))
        if "down" in url:
            raise OSError("connection refused")
        return {"models": []}

    monkeypatch.setattr(llm, "_ollama_json", fake)
    assert llm.local_model_reachable(Settings(ollama_base_url="http://up:11434/v1")) is True
    assert llm.local_model_reachable(Settings(ollama_base_url="http://down:11434/v1")) is False
    assert seen == [("http://up:11434/api/tags", 1.5), ("http://down:11434/api/tags", 1.5)]


def test_generate_on_the_api_records_provider_and_model_and_no_key(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    local = Recorder("ollama", "qwen3:14b")
    api = Recorder("openai-compatible", "big-model", good_reply())
    c = make(root, keyed_settings(), local, api)
    slug = new_job(c)
    r = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3, "draft_with": "api"})
    assert r.status_code == 200, r.text
    assert r.json()["egress"] == {
        "provider": "openai-compatible",
        "model": "big-model",
        "job_docs": True,
        "cv": False,
    }
    task = wait_task(c, r.json())
    assert task["state"] == "done", task
    assert api.prompts and OFFER.splitlines()[0] in api.prompts[0] and not local.prompts
    raw = (root / "jobs" / slug / prep.DRAFT_FILE).read_text(encoding="utf-8")
    stats = json.loads(raw)["stats"]
    assert stats["provider"] == "openai-compatible" and stats["model"] == "big-model"
    assert KEY not in raw


def test_api_run_with_the_tick_off_keeps_the_cv_on_the_local_model(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    local = Recorder("ollama", "qwen3:14b", _cv_reply())
    api = Recorder("openai-compatible", "big-model", good_reply())
    c = make(root, keyed_settings(), local, api)
    slug = new_job(c)
    r = prepare(c, slug, draft_with="api")  # send_candidate_docs left out → false
    assert r.status_code == 200, r.text
    assert r.json()["task"]["egress"]["job_docs"] is True
    assert r.json()["task"]["egress"]["cv"] is False
    task = wait_task(c, r.json()["task"])
    assert task["parts"]["job"]["state"] == "done" and task["parts"]["cv"]["state"] == "done"
    assert len(api.prompts) == 1 and no_cv_in(api.prompts)  # the CV never reached the API stub
    assert len(local.prompts) == 1 and CV_LINES[1] in local.prompts[0]
    view = c.get(f"/api/interviews/{slug}/{r.json()['name']}/prepare").json()
    assert view["stats"]["job"]["provider"] == "openai-compatible"
    cv_stats = view["stats"]["cv"]
    assert cv_stats["provider"] == "ollama" and cv_stats["model"] == "qwen3:14b"
    folder = root / "jobs" / slug / "interviews" / r.json()["name"]
    assert KEY not in (folder / prep.CV_DRAFT_FILE).read_text(encoding="utf-8")


def test_api_run_with_the_tick_on_sends_both_to_the_api(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b")
    api = Recorder("openai-compatible", "big-model", good_reply(), _cv_reply())
    c = make(tmp_path / "ws", keyed_settings(), local, api)
    slug = new_job(c)
    r = prepare(c, slug, draft_with="api", send_candidate_docs=True)
    assert r.json()["task"]["egress"] == {
        "provider": "openai-compatible",
        "model": "big-model",
        "job_docs": True,
        "cv": True,
    }
    task = wait_task(c, r.json()["task"])
    assert task["state"] == "done", task
    assert len(api.prompts) == 2 and CV_LINES[1] in api.prompts[1] and not local.prompts
    assert c.built == [True]  # type: ignore[attr-defined] — one api provider, built once


def test_tick_on_a_local_run_sends_nothing(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b", good_reply(), _cv_reply())
    api = Recorder("openai-compatible", "big-model")
    c = make(tmp_path / "ws", keyed_settings(), local, api)
    slug = new_job(c)
    r = prepare(c, slug, draft_with="local", send_candidate_docs=True)
    assert r.json()["task"]["egress"] == {}
    assert wait_task(c, r.json()["task"])["state"] == "done"
    assert not api.prompts and len(local.prompts) == 2


def test_tailor_follows_the_tick(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b", cv_reply_unlinked())
    api = Recorder("openai-compatible", "big-model", cv_reply_unlinked())
    c = make(tmp_path / "ws", keyed_settings(), local, api)
    slug = new_job(c)
    name = prepare(c, slug, generate=False).json()["name"]
    url = f"/api/interviews/{slug}/{name}/tailor"
    # a bank-less interview: tailoring needs no job questions
    off = c.post(url, json={"n": 3, "draft_with": "api"}).json()
    assert off["egress"] == {}
    assert wait_task(c, off)["state"] == "done"
    assert not api.prompts and CV_LINES[1] in local.prompts[0]
    on = c.post(url, json={"n": 3, "draft_with": "api", "send_candidate_docs": True}).json()
    assert on["egress"]["cv"] is True and on["egress"]["job_docs"] is False
    assert wait_task(c, on)["state"] == "done"
    assert len(api.prompts) == 1 and CV_LINES[1] in api.prompts[0]


def test_forced_local_cv_part_fails_naming_both_options(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b", fail=True)
    api = Recorder("openai-compatible", "big-model", good_reply())
    c = make(tmp_path / "ws", keyed_settings(), local, api)
    slug = new_job(c)
    r = prepare(c, slug, draft_with="api")
    task = wait_task(c, r.json()["task"])
    assert task["parts"]["job"]["state"] == "done"  # the job part still landed
    cv = task["parts"]["cv"]
    assert cv["state"] == "error"
    assert "local model is unreachable" in cv["error"]
    assert "tick 'Send the candidate's CV to openai-compatible'" in cv["error"]
    assert len(api.prompts) == 1 and no_cv_in(api.prompts)  # never a silent switch to sending
    pl = c.get(f"/api/tasks/{task['id']}", headers={"X-UI-Lang": "pl"}).json()["parts"]["cv"]
    assert "model lokalny jest niedostępny" in pl["message"] and "{" not in pl["message"]


def test_api_without_a_key_and_bad_fields_are_refused(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b")
    api = Recorder("openai-compatible", "big-model")
    c = make(tmp_path / "ws", Settings(), local, api)  # no key
    slug = new_job(c)
    pl = {"X-UI-Lang": "pl"}
    r = c.post(f"/api/jobs/{slug}/generate", json={"draft_with": "api"}, headers=pl)
    assert r.status_code == 422 and "OPENAI_API_KEY" in r.json()["error"]
    assert r.json()["message"].startswith("szkic przez API wymaga")
    r = prepare(c, slug, draft_with="api", send_candidate_docs=True)
    base = tmp_path / "ws" / "jobs" / slug / "interviews"
    assert r.status_code == 422 and not (base.is_dir() and any(base.iterdir()))  # nothing created
    assert c.post(f"/api/jobs/{slug}/generate", json={"draft_with": "cloud"}).status_code == 422
    bad = c.post(f"/api/jobs/{slug}/generate", json={"send_candidate_docs": "yes"})
    assert bad.status_code == 422
    assert not api.prompts and not local.prompts and c.built == []  # type: ignore[attr-defined]


def test_default_draft_with_follows_the_prep_profile(tmp_path: Path) -> None:
    local = Recorder("ollama", "qwen3:14b", _cv_reply())
    api = Recorder("openai-compatible", "big-model", good_reply())
    c = make(tmp_path / "ws", keyed_settings(prep_profile=Profile.API), local, api)
    slug = new_job(c)
    r = prepare(c, slug)  # no draft_with: PREP_PROFILE=api; no tick: the CV stays local
    assert r.json()["task"]["egress"]["job_docs"] is True and not r.json()["task"]["egress"]["cv"]
    wait_task(c, r.json()["task"])
    assert len(api.prompts) == 1 and no_cv_in(api.prompts) and len(local.prompts) == 1


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────


def test_cli_tailor_on_an_api_prep_profile_keeps_the_cv_local_without_the_flag(
    tmp_path: Path, monkeypatch
) -> None:
    from recruiter_copilot import workspace as ws

    root, env = tmp_path / "ws", tmp_path / "none.env"
    job = ws.create_job(root, "Backend Developer")
    ws.add_offer_docs(job, pasted_text=OFFER)
    cv = tmp_path / "cv.md"
    cv.write_text(CV, encoding="utf-8")
    bundle = ws.create_interview(job, "Synthetic Candidate", "2026-12-10", cv)
    used: list[bool] = []

    def fake(settings, use_api):  # noqa: ANN001
        used.append(use_api)
        return Recorder("openai-compatible" if use_api else "ollama", "m", cv_reply_unlinked())

    monkeypatch.setattr("recruiter_copilot.llm.build_prep_chat_provider", fake)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    base = ["interview", "tailor", str(bundle), "--prep-profile", "api", "--env-file", str(env)]
    out = io.StringIO()
    assert main(base, out=out) == 0 and used == [False]
    assert "the CV stays on this machine" in out.getvalue()
    out = io.StringIO()
    assert main([*base, "--send-candidate-docs"], out=out) == 0 and used == [False, True]
    text = out.getvalue()
    sent = text.index("!! interview prep: the CV (with the job's requirement list) WILL be sent")
    assert sent < text.index("drafting CV-tailored")
    assert KEY not in text


@pytest.mark.parametrize(
    ("profile", "prep_profile", "cv", "send", "use_api", "expected"),
    [
        # prep follows PROFILE=api: the job documents go, never "transcript and candidate docs"
        ("api", None, False, False, True, "!! interview prep: the job documents WILL be sent to "),
        ("api", None, True, True, True, "!! interview prep: the CV (with the job's requirement "),
        ("api", None, True, False, False, "interview prep: the CV stays on this machine — "),
        # the cockpit on api, prep on local: nothing leaves for prep
        ("api", "local", False, False, False, "interview prep: drafting on this machine ("),
        ("api", "local", True, True, False, "interview prep: drafting on this machine ("),
        # the cockpit local, prep on api
        ("local", "api", False, False, True, "!! interview prep: the job documents WILL be sent "),
        ("local", "api", True, False, False, "interview prep: the CV stays on this machine — "),
        ("local", None, True, True, False, "interview prep: drafting on this machine ("),
    ],
)
def test_cli_prep_lines_say_exactly_what_each_run_sends(  # noqa: PLR0913
    profile: str,
    prep_profile: str | None,
    cv: bool,
    send: bool,
    use_api: bool,
    expected: str,
) -> None:
    """#2048 F2: the CLI's prep line per combination — never the cockpit's SI1 claim that "the
    transcript and candidate documents" leave for a prep-only run."""
    from recruiter_copilot.cli import prep_run_line

    s = Settings(
        profile=Profile(profile),
        prep_profile=Profile(prep_profile) if prep_profile else None,
        openai_api_key=KEY,
    )
    got_api, line = prep_run_line(s, cv=cv, send_docs=send)
    assert got_api is use_api and line.startswith(expected), line
    assert "transcript" not in line and "candidate documents" not in line and KEY not in line
    if use_api:
        assert "openai-compatible" in line and "everything else stays on this machine" in line
    else:
        assert "nothing leaves it" in line


def test_polish_forms_of_the_new_messages() -> None:
    for m in (
        "draft_with must be 'local' or 'api'",
        "send_candidate_docs must be true or false",
    ):
        assert ui_i18n.known(m) and ui_i18n.localize(m, "pl") != m

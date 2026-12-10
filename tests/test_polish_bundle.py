"""W1 (2026-12-09) polish bundle: G28 ``job generate --kind-ratio``, G42 housekeeping env vars.

Stub chat only — no model, no GPU; every workspace is a ``tmp_path``; every offer is synthetic.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from test_prep import OFFER, StubChat
from test_question_kinds import _reply

from recruiter_copilot import prep
from recruiter_copilot import workspace as ws
from recruiter_copilot.cli import main
from recruiter_copilot.config import (
    DEFAULT_ABANDONED_AFTER_DAYS,
    DEFAULT_ABANDONED_MAX_LINES,
    SettingsError,
    load_settings,
)
from recruiter_copilot.models import Session, load_json


def _run(*argv: str, root: Path, env_file: Path) -> tuple[int, str]:
    out = io.StringIO()
    rc = main([*argv, "--workspace", str(root), "--env-file", str(env_file)], out=out)
    return rc, out.getvalue()


def _en_job(tmp_path: Path) -> tuple[Path, Path, Path]:
    root, env = tmp_path / "ws", tmp_path / "no.env"
    offer = tmp_path / "offer.txt"
    offer.write_text(OFFER, encoding="utf-8")
    rc, _ = _run(
        "job", "new", "Backend Developer", "--paste-file", str(offer), root=root, env_file=env
    )
    assert rc == 0
    return root, env, root / "jobs" / "backend-developer"


# ── G28: job generate --kind-ratio ──────────────────────────────────────────────────────────


def test_generate_kind_ratio_lands_in_the_draft_as_the_web_path_stores_it(
    tmp_path: Path, monkeypatch
) -> None:
    root, env, job = _en_job(tmp_path)
    mix = {"experience": 50, "technical": 20, "knowledge": 20, "behavioural": 10}
    counts = prep.kind_counts(mix, 8)
    kinds = [k for k, n in counts.items() for _ in range(n)]
    chat = StubChat(_reply(kinds))
    monkeypatch.setattr("recruiter_copilot.llm.build_chat_provider", lambda settings: chat)
    rc, text = _run(
        "job",
        "generate",
        "backend-developer",
        "--kind-ratio",
        "experience=50, technical=20,knowledge=20,Behavioural=10",
        root=root,
        env_file=env,
    )
    assert rc == 0 and "PENDING draft" in text
    on_disk = json.loads((job / prep.DRAFT_FILE).read_text(encoding="utf-8"))
    assert on_disk["kind_ratio"] == mix and on_disk["kind_counts"] == counts
    assert list(on_disk["kind_ratio"]) == list(mix)  # QUESTION_KINDS order, as the web stores it


def test_generate_without_the_flag_keeps_the_default_mix(tmp_path: Path, monkeypatch) -> None:
    root, env, job = _en_job(tmp_path)
    counts = prep.kind_counts(prep.DEFAULT_KIND_RATIO, 8)
    kinds = [k for k, n in counts.items() for _ in range(n)]
    monkeypatch.setattr(
        "recruiter_copilot.llm.build_chat_provider", lambda settings: StubChat(_reply(kinds))
    )
    assert _run("job", "generate", "backend-developer", root=root, env_file=env)[0] == 0
    on_disk = json.loads((job / prep.DRAFT_FILE).read_text(encoding="utf-8"))
    assert on_disk["kind_ratio"] == prep.DEFAULT_KIND_RATIO


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("experience=50,technical=20,knowledge=20,behavioural=20", "must add up to 100, got 110"),
        ("experience=50,technical=50", "must give a share for each of"),
        ("experience=50,technical=20,knowledge=20,behavioural=10,extra=0", "must give a share"),
        ("experience=101,technical=-1,knowledge=0,behavioural=0", "whole number from 0 to 100"),
        ("40,25,20,15", "use KIND=PERCENT pairs"),
        ("experience=4.5,technical=25,knowledge=20,behavioural=15", "use KIND=PERCENT pairs"),
        ("experience=40,experience=40,knowledge=20", "each type once"),
        ("", "use KIND=PERCENT pairs"),
    ],
)
def test_generate_refuses_a_bad_ratio_before_any_model_call(
    tmp_path: Path, monkeypatch, capsys, spec: str, message: str
) -> None:
    root, env, job = _en_job(tmp_path)

    def no_model(settings):
        raise AssertionError("the model must not be reached with a bad --kind-ratio")

    monkeypatch.setattr("recruiter_copilot.llm.build_chat_provider", no_model)
    rc, _ = _run(
        "job", "generate", "backend-developer", "--kind-ratio", spec, root=root, env_file=env
    )
    err = capsys.readouterr().err
    assert rc != 0 and err.startswith("error: --kind-ratio") and message in err
    assert not (job / prep.DRAFT_FILE).exists()


def test_interview_tailor_has_no_kind_ratio_flag() -> None:
    """The per-interview draft (``interview tailor --n``) is the CV-tailored set; the web side gives
    it no type mix (its questions are all ``cv_tailored``), so the CLI does not either."""
    with pytest.raises(SystemExit):
        main(["interview", "tailor", "x", "--kind-ratio", "experience=100"], out=io.StringIO())


# ── G42: ABANDONED_MAX_LINES / ABANDONED_AFTER_DAYS ─────────────────────────────────────────


def test_abandoned_env_defaults_and_overrides(tmp_path: Path) -> None:
    s = load_settings(env_file=tmp_path / "none", environ={}, config_dir=tmp_path)
    assert (s.abandoned_max_lines, s.abandoned_after_days) == (
        DEFAULT_ABANDONED_MAX_LINES,
        DEFAULT_ABANDONED_AFTER_DAYS,
    )
    env = {"ABANDONED_MAX_LINES": "12", "ABANDONED_AFTER_DAYS": "7"}
    s = load_settings(env_file=tmp_path / "none", environ=env, config_dir=tmp_path)
    assert (s.abandoned_max_lines, s.abandoned_after_days) == (12, 7)
    assert s.sources["abandoned_max_lines"] == "env"
    with pytest.raises(SettingsError):
        load_settings(
            env_file=tmp_path / "none",
            environ={"ABANDONED_AFTER_DAYS": "-1"},
            config_dir=tmp_path,
        )


def test_abandoned_precedence_cli_beats_env_beats_env_file_beats_default(tmp_path: Path) -> None:
    # (not Settings-page fields: the settings.json layer does not carry them, so it is not tested)
    env_file = tmp_path / "x.env"
    env_file.write_text("ABANDONED_MAX_LINES=3\nABANDONED_AFTER_DAYS=2\n", encoding="utf-8")
    s = load_settings(env_file=env_file, environ={}, config_dir=tmp_path)
    assert (s.abandoned_max_lines, s.abandoned_after_days) == (3, 2)
    assert s.sources["abandoned_max_lines"] == "env_file"
    s = load_settings(
        env_file=env_file,
        environ={"ABANDONED_MAX_LINES": "20"},
        config_dir=tmp_path,
        overrides={"abandoned_after_days": 30},
    )
    assert (s.abandoned_max_lines, s.abandoned_after_days) == (20, 30)


# ── G39: interview rename on the CLI (the route's own workspace function) ───────────────────


def _interview(root: Path, env: Path, candidate: str, day: str = "2026-12-03") -> str:
    rc, text = _run(
        "interview", "new", "backend-developer", "--candidate", candidate, "--date", day,
        root=root, env_file=env,
    )  # fmt: skip
    assert rc == 0, text
    return f"{day}_{ws.slugify(candidate)}"


def test_cli_rename_uses_the_one_workspace_function_the_route_uses(
    tmp_path: Path, monkeypatch
) -> None:
    root, env, job = _en_job(tmp_path)
    old = _interview(root, env, "Ann Example")
    calls: list[tuple[Path, str]] = []
    real = ws.rename_interview

    def spy(folder: Path, candidate: str) -> Path:
        calls.append((folder, candidate))
        return real(folder, candidate)

    monkeypatch.setattr(ws, "rename_interview", spy)
    rc, text = _run(
        "interview", "rename", "backend-developer", old, "--candidate", "Anna Sample",
        root=root, env_file=env,
    )  # fmt: skip
    assert rc == 0 and "→ 2026-12-03_anna-sample" in text
    assert calls == [(job / "interviews" / old, "Anna Sample")]
    new = job / "interviews" / "2026-12-03_anna-sample"
    assert new.is_dir() and not (job / "interviews" / old).exists()
    assert load_json(Session, new / "session.json").candidate.display_name == "Anna Sample"


def test_cli_rename_refusals_leave_the_folder_alone(tmp_path: Path, capsys) -> None:
    from recruiter_copilot import session_lock

    root, env, job = _en_job(tmp_path)
    ann = _interview(root, env, "Ann Example")
    bob = _interview(root, env, "Bob Example")
    before = (job / "interviews" / bob / "session.json").read_bytes()

    def rename(name: str, candidate: str) -> tuple[int, str]:
        rc, _ = _run(
            "interview", "rename", "backend-developer", name, "--candidate", candidate,
            root=root, env_file=env,
        )  # fmt: skip
        return rc, capsys.readouterr().err

    rc, err = rename(bob, "Ann  Example")  # taken
    assert rc != 0 and "already exists" in err
    session_lock.acquire(job / "interviews" / bob)  # a live cockpit (this process)
    try:
        rc, err = rename(bob, "Bob Other")
        assert rc != 0 and "being served" in err and err.strip().endswith("then rename")
    finally:
        session_lock.release(job / "interviews" / bob)
    assert rename(bob, "   ")[0] != 0  # no name
    assert rename("../../x", "Bob Other")[0] != 0  # a folder name, never a path
    assert rename("2026-01-01_nobody", "Bob Other")[0] != 0  # not an interview
    assert (job / "interviews" / bob / "session.json").read_bytes() == before
    assert (job / "interviews" / ann).is_dir()


# ── G40: the route refuses while a task runs for that interview ─────────────────────────────


def test_rename_is_refused_409_localised_while_a_task_runs_for_the_interview(
    tmp_path: Path,
) -> None:
    import threading

    from test_navigation import folder_of, new_interview
    from test_prep import _cv_reply, good_reply
    from test_workspace_app import Chats, _accepted_job, make_client, wait_task

    from recruiter_copilot import ui_i18n

    gate = threading.Event()

    class SlowChat(StubChat):
        def complete(self, prompt, system=None, max_tokens=None):
            gate.wait(5)
            return super().complete(prompt, system, max_tokens)

    root = tmp_path / "ws"
    c = make_client(root, Chats(StubChat(good_reply()), SlowChat(_cv_reply())))
    slug = _accepted_job(c)
    name = new_interview(c, slug, "Dee Example", "2026-12-03", consent=False)
    folder = folder_of(root, slug, name)
    (folder / "docs").mkdir(exist_ok=True)
    (folder / "docs" / "cv.txt").write_text("Synthetic CV — 5 years of Python.", encoding="utf-8")
    before = (folder / "session.json").read_bytes()
    try:
        task = c.post(f"/api/interviews/{slug}/{name}/tailor", json={"n": 3}).json()
        assert c.get(f"/api/tasks/{task['id']}").json()["state"] == "running"
        r = c.post(
            f"/api/interviews/{slug}/{name}/rename",
            json={"candidate": "Dee Other"},
            headers={"X-UI-Lang": "pl"},
        )
        assert r.status_code == 409, r.text
        body = r.json()
        assert (
            body["error"].startswith("the model is busy with a ")
            and f"{slug}/{name}" in body["error"]
        )
        assert body["message"] != body["error"] and "model jest zajęty" in body["message"]
        assert ui_i18n.localize(body["error"], "pl") == body["message"]
        assert folder.is_dir() and (folder / "session.json").read_bytes() == before
        assert not folder_of(root, slug, "2026-12-03_dee-other").exists()
    finally:
        gate.set()
    assert wait_task(c, task)["state"] == "done"
    ok = c.post(f"/api/interviews/{slug}/{name}/rename", json={"candidate": "Dee Other"})
    assert ok.status_code == 200 and ok.json()["name"] == "2026-12-03_dee-other"  # task over


# ── G43: a hand-started home on a root with a LIVE home is refused ──────────────────────────


def _stub_serve(monkeypatch) -> list[str]:
    started: list[str] = []
    monkeypatch.setattr(
        "recruiter_copilot.workspace_app.serve_workspace", lambda settings: started.append("home")
    )
    monkeypatch.setattr("recruiter_copilot.server.serve", lambda *a, **k: started.append("cockpit"))
    return started


def test_serve_home_refuses_when_the_run_file_names_a_live_home(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from recruiter_copilot import procs

    root, env = tmp_path / "ws", tmp_path / "no.env"
    assert _run("workspace", "init", root=root, env_file=env)[0] == 0
    procs.write_home_run_file(root, 8765, pid=os.getpid())  # alive: this very process
    seen: list[tuple] = []
    monkeypatch.setattr(
        procs, "home_answers", lambda url, r, pid, *a: seen.append((url, pid)) or True
    )
    started = _stub_serve(monkeypatch)
    rc, text = _run("serve", root=root, env_file=env)
    err = capsys.readouterr().err
    assert rc != 0 and started == [] and "workspace home" not in text
    assert err.count("\n") == 1 and "http://127.0.0.1:8765/" in err and "already running" in err
    assert seen == [("http://127.0.0.1:8765/", os.getpid())]
    assert procs.read_home_run_file(root)["pid"] == os.getpid()  # the live file is left alone


@pytest.mark.parametrize("why", ["dead pid", "does not answer", "unreadable file"])
def test_serve_home_still_starts_on_a_stale_run_file(
    tmp_path: Path, monkeypatch, capsys, why: str
) -> None:
    from recruiter_copilot import procs

    root, env = tmp_path / "ws", tmp_path / "no.env"
    assert _run("workspace", "init", root=root, env_file=env)[0] == 0
    if why == "unreadable file":
        (root / procs.HOME_RUN_FILE).write_text("{not json", encoding="utf-8")
    else:
        procs.write_home_run_file(root, 8765, pid=999_999_999 if why == "dead pid" else os.getpid())
    monkeypatch.setattr(procs, "home_answers", lambda *a: False)
    started = _stub_serve(monkeypatch)
    rc, text = _run("serve", root=root, env_file=env)
    assert rc == 0 and started == ["home"] and "workspace home for" in text
    assert "already running" not in capsys.readouterr().err


def test_serve_cockpit_mode_ignores_the_home_run_file(tmp_path: Path, monkeypatch, capsys) -> None:
    from test_cli import _make_session_dir

    from recruiter_copilot import procs

    root, env = tmp_path / "ws", tmp_path / "no.env"
    assert _run("workspace", "init", root=root, env_file=env)[0] == 0
    procs.write_home_run_file(root, 8765, pid=os.getpid())
    monkeypatch.setattr(procs, "home_answers", lambda *a: True)
    started = _stub_serve(monkeypatch)
    folder = _make_session_dir(tmp_path)
    rc, _ = _run("serve", str(folder), root=root, env_file=env)
    assert rc == 0 and started == ["cockpit"]
    assert "already running" not in capsys.readouterr().err


# ── W7 plumbing (#2378) ─────────────────────────────────────────────────────────────────────


def test_analyse_passes_the_anchor_lookback_setting_to_the_analysis(
    tmp_path: Path, monkeypatch
) -> None:
    from test_cli import _saved_transcript_session, _StubChat

    from recruiter_copilot import analysis, llm

    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: _StubChat())
    seen: list[float] = []
    real = analysis.analyse

    def spy(*args, **kwargs):
        seen.append(kwargs["anchor_lookback_s"])
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "analyse", spy)
    folder = _saved_transcript_session(tmp_path)
    for env, want in ((None, 120.0), ("33", 33.0)):
        if env is None:
            monkeypatch.delenv("ANSWER_ANCHOR_LOOKBACK_SECONDS", raising=False)
        else:
            monkeypatch.setenv("ANSWER_ANCHOR_LOOKBACK_SECONDS", env)
        out = io.StringIO()
        assert main(["analyse", str(folder), "--env-file", str(tmp_path / "none")], out=out) == 0
        assert seen[-1] == want
    assert len(seen) == 2


def test_a_prep_re_edit_keeps_the_asked_marks_and_the_anchor(tmp_path: Path) -> None:
    from test_prep import good_reply
    from test_prepare_one_pass import _editor
    from test_workspace_app import Chats, _accepted_job, make_client

    from recruiter_copilot.models import QuestionState, save_json

    root = tmp_path / "ws"
    c = make_client(root, Chats(StubChat(good_reply())))
    slug = _accepted_job(c)
    r = c.post(
        f"/api/jobs/{slug}/interviews", json={"candidate": "Ann Example", "date": "2026-12-03"}
    )
    name = r.json()["name"]
    path = root / "jobs" / slug / "interviews" / name / "session.json"
    session = load_json(Session, path)
    q = session.questions[0]
    q.state, q.asked_at, q.notes = QuestionState.ASKED, 40.0, "kept"
    q.asked_marks, q.asked_anchor_at = [31.5, 40.0], 29.0
    save_json(session, path)
    view = c.get(f"/api/interviews/{slug}/{name}/prepare").json()
    body = _editor(view)
    body["questions"][0]["text"]["en"] = "Reworded in the re-edit."
    ok = c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=body)
    assert ok.status_code == 200, ok.text
    after = load_json(Session, path).questions[0]
    assert after.text["en"] == "Reworded in the re-edit."
    assert (after.state, after.asked_at, after.notes) == (QuestionState.ASKED, 40.0, "kept")
    assert after.asked_marks == [31.5, 40.0] and after.asked_anchor_at == 29.0


def test_fresh_question_resets_the_asked_marks_and_the_anchor() -> None:
    from recruiter_copilot.models import Question, QuestionState

    q = Question(id="q1", text={"en": "Tell me."})
    q.state, q.asked_at, q.notes = QuestionState.ASKED, 40.0, "n"
    q.asked_marks, q.asked_anchor_at = [31.5, 40.0], 29.0
    fresh = ws.fresh_question(q)
    assert fresh.state == QuestionState.PENDING and fresh.asked_at is None and fresh.notes == ""
    assert fresh.asked_marks == [] and fresh.asked_anchor_at is None
    assert q.asked_marks == [31.5, 40.0] and q.asked_anchor_at == 29.0  # the original is untouched

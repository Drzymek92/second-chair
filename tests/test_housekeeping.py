"""W6b (#2382 + #2380): running cockpits (list + Stop), abandoned interviews (classification +
user-confirmed delete through the purge, refused under ``.serve.lock``) and the consent "who
informed" default from Settings — through FastAPI's TestClient over synthetic ``tmp_path``
workspaces. Cockpit children are fakes (no real ``serve``); nothing here starts a process.
"""

from __future__ import annotations

import json
import signal
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recruiter_copilot import live, session_lock, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.config import Settings, SettingsError
from recruiter_copilot.models import Consent, load_json, save_json
from recruiter_copilot.models import Session as SessionModel
from recruiter_copilot.workspace_app import CockpitChildren, create_workspace_app

BASE = "http://127.0.0.1:8765"
TODAY = date(2026, 12, 8)


def lines(n: int) -> dict:
    return {
        "lines": [
            {"speaker": "interviewer", "t_start": float(i), "t_end": i + 0.5, "text": f"line {i}"}
            for i in range(n)
        ]
    }


def with_transcript(folder: Path, n: int) -> Path:
    (folder / "transcript.json").write_text(json.dumps(lines(n)), encoding="utf-8")
    return folder


def consent(folder: Path, by: str = "Recruiter A") -> None:
    session = load_json(SessionModel, folder / "session.json")
    session.consent = Consent(by, "2026-12-01T10:00:00+00:00", "verbal", True)
    save_json(session, folder / "session.json")


def abandoned(folder: Path, live_: bool = False, today: date = TODAY, **kw) -> bool:
    return ws.is_abandoned(
        folder,
        live=live_,
        today=today,
        max_lines=kw.get("max_lines", 5),
        after_days=kw.get("after_days", 1),
    )


# ── the classification (pure; synthetic bundles) ────────────────────────────────────────────


def test_abandoned_none_few_many_lines(tmp_path: Path) -> None:
    job = ws.create_job(tmp_path, "Data Engineer")
    none = ws.create_interview(job, "Ann None", "2026-12-01")
    few = with_transcript(ws.create_interview(job, "Bo Few", "2026-12-01"), 3)
    edge = with_transcript(ws.create_interview(job, "Cy Edge", "2026-12-01"), 5)
    many = with_transcript(ws.create_interview(job, "Di Many", "2026-12-01"), 12)
    assert [ws.transcript_lines(f) for f in (none, few, edge, many)] == [0, 3, 5, 12]
    assert [abandoned(f) for f in (none, few, edge, many)] == [True, True, False, False]
    # N is the setting: 0 → nothing is ever abandoned; 13 → even the 12-line one
    assert not any(abandoned(f, max_lines=0) for f in (none, few, edge, many))
    assert abandoned(many, max_lines=13)


def test_live_capture_report_or_unreadable_transcript_is_never_abandoned(tmp_path: Path) -> None:
    job = ws.create_job(tmp_path, "Data Engineer")
    served = ws.create_interview(job, "Ann Live", "2026-12-01")
    assert abandoned(served) and not abandoned(served, live_=True)  # a live cockpit / lock
    audio = ws.create_interview(job, "Bo Audio", "2026-12-01")
    (audio / ws.KEPT_AUDIO_DIR).mkdir()
    (audio / ws.KEPT_AUDIO_DIR / "candidate_20261201T100000Z.wav").write_bytes(b"RIFF")
    assert ws.has_kept_audio(audio) and not abandoned(audio)  # a live capture was kept
    assert ws.KEPT_AUDIO_DIR == live.KEPT_AUDIO_DIR  # one folder name
    report = ws.create_interview(job, "Cy Report", "2026-12-01")
    (report / "report_20261201_100000.md").write_text("synthetic", encoding="utf-8")
    assert not abandoned(report)
    broken = ws.create_interview(job, "Di Broken", "2026-12-01")
    (broken / "transcript.json").write_text("{not json", encoding="utf-8")
    assert ws.transcript_lines(broken) is None and not abandoned(broken)
    txt = ws.create_interview(job, "Ed Text", "2026-12-01")
    (txt / "transcript.txt").write_text("a\n\nb\n", encoding="utf-8")
    assert ws.transcript_lines(txt) == 2 and abandoned(txt)


def test_an_interview_for_today_or_later_is_prepared_not_abandoned(tmp_path: Path) -> None:
    job = ws.create_job(tmp_path, "Data Engineer")
    past = ws.create_interview(job, "Ann Past", "2026-12-07")
    today = ws.create_interview(job, "Bo Today", "2026-12-08")
    later = ws.create_interview(job, "Cy Later", "2026-12-20")
    assert [abandoned(f) for f in (past, today, later)] == [True, False, False]
    assert not abandoned(past, after_days=2) and abandoned(today, after_days=0)
    assert ws.interview_day(past) == date(2026, 12, 7)


def test_the_thresholds_are_settings_and_validated() -> None:
    s = Settings()
    assert (s.abandoned_max_lines, s.abandoned_after_days) == (5, 1)
    with pytest.raises(SettingsError):
        Settings(abandoned_max_lines=-1).validate()
    Settings(abandoned_max_lines=0, abandoned_after_days=0).validate()


# ── the API: rows, cockpits, delete ─────────────────────────────────────────────────────────


class FakeProc:
    n = 0

    def __init__(self, cmd: list[str]) -> None:
        FakeProc.n += 1
        self.cmd, self.pid, self.signals, self.code = cmd, 500000 + FakeProc.n, [], None

    def poll(self):
        return self.code

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)
        self.code = 0  # the child exits on its ONE SIGINT (and frees its GPU memory)

    def wait(self, timeout=None):
        return self.code

    def terminate(self) -> None:  # pragma: no cover
        raise AssertionError("terminate after one SIGINT")


def make(root: Path, settings: Settings | None = None) -> tuple[TestClient, list[FakeProc]]:
    procs_: list[FakeProc] = []
    listening: set[int] = set()

    def popen(cmd):
        procs_.append(FakeProc(cmd))
        listening.add(int(cmd[cmd.index("--port") + 1]))
        return procs_[-1]

    s = settings or Settings()
    kids = CockpitChildren(s, popen=popen, port_free=lambda p: p not in listening, own_port=8765)
    app = create_workspace_app(s, root, children=kids, today=lambda: TODAY)
    return TestClient(app, base_url=BASE), procs_


@pytest.fixture
def ws_root(tmp_path: Path) -> dict:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    gone = ws.create_interview(job, "Ann Gone", "2026-12-01")  # nothing: abandoned
    few = with_transcript(ws.create_interview(job, "Bo Few", "2026-12-02"), 2)  # abandoned
    done = with_transcript(ws.create_interview(job, "Cy Done", "2026-12-03"), 30)
    soon = ws.create_interview(job, "Di Soon", "2026-12-09")  # tomorrow: prepared
    for f in (gone, few, done, soon):
        consent(f)
    return {"root": root, "job": job.name, "gone": gone, "few": few, "done": done, "soon": soon}


def test_rows_carry_abandoned_lines_and_file_count(ws_root: dict) -> None:
    client, _ = make(ws_root["root"])
    body = client.get("/api/workspace/interviews").json()
    rows = {r["name"]: r for r in body["interviews"]}
    assert body["abandoned_rule"] == {"max_lines": 5, "after_days": 1}
    flags = {r["candidate"]: r["abandoned"] for r in body["interviews"]}
    assert flags == {"Ann Gone": True, "Bo Few": True, "Cy Done": False, "Di Soon": False}
    few = rows[ws_root["few"].name]
    assert few["transcript_lines"] == 2
    assert few["files"] == ws.folder_file_count(ws_root["few"]) >= 2
    # the threshold is the setting
    strict, _ = make(ws_root["root"], Settings(abandoned_max_lines=1))
    flags = {
        r["candidate"]: r["abandoned"]
        for r in strict.get("/api/workspace/interviews").json()["interviews"]
    }
    assert flags["Ann Gone"] and not flags["Bo Few"]
    # the Candidates page groups the same rows (the flag rides along, nothing else changes)
    assert client.get("/api/workspace/candidates").status_code == 200


def test_running_cockpits_are_listed_and_stop_with_one_sigint(ws_root: dict) -> None:
    client, procs_ = make(ws_root["root"])
    job, gone, done = ws_root["job"], ws_root["gone"].name, ws_root["done"].name
    assert client.get("/api/workspace/cockpits").json() == {"cockpits": []}
    for name in (gone, done):
        assert client.post(f"/api/interviews/{job}/{name}/cockpit").status_code == 200
    listed = client.get("/api/workspace/cockpits").json()["cockpits"]
    assert [(c["candidate"], c["port"]) for c in listed] == [("Ann Gone", 8766), ("Cy Done", 8767)]
    first = listed[0]
    assert first["url"] == "http://127.0.0.1:8766/" and first["pid"] == procs_[0].pid
    assert first["job"] == job and first["job_title"] == "Data Engineer"
    assert first["name"] == gone and first["date"] == "2026-12-01" and first["started_at"]
    # a running cockpit's interview is never offered for deletion, whatever its transcript
    body = client.get("/api/workspace/interviews").json()
    assert len(body["cockpits"]) == 2
    assert {r["candidate"]: r["abandoned"] for r in body["interviews"]}["Ann Gone"] is False
    # Stop: ONE SIGINT, the child exits, the list and the badge count drop
    r = client.post(f"/api/interviews/{job}/{gone}/cockpit/stop")
    assert r.status_code == 200 and r.json()["exit_code"] == 0
    assert procs_[0].signals == [signal.SIGINT] and procs_[0].poll() == 0
    assert [c["candidate"] for c in client.get("/api/workspace/cockpits").json()["cockpits"]] == [
        "Cy Done"
    ]
    # a child that exited on its own is not listed (kids.running checks the process)
    procs_[1].code = 1
    assert client.get("/api/workspace/cockpits").json()["cockpits"] == []


def test_delete_goes_through_the_purge_and_is_refused_under_the_lock(ws_root: dict) -> None:
    client, _ = make(ws_root["root"])
    job, few = ws_root["job"], ws_root["few"]
    files = ws.folder_file_count(few)
    session_lock.acquire(few)  # a cockpit "serves" it now
    try:
        r = client.delete(f"/api/interviews/{job}/{few.name}", headers={"X-UI-Lang": "pl"})
        assert r.status_code == 409 and "being served" in r.json()["error"]
        assert r.json()["message"] == ui_i18n.localize(r.json()["error"], "pl")
        assert r.json()["message"] != r.json()["error"]  # the Polish sentence
        assert few.is_dir()
        # while served it is not "abandoned" either (live .serve.lock)
        row = next(
            x
            for x in client.get("/api/workspace/interviews").json()["interviews"]
            if x["name"] == few.name
        )
        assert row["served"] and not row["abandoned"]
    finally:
        session_lock.release(few)
    r = client.delete(f"/api/interviews/{job}/{few.name}")
    assert r.status_code == 200 and r.json()["deleted_files"] == files
    assert not few.exists()
    assert (ws_root["root"] / "jobs" / job / "job.json").is_file()  # the job stays
    assert ws_root["gone"].is_dir() and ws_root["done"].is_dir()  # nothing else is touched


def test_nothing_is_deleted_without_a_request(ws_root: dict) -> None:
    """Listing, classifying and the cockpit list never remove a file (the user clicks each)."""
    client, _ = make(ws_root["root"])
    before = sorted(p for p in ws_root["root"].rglob("*") if p.is_file())
    for _ in range(2):
        client.get("/api/workspace/interviews")
        client.get("/api/workspace/cockpits")
        client.get("/api/workspace/candidates")
    assert sorted(p for p in ws_root["root"].rglob("*") if p.is_file()) == before


# ── the consent default (D18/D30) ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["Ola Rekruterka", ""])
def test_the_job_page_gets_the_settings_interviewer_name(tmp_path: Path, name: str) -> None:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    client = TestClient(create_workspace_app(Settings(interviewer_name=name), root), base_url=BASE)
    assert client.get(f"/api/jobs/{job.name}").json()["defaults"]["interviewer_name"] == name


def test_the_default_follows_settings_and_never_touches_a_recorded_consent(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    recorded = ws.create_interview(job, "Ann Recorded", "2026-12-01")
    consent(recorded, by="Recruiter A")
    open_ = ws.create_interview(job, "Bo Open", "2026-12-02")
    before = {f: (f / "session.json").read_bytes() for f in (recorded, open_)}
    settings = Settings(config_dir=tmp_path / "cfg")
    client = TestClient(create_workspace_app(settings, root), base_url=BASE)
    r = client.put(
        "/api/settings",
        json={"fields": {"interviewer_name": "Ola Rekruterka"}},
        headers={"Origin": BASE},
    )
    assert r.status_code == 200, r.text
    view = client.get(f"/api/jobs/{job.name}").json()
    assert view["defaults"]["interviewer_name"] == "Ola Rekruterka"  # at once, no restart
    client.get("/api/workspace/interviews")
    assert {f: (f / "session.json").read_bytes() for f in (recorded, open_)} == before
    assert load_json(SessionModel, recorded / "session.json").consent.informed_by == "Recruiter A"
    # an interview created without a ticked box records no consent, pre-fill or not (D18)
    r = client.post(
        f"/api/jobs/{job.name}/interviews",
        json={
            "candidate": "Cy New",
            "date": "2026-12-03",
            "consent": {"informed_by": "Ola Rekruterka", "method": "", "candidate_agreed": False},
        },
    )
    assert r.status_code == 200 and r.json()["consent_recorded"] is False

"""W6a (#2371): the Interviews / Candidates & reports list endpoints, the interview state, and
renaming an interview (display name + bundle folder) — through FastAPI's TestClient.

No model, no network; every workspace is a ``tmp_path`` and every name synthetic. The pages
themselves are checked in a real browser in ``test_navigation_dom.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_workspace_app import BASE, make_client, new_job

from recruiter_copilot import procs, session_lock, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.config import Settings, load_settings
from recruiter_copilot.models import Session, load_json
from recruiter_copilot.server import create_app, home_links, serve
from recruiter_copilot.store import load_session
from recruiter_copilot.workspace_app import (
    CockpitChildren,
    candidate_key,
    group_by_candidate,
    newest_first,
)

CONSENT = {"informed_by": "Recruiter A", "method": "verbal at call start", "candidate_agreed": True}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "ws"


@pytest.fixture
def client(root: Path) -> TestClient:
    return make_client(root)


def new_interview(
    client: TestClient, slug: str, candidate: str, day: str, consent: bool = True
) -> str:
    body: dict = {"candidate": candidate, "date": day}
    if consent:
        body["consent"] = CONSENT
    r = client.post(f"/api/jobs/{slug}/interviews", json=body)
    assert r.status_code == 200, r.text
    return r.json()["name"]


def titled_job(client: TestClient, title: str) -> str:
    r = client.post("/api/jobs", json={"title": title, "primary": "pl", "secondary": "en"})
    assert r.status_code == 200, r.text
    return r.json()["slug"]


def folder_of(root: Path, slug: str, name: str) -> Path:
    return root / "jobs" / slug / "interviews" / name


# ── the list endpoints ──────────────────────────────────────────────────────────────────────


def test_an_empty_workspace_lists_nothing(client: TestClient) -> None:
    ivs = client.get("/api/workspace/interviews").json()
    assert ivs["interviews"] == []
    assert ivs["states"] == ["prepared", "consent recorded", "captured", "analysed"]
    assert client.get("/api/workspace/candidates").json()["candidates"] == []
    assert client.get("/api/workspace/templates").json()["templates"] == []
    for url in ("/interviews", "/candidates", "/templates"):  # the pages exist, with the CSP
        page = client.get(url)
        assert (
            page.status_code == 200
            and "default-src 'self'" in page.headers["content-security-policy"]
        )
        assert 'data-topbar="' in page.text, url


def test_state_is_derived_from_the_folder(client: TestClient, root: Path) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "Ann Example", "2026-12-01", consent=False)
    folder = folder_of(root, slug, name)

    def state() -> str:
        (row,) = client.get("/api/workspace/interviews").json()["interviews"]
        return row["state"]

    assert state() == "prepared"
    r = client.post(f"/api/interviews/{slug}/{name}/consent", json=CONSENT)
    assert r.status_code == 200
    assert state() == "consent recorded"
    (folder / "transcript.json").write_text("{}", encoding="utf-8")
    assert state() == "captured"
    (folder / "report_20261201.md").write_text("# report\n", encoding="utf-8")
    assert state() == "analysed"
    # the pure rule, without a consent record: the files still win
    assert ws.interview_state(folder, consent_complete=False) == "analysed"


def test_interviews_across_jobs_newest_first(client: TestClient, root: Path) -> None:
    a = titled_job(client, "Data Engineer")
    b = titled_job(client, "Backend Developer")
    new_interview(client, a, "Ann Example", "2026-11-01")
    new_interview(client, b, "Bob Example", "2026-12-05")
    late = new_interview(client, a, "Cy Example", "2026-12-01")
    (folder_of(root, a, late) / "report_20261202.html").write_text("<p>r</p>", encoding="utf-8")
    rows = client.get("/api/workspace/interviews").json()["interviews"]
    assert [(r["date"], r["candidate"]) for r in rows] == [
        ("2026-12-05", "Bob Example"),
        ("2026-12-01", "Cy Example"),
        ("2026-11-01", "Ann Example"),
    ]
    cy = rows[1]
    assert cy["job"] == a and cy["job_title"] == "Data Engineer" and cy["state"] == "analysed"
    assert cy["job_url"] == f"/job/{a}?iv={late}" and cy["cockpit_url"] is None
    assert cy["consent_ok"] is True and cy["served"] is False
    (report,) = cy["reports"]
    assert client.get(report["url"]).status_code == 200  # the link opens
    assert set(cy) >= {"name", "created_at"}
    assert "cv" not in json.dumps(rows).lower()  # no document text on the list


def test_candidates_group_across_jobs(client: TestClient, root: Path) -> None:
    a = titled_job(client, "Data Engineer")
    b = titled_job(client, "Backend Developer")
    new_interview(client, a, "anna nowak", "2026-11-03")
    newer = new_interview(client, b, "Anna Nowak", "2026-12-04")
    new_interview(client, b, "Łukasz Żak", "2026-12-02")
    (folder_of(root, b, newer) / "report_x.md").write_text("# r\n", encoding="utf-8")
    groups = client.get("/api/workspace/candidates").json()["candidates"]
    assert [g["name"] for g in groups] == ["Anna Nowak", "Łukasz Żak"]  # named as the newest
    anna = groups[0]
    assert anna["key"] == "anna-nowak" and anna["jobs"] == 2 and anna["reports"] == 1
    assert [iv["date"] for iv in anna["interviews"]] == ["2026-12-04", "2026-11-03"]
    assert anna["latest"] == "2026-12-04"
    assert groups[1]["key"] == candidate_key("Lukasz Zak") == "lukasz-zak"


def test_grouping_and_sorting_are_pure() -> None:
    rows = [
        {"date": "2026-01-02", "created_at": "b", "name": "n1", "candidate": "Zed", "job": "j1",
         "reports": []},
        {"date": "2026-01-02", "created_at": "c", "name": "n2", "candidate": "amy", "job": "j1",
         "reports": [{}]},
        {"date": "2026-03-01", "created_at": "a", "name": "n3", "candidate": "Amy", "job": "j2",
         "reports": []},
    ]  # fmt: skip
    assert [r["name"] for r in newest_first(rows)] == ["n3", "n2", "n1"]
    groups = group_by_candidate(rows)
    assert [(g["name"], len(g["interviews"]), g["jobs"]) for g in groups] == [
        ("Amy", 2, 2),
        ("Zed", 1, 1),
    ]


# ── rename ──────────────────────────────────────────────────────────────────────────────────


def _snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    """relative path → (inode, bytes) of every file but session.json (which rename rewrites)."""
    return {
        str(p.relative_to(folder)): (p.stat().st_ino, p.read_bytes())
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "session.json"
    }


def test_rename_moves_the_folder_and_keeps_everything_opening(
    client: TestClient, root: Path
) -> None:
    slug = new_job(client)
    name = new_interview(client, slug, "Jon Smiht", "2026-12-03")
    folder = folder_of(root, slug, name)
    (folder / "transcript.json").write_text('{"lines": []}', encoding="utf-8")
    (folder / "live.db").write_bytes(b"SQLite format 3\x00synthetic")
    (folder / "audio").mkdir()
    (folder / "audio" / "candidate_20261203T100000Z.wav").write_bytes(b"RIFF....WAVE")
    (folder / "report_20261203.html").write_text("<p>Jon Smiht</p>", encoding="utf-8")
    raw_before = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    job_json = (root / "jobs" / slug / "job.json").read_bytes()
    files = _snapshot(folder)

    r = client.post(f"/api/interviews/{slug}/{name}/rename", json={"candidate": "Jon Smith"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "2026-12-03_jon-smith" and body["old_name"] == name and body["moved"]
    new = folder_of(root, slug, body["name"])
    assert new.is_dir() and not folder.exists()
    # moved, not copied: the same inodes and bytes (CV-less here: docs, live.db, audio, report)
    assert _snapshot(new) == files
    raw_after = json.loads((new / "session.json").read_text(encoding="utf-8"))
    assert raw_after["candidate"]["display_name"] == "Jon Smith"
    assert raw_after["id"] == body["name"]
    # D18: the consent record is exactly as recorded
    assert raw_after["consent"] == raw_before["consent"] and raw_before["consent"]["informed_by"]
    assert json.dumps(raw_after["consent"]) == json.dumps(raw_before["consent"])
    assert {k: v for k, v in raw_after.items() if k not in ("id", "candidate")} == {
        k: v for k, v in raw_before.items() if k not in ("id", "candidate")
    }
    assert (root / "jobs" / slug / "job.json").read_bytes() == job_json  # names no interview
    # every list and link uses the new name; the old one is gone
    job = client.get(f"/api/jobs/{slug}").json()
    assert [iv["name"] for iv in job["interviews"]] == [body["name"]]
    assert job["interviews"][0]["consent_ok"] is True
    report = job["interviews"][0]["reports"][0]["url"]
    assert report == f"/report/{slug}/{body['name']}/report_20261203.html"
    assert client.get(report).status_code == 200
    assert client.get(f"/report/{slug}/{name}/report_20261203.html").status_code == 404
    (row,) = client.get("/api/workspace/interviews").json()["interviews"]
    assert row["name"] == body["name"] and row["candidate"] == "Jon Smith"
    assert row["state"] == "analysed"
    opened = client.get(f"/api/interviews/{slug}/{body['name']}/prepare")  # the editor opens it
    assert opened.status_code == 200 and opened.json()["candidate"] == "Jon Smith"
    assert client.get(f"/api/interviews/{slug}/{name}/prepare").status_code == 404
    assert load_json(Session, new / "session.json").consent.is_complete  # still opens


def test_rename_to_the_same_slug_changes_only_the_display_name(
    client: TestClient, root: Path
) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "ann example", "2026-12-03")
    r = client.post(f"/api/interviews/{slug}/{name}/rename", json={"candidate": "Ann Example"})
    assert r.status_code == 200 and r.json()["moved"] is False and r.json()["name"] == name
    assert r.json()["interview"]["candidate"] == "Ann Example"


def test_rename_is_refused_while_a_cockpit_holds_the_lock(client: TestClient, root: Path) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "Dee Example", "2026-12-03")
    folder = folder_of(root, slug, name)
    before = (folder / "session.json").read_bytes()
    session_lock.acquire(folder)  # this process now "serves" it (a live lock)
    try:
        r = client.post(
            f"/api/interviews/{slug}/{name}/rename",
            json={"candidate": "Dee Other"},
            headers={"X-UI-Lang": "pl"},
        )
        assert r.status_code == 409, r.text
        assert "being served" in r.json()["error"] and r.json()["error"].endswith("then rename")
        assert "zmień nazwę" in r.json()["message"]  # the Polish page's sentence
    finally:
        session_lock.release(folder)
    assert folder.is_dir() and (folder / "session.json").read_bytes() == before
    assert not folder_of(root, slug, "2026-12-03_dee-other").exists()


def test_rename_is_refused_when_the_target_folder_exists(client: TestClient, root: Path) -> None:
    slug = new_job(client, offer=False)
    ann = new_interview(client, slug, "Ann Example", "2026-12-03")
    bob = new_interview(client, slug, "Bob Example", "2026-12-03")
    before = (folder_of(root, slug, bob) / "session.json").read_bytes()
    r = client.post(f"/api/interviews/{slug}/{bob}/rename", json={"candidate": "Ann  Example"})
    assert r.status_code == 409 and "already exists" in r.json()["error"], r.text
    pl = ui_i18n.localize(r.json()["error"], "pl")
    assert pl != r.json()["error"] and "już istnieje" in pl
    assert (folder_of(root, slug, bob) / "session.json").read_bytes() == before
    assert folder_of(root, slug, ann).is_dir()
    # an empty folder squatting on the name is refused too (os.rename would replace it)
    (folder_of(root, slug, "2026-12-03_cy-example")).mkdir()
    r = client.post(f"/api/interviews/{slug}/{bob}/rename", json={"candidate": "Cy Example"})
    assert r.status_code == 409


def test_rename_cannot_leave_the_interviews_folder(client: TestClient, root: Path) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "Eve Example", "2026-12-03")
    # the new name is slugged — separators and dots never reach the file system
    r = client.post(
        f"/api/interviews/{slug}/{name}/rename", json={"candidate": "../../../etc/passwd"}
    )
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "2026-12-03_etc-passwd"
    assert folder_of(root, slug, "2026-12-03_etc-passwd").is_dir()
    assert sorted(p.name for p in (root / "jobs" / slug / "interviews").iterdir()) == [
        "2026-12-03_etc-passwd"
    ]
    # a traversing job or interview name in the URL is refused before anything moves
    for url in (
        f"/api/interviews/{slug}/..%2F..%2Fjobs/rename",
        f"/api/interviews/..%2F{slug}/2026-12-03_etc-passwd/rename",
        f"/api/interviews/{slug}/.hidden/rename",
    ):
        r = client.post(url, json={"candidate": "x"})
        assert r.status_code in (400, 404), (url, r.status_code)
    # empty / not text
    for bad in ({"candidate": "  "}, {"candidate": 7}, {}):
        r = client.post(f"/api/interviews/{slug}/2026-12-03_etc-passwd/rename", json=bad)
        assert r.status_code == 422, bad


def test_rename_refuses_a_symlinked_interview(client: TestClient, root: Path, tmp_path) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "Fay Example", "2026-12-03")
    real = folder_of(root, slug, name)
    link = folder_of(root, slug, "2026-12-04_link")
    os.symlink(real, link)
    r = client.post(f"/api/interviews/{slug}/2026-12-04_link/rename", json={"candidate": "Gus"})
    assert r.status_code == 403 and real.is_dir() and link.is_symlink()


def test_rename_checks_the_origin(client: TestClient, root: Path) -> None:
    slug = new_job(client, offer=False)
    name = new_interview(client, slug, "Hal Example", "2026-12-03")
    r = client.post(
        f"/api/interviews/{slug}/{name}/rename",
        json={"candidate": "Hal Other"},
        headers={"origin": "http://evil.example"},
    )
    assert r.status_code == 403 and folder_of(root, slug, name).is_dir()
    r = client.post(
        f"/api/interviews/{slug}/{name}/rename", json={"candidate": "Hal Other"},
        headers={"origin": BASE},
    )  # fmt: skip
    assert r.status_code == 200


# ── the cockpit's way back (home URL passed to the child; none standalone) ─────────────────


def test_the_home_url_must_be_a_loopback_origin() -> None:
    assert procs.parse_home_url("http://127.0.0.1:8765") == "http://127.0.0.1:8765"
    assert procs.parse_home_url(" http://localhost:9000 ") == "http://localhost:9000"
    assert procs.parse_home_url("http://[::1]:8765") == "http://[::1]:8765"
    for bad in (
        None,
        "",
        "http://evil.example:8765",
        "https://127.0.0.1:8765",
        "http://127.0.0.1:8765/job/x",
        "http://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "javascript:alert(1)",
    ):
        assert procs.parse_home_url(bad) is None, bad


def test_the_spawn_passes_the_home_url_in_the_childs_environment(tmp_path: Path) -> None:
    kids = CockpitChildren(Settings(port=8700), popen=lambda cmd: None, own_port=8765)
    env = kids.child_env()
    assert env[procs.HOME_URL_ENV] == "http://127.0.0.1:8765"  # this home's own port
    assert procs.HOME_URL_ENV not in " ".join(kids.command(tmp_path, 8766))  # env, not argv
    assert CockpitChildren(Settings(port=8790)).child_env()[procs.HOME_URL_ENV].endswith(":8790")


def _bundle(tmp_path: Path) -> Path:
    job = ws.create_job(tmp_path / "ws", "Data Engineer")
    folder = ws.create_interview(job, "Kim Example", "2026-12-03")
    return folder


def test_nav_links_back_to_the_job_only_with_a_home(tmp_path: Path) -> None:
    folder = _bundle(tmp_path)
    session = load_session(folder)
    settings = load_settings(env_file=tmp_path / "none")
    home = TestClient(
        create_app(settings, session, session_dir=folder, home_url=procs.home_url(8765))
    )
    nav = home.get("/nav").json()  # not consent-gated (this bundle has no consent)
    assert nav == {
        "workspace": "http://127.0.0.1:8765/",
        "job": f"http://127.0.0.1:8765/job/data-engineer?iv={folder.name}",
        "job_title": "Data Engineer",
    }
    alone = TestClient(create_app(settings, session, session_dir=folder)).get("/nav").json()
    assert alone == {"workspace": None, "job": None, "job_title": "Data Engineer"}
    # a bundle outside a workspace job: the workspace link only
    assert home_links("http://127.0.0.1:8765", tmp_path / "sessions" / "s1", "T")["job"] is None


@pytest.mark.parametrize("env_value", ["http://127.0.0.1:8765", None, "http://evil.example:80"])
def test_serve_reads_the_home_url_from_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str | None
) -> None:
    import uvicorn  # noqa: PLC0415

    folder = _bundle(tmp_path)
    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.setdefault("app", app))
    if env_value is None:
        monkeypatch.delenv(procs.HOME_URL_ENV, raising=False)
    else:
        monkeypatch.setenv(procs.HOME_URL_ENV, env_value)
    serve(load_settings(env_file=tmp_path / "none"), load_session(folder), None, session_dir=folder)
    assert not (folder / ".serve.lock").exists()  # released
    nav = TestClient(seen["app"]).get("/nav").json()
    if env_value == "http://127.0.0.1:8765":
        assert nav["workspace"] == "http://127.0.0.1:8765/" and nav["job"]
    else:  # standalone, or a value that is not a loopback origin: no link at all
        assert nav["workspace"] is None and nav["job"] is None


def test_the_workspace_function_keeps_a_dateless_folder_dated(tmp_path: Path) -> None:
    job = ws.create_job(tmp_path, "Job")
    folder = ws.create_interview(job, "Ivy Example", "2026-10-10")
    odd = folder.parent / "handmade"
    folder.rename(odd)
    created = load_json(Session, odd / "session.json").created_at
    new = ws.rename_interview(odd, "Ivy Other")
    assert new.name == f"{created[:10]}_ivy-other"  # no date prefix → the day it was created
    assert load_json(Session, new / "session.json").candidate.display_name == "Ivy Other"
    with pytest.raises(ws.WorkspaceError):
        ws.rename_interview(new, "   ")

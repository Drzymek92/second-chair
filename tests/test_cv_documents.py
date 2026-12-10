"""#2375 / #2376 — removing attachments, the CV-looking offer warning, and the name/title read
from a CV, through the workspace app's routes (FastAPI TestClient, stub chats, synthetic files).

No model, no GPU, no network; every workspace is a ``tmp_path``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from conftest import write_text_pdf
from fastapi.testclient import TestClient
from test_cv_signals import CV_EN_CLASSIC, CV_PL_CLASSIC
from test_prep import CV, OFFER
from test_prepare_one_pass import job_folder, prepare
from test_workspace_app import BASE, Chats, make_client, new_job, put_file

from recruiter_copilot import session_lock, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.config import Settings
from recruiter_copilot.models import Session, load_json
from recruiter_copilot.workspace_app import create_workspace_app

NO_NAME_CV = (
    "Profil\nDoświadczona księgowa.\n\nNa koniec: Maria Testowa, starsza księgowa w Biurze Iks.\n"
)
COVER = "Szanowni Państwo, piszę w sprawie stanowiska.\n"
SUMMARY = "Previous call: strong on SQL, unsure about Kafka.\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "ws"


@pytest.fixture
def client(root: Path) -> TestClient:
    return make_client(root, Chats())


def _full_interview(client: TestClient, slug: str) -> str:
    r = prepare(
        client,
        slug,
        candidate="Synthetic Candidate",
        docs=[
            ("cv", "cv.md", CV.encode()),
            ("cover_letter", "cover.md", COVER.encode()),
            ("previous_summary", "summary.txt", SUMMARY.encode()),
        ],
        generate=False,
    )
    assert r.status_code == 200, r.text
    return r.json()["name"]


def _row(client: TestClient, slug: str, name: str) -> dict:
    return next(
        iv for iv in client.get(f"/api/jobs/{slug}").json()["interviews"] if iv["name"] == name
    )


# ── #2375: offer documents ───────────────────────────────────────────────────────────────────


def test_remove_an_offer_document(client: TestClient, root: Path, tmp_path: Path) -> None:
    slug = new_job(client)  # the pasted OFFER
    pdf = write_text_pdf(tmp_path / "extra.pdf", ["Extra requirement: Kubernetes", "Remote"])
    assert put_file(client, f"/api/jobs/{slug}/offer", pdf).status_code == 200
    job = job_folder(root, slug)
    spec = ws.load_job(job)
    names = [d.name for d in spec.offer_docs]
    assert names == ["pasted.txt", "extra.pdf"]
    before_iv = client.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Before"}).json()
    assert "Kubernetes" in ws.offer_text(job)

    r = client.delete(f"/api/jobs/{slug}/offer/extra.pdf")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "removed": "extra.pdf", "offer_docs": 1}
    assert not (job / "offer" / "extra.pdf").exists() and not (job / "offer" / "extra.txt").exists()
    assert [d["name"] for d in client.get(f"/api/jobs/{slug}").json()["spec"]["offer_docs"]] == [
        "pasted.txt"
    ]
    assert "Kubernetes" not in ws.offer_text(job)  # what prep / a NEW interview reads
    after_iv = client.post(f"/api/jobs/{slug}/interviews", json={"candidate": "After"}).json()
    req = (job / "interviews" / after_iv["name"] / "docs" / "job_requirements.md").read_text()
    assert "Kubernetes" not in req and "PostgreSQL" in req
    old = (job / "interviews" / before_iv["name"] / "docs" / "job_requirements.md").read_text()
    assert "Kubernetes" in old  # an existing interview keeps the job text it was made with

    # the pasted one, then nothing left
    assert client.delete(f"/api/jobs/{slug}/offer/pasted.txt").status_code == 200
    assert ws.offer_text(job) == "" and not list((job / "offer").iterdir())


@pytest.mark.parametrize("bad", ["nope.pdf", "..%2Fjob.json", "job.json", ".hidden"])
def test_remove_an_unknown_offer_document_is_404(client: TestClient, root: Path, bad: str) -> None:
    slug = new_job(client)
    r = client.delete(f"/api/jobs/{slug}/offer/{bad}")
    assert r.status_code == 404, r.text
    assert (job_folder(root, slug) / "job.json").is_file()
    assert len(ws.load_job(job_folder(root, slug)).offer_docs) == 1


def test_a_cv_dropped_as_an_offer_is_stored_and_warned(client: TestClient, root: Path) -> None:
    slug = new_job(client)
    r = client.put(
        f"/api/jobs/{slug}/offer", content=CV_PL_CLASSIC.encode(), headers={"X-Filename": "jan.md"}
    )
    assert r.status_code == 200
    warn = r.json()["cv_warnings"]
    assert list(warn) == ["jan.md"]
    assert {"heading", "contact", "dates"} <= {c["kind"] for c in warn["jan.md"]}
    # nothing was moved: it is an offer document until the recruiter acts
    assert (job_folder(root, slug) / "offer" / "jan.md").is_file()
    view = client.get(f"/api/jobs/{slug}").json()
    assert list(view["cv_warnings"]) == ["jan.md"]  # the page keeps warning after a reload
    # an offer is never flagged
    ok = client.post(f"/api/jobs/{slug}/paste", json={"text": OFFER})
    assert ok.json()["cv_warnings"] == {}


# ── #2375: candidate documents on an interview ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "kind,files",
    [
        ("cv", ["cv.md"]),
        ("cover_letter", ["cover_letter.md"]),
        ("previous_summary", ["previous_summary.txt"]),
    ],
)
def test_remove_each_candidate_document(
    client: TestClient, root: Path, kind: str, files: list[str]
) -> None:
    slug = new_job(client)
    name = _full_interview(client, slug)
    folder = job_folder(root, slug) / "interviews" / name
    # a cockpit run folds the documents into session.json — removal must clear that copy too
    session = load_json(Session, folder / "session.json")
    setattr(session.candidate, kind if kind != "cv" else "cv", "folded copy")
    (folder / "session.json").write_text(json.dumps(_as_dict(session)), encoding="utf-8")
    assert _row(client, slug, name)["doc_files"][kind] == files[0]

    r = client.delete(f"/api/interviews/{slug}/{name}/docs/{kind}")
    assert r.status_code == 200, r.text
    assert files[0] in r.json()["removed"]
    for f in files:
        assert not (folder / "docs" / f).exists()
    row = _row(client, slug, name)
    assert row["doc_files"][kind] == ""
    others = {k: v for k, v in row["doc_files"].items() if k != kind}
    assert all(others.values())  # the other two stay
    assert getattr(load_json(Session, folder / "session.json").candidate, kind) == ""
    # gone → a second remove is 404
    assert client.delete(f"/api/interviews/{slug}/{name}/docs/{kind}").status_code == 404


def _as_dict(session: Session) -> dict:
    from recruiter_copilot.models import to_dict

    return to_dict(session)


def test_remove_refused_while_served_and_unknown_kind_is_404(
    client: TestClient, root: Path
) -> None:
    slug = new_job(client)
    name = _full_interview(client, slug)
    folder = job_folder(root, slug) / "interviews" / name
    session_lock.acquire(folder)
    try:
        for kind in ws.CANDIDATE_KINDS:
            r = client.delete(f"/api/interviews/{slug}/{name}/docs/{kind}")
            assert r.status_code == 409 and "being served" in r.json()["error"], r.text
            assert "remove a document" in r.json()["error"]
        pl = client.delete(
            f"/api/interviews/{slug}/{name}/docs/cv", headers={"X-UI-Lang": "pl"}
        ).json()["message"]
        assert "usuń dokument" in pl
    finally:
        session_lock.release(folder)
    assert all(_row(client, slug, name)["doc_files"].values())  # nothing was removed
    for bad in ("job_requirements", "job_info", "session", "x"):
        assert client.delete(f"/api/interviews/{slug}/{name}/docs/{bad}").status_code == 404


def test_removing_the_cv_drops_its_title_and_allows_a_new_cv(
    client: TestClient, root: Path
) -> None:
    slug = new_job(client)
    cv = [("cv", "cv.md", CV_PL_CLASSIC.encode())]
    r = prepare(client, slug, candidate="Jan", docs=cv, generate=False)
    name = r.json()["name"]
    folder = job_folder(root, slug) / "interviews" / name
    assert _row(client, slug, name)["cv_title"] == "Starszy Inżynier Danych"
    again = put_file_bytes(client, f"/api/interviews/{slug}/{name}/cv", CV_EN_CLASSIC, "cv2.md")
    assert again.status_code == 409 and "remove it first" in again.json()["error"]
    assert client.delete(f"/api/interviews/{slug}/{name}/docs/cv").status_code == 200
    assert not (folder / ws.CV_PROFILE_FILE).exists()
    row = _row(client, slug, name)
    assert row["cv_title"] == "" and row["has_cv"] is False
    up = put_file_bytes(client, f"/api/interviews/{slug}/{name}/cv", CV_EN_CLASSIC, "cv2.md")
    assert up.status_code == 200
    assert up.json()["profile"] == {
        "name": "John Sample",
        "title": "Senior Backend Engineer",
        "source": "header",
    }
    assert _row(client, slug, name)["cv_title"] == "Senior Backend Engineer"


def put_file_bytes(client: TestClient, url: str, text: str, name: str):
    return client.put(url, content=text.encode(), headers={"X-Filename": name})


# ── #2376: name / title on the new-interview form and the row ────────────────────────────────


def test_cv_profile_rules_hit_stores_nothing(client: TestClient, root: Path) -> None:
    slug = new_job(client)
    r = put_file_bytes(client, f"/api/jobs/{slug}/cv-profile", CV_PL_CLASSIC, "cv.md")
    assert r.status_code == 200
    assert r.json()["profile"]["name"] == "Jan Testowy" and r.json()["task"] is None
    # D28: read in memory only — no interview, no stage left, nothing outside interviews/
    base = job_folder(root, slug) / "interviews"
    assert not base.exists() or not list(base.iterdir())
    files = [p for p in job_folder(root, slug).rglob("*") if p.is_file()]
    assert not any("Jan Testowy" in p.read_text("utf-8", "ignore") for p in files)


class _ProfileChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.name, self.model_name = "stub:profile", "stub"

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        self.prompts.append(prompt)
        return SimpleNamespace(
            text=self.reply, input_tokens=10, output_tokens=5, truncation_signals=()
        )


def _app(root: Path, settings: Settings, chats: dict[bool, _ProfileChat]) -> TestClient:
    made: list[bool] = []

    def factory(use_api: bool) -> object:
        made.append(use_api)
        return chats[use_api]

    app = create_workspace_app(settings, root, prep_chat_factory=factory, local_probe=lambda: True)
    c = TestClient(app, base_url=BASE)
    c.made = made  # type: ignore[attr-defined]
    return c


def _wait(c: TestClient, task: dict) -> dict:
    for _ in range(200):
        tk = c.get(f"/api/tasks/{task['id']}").json()
        if tk["state"] != "running":
            return tk
        time.sleep(0.02)
    raise AssertionError("task never finished")


REPLY = '{"name": "Maria Testowa", "title": "starsza księgowa"}'


@pytest.mark.parametrize(
    "settings_kw,prep_head,use_api,egress_cv",
    [
        ({}, None, False, None),  # local profile → the local model
        # W3b: cloud drafting needs mix (or cloud) mode — a key alone never sends anything
        ({"openai_api_key": "dummy-not-real", "mode": "mix"}, {"draft_with": "api"}, False, None),
        (
            {"openai_api_key": "dummy-not-real", "mode": "mix"},
            {"draft_with": "api", "send_candidate_docs": True},
            True,
            True,
        ),
    ],
)
def test_model_fallback_follows_the_profile_and_the_tick(
    root: Path, settings_kw: dict, prep_head: dict | None, use_api: bool, egress_cv: bool | None
) -> None:
    local, api = _ProfileChat(REPLY), _ProfileChat(REPLY)
    c = _app(root, Settings(**settings_kw), {False: local, True: api})
    slug = c.post("/api/jobs", json={"title": "Księgowa", "primary": "pl"}).json()["slug"]
    headers = {"X-Filename": "cv.md"}
    if prep_head is not None:
        headers["X-Prep"] = quote(json.dumps(prep_head))
    r = c.put(f"/api/jobs/{slug}/cv-profile", content=NO_NAME_CV.encode(), headers=headers)
    assert r.status_code == 200, r.text
    assert r.json()["profile"]["name"] == "" and r.json()["task"]["kind"] == "profile"
    tk = _wait(c, r.json()["task"])
    assert tk["state"] == "done" and tk["result"]["profile"] == {
        "name": "Maria Testowa",
        "title": "starsza księgowa",
        "source": "model",
    }
    assert c.made == [use_api]  # type: ignore[attr-defined]
    sent_to = api if use_api else local
    other = local if use_api else api
    assert len(sent_to.prompts) == 1 and "Maria Testowa" in sent_to.prompts[0]
    assert other.prompts == []  # the CV reached the API ONLY with the tick (SI1)
    assert tk["egress"].get("cv") is egress_cv


def test_fallback_skipped_while_the_model_is_busy(root: Path) -> None:
    c = _app(root, Settings(), {False: _ProfileChat(REPLY)})
    slug = c.post("/api/jobs", json={"title": "Księgowa", "primary": "pl"}).json()["slug"]
    board = c.app.state.tasks  # type: ignore[attr-defined]
    gate = __import__("threading").Event()
    board.start("generate", slug, lambda _t: (gate.wait(5), {})[1])
    try:
        r = put_file_bytes(c, f"/api/jobs/{slug}/cv-profile", NO_NAME_CV, "cv.md")
        assert r.json()["task"] is None and r.json()["fallback"] == "busy"
    finally:
        gate.set()


def test_the_form_hint_reaches_the_row_only_when_the_rules_find_nothing(root: Path) -> None:
    c = _app(root, Settings(), {})
    slug = c.post("/api/jobs", json={"title": "Księgowa", "primary": "pl"}).json()["slug"]
    hint = {"name": "Maria Testowa", "title": "starsza księgowa"}
    a = prepare(c, slug, candidate="Maria", docs=[("cv", "cv.md", NO_NAME_CV.encode())],
                generate=False, cv_hint=hint)  # fmt: skip
    assert _row(c, slug, a.json()["name"])["cv_title"] == "starsza księgowa"
    b = prepare(c, slug, candidate="Jan", docs=[("cv", "cv.md", CV_PL_CLASSIC.encode())],
                generate=False, cv_hint={"name": "X Y", "title": "Wrong"})  # fmt: skip
    assert _row(c, slug, b.json()["name"])["cv_title"] == "Starszy Inżynier Danych"  # rules win
    bad = prepare(c, slug, candidate="Z", generate=False, cv_hint="nope")
    assert bad.status_code == 422


def test_row_fallback_writes_the_profile_inside_the_interview(root: Path) -> None:
    c = _app(root, Settings(), {False: _ProfileChat(REPLY)})
    slug = c.post("/api/jobs", json={"title": "Księgowa", "primary": "pl"}).json()["slug"]
    name = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Maria"}).json()["name"]
    up = put_file_bytes(c, f"/api/interviews/{slug}/{name}/cv", NO_NAME_CV, "cv.md")
    assert up.json()["profile"]["source"] == ""  # the rules found nothing
    r = c.post(f"/api/interviews/{slug}/{name}/cv-profile", json={})
    tk = _wait(c, r.json()["task"])
    assert tk["state"] == "done"
    folder = job_folder(root, slug) / "interviews" / name
    assert json.loads((folder / ws.CV_PROFILE_FILE).read_text("utf-8"))["source"] == "model"
    assert _row(c, slug, name)["cv_title"] == "starsza księgowa"
    # purge removes it with the rest (D18)
    assert c.delete(f"/api/interviews/{slug}/{name}").status_code == 200
    assert not folder.exists()
    # no CV → 404
    other = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "N"}).json()["name"]
    assert c.post(f"/api/interviews/{slug}/{other}/cv-profile", json={}).status_code == 404


def test_new_messages_have_a_polish_form() -> None:
    for m in [
        "no offer document 'x.pdf' in this job",
        "this interview has no CV",
        "this interview has no cover letter",
        "this interview has no previous summary",
        "this interview already has a CV (docs/cv.*) — remove it first",
        "the model is busy with a profile for job/new — wait for it",
        "iv is being served by a cockpit (PID 7) — stop the cockpit, then remove a document",
    ]:
        pl = ui_i18n.localize(m, "pl")
        assert ui_i18n.known(m) and pl != m and "{" not in pl, (m, pl)

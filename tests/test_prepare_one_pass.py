"""#2052 — prepare an interview in one pass on the job page (D29 note 11-25, D28 note 11-25).

TestClient + stub chat only: no model, no GPU, no network; every workspace is a ``tmp_path`` and
every document synthetic. Covers the job's info pack (store / replace / remove, copied into a new
interview, refreshed from the job), the one-pass "Prepare an interview" (documents checked before
the candidate's folder exists, ONE background run drafting job + CV questions, one part failing
without losing the other's draft), the one editor's Accept split (job questions → job.json, the
whole set + plan → the interview), the interview's other documents, and that the old two-step
path still works.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import pytest
from conftest import write_scanned_pdf
from fastapi.testclient import TestClient
from test_prep import CV, StubChat, _cv_reply, good_reply
from test_workspace_app import (
    Chats,
    _accepted_job,
    editor_body,
    make_client,
    new_job,
    wait_task,
)

from recruiter_copilot import prep, session_lock, ui_i18n
from recruiter_copilot.models import JobSpec, Session, load_json

PACK = (
    "# Example Sp. z o.o. — info pack\n\n"
    "## Remote work\nRemote two days a week; the office is in Łódź.\n\n"
    "## Benefits\nPrivate medical care and a training budget.\n"
)
COVER = "Dear team, I would like to apply for the backend role. Synthetic Candidate."
SUMMARY = "Screening call (synthetic): candidate prefers hybrid work, notice period one month."


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "ws"


def job_folder(root: Path, slug: str) -> Path:
    return root / "jobs" / slug


def prepare(
    client: TestClient,
    slug: str,
    *,
    candidate: str = "Synthetic Candidate",
    docs: list[tuple[str, str, bytes]] | None = None,
    **form: object,
):
    """PUT /prepare with the documents back to back (kind, file name, bytes)."""
    docs = [("cv", "cv.md", CV.encode())] if docs is None else docs
    body = b"".join(d for _k, _n, d in docs)
    head = {
        "candidate": candidate,
        "date": "2026-12-10",
        "target_minutes": 45,
        "n_questions": 3,
        "n_cv": 3,
        "files": [{"kind": k, "name": n, "bytes": len(d)} for k, n, d in docs],
        **form,
    }
    return client.put(
        f"/api/jobs/{slug}/prepare", content=body, headers={"X-Interview": quote(json.dumps(head))}
    )


def interviews(root: Path, slug: str) -> list[Path]:
    base = job_folder(root, slug) / "interviews"
    return sorted(base.iterdir()) if base.is_dir() else []


def one_chat(*replies: object) -> Chats:
    """The prepare run builds ONE chat for both parts (one model, one cold start)."""
    return Chats(StubChat(*replies))


# ── info pack ───────────────────────────────────────────────────────────────────────────────


def test_info_pack_store_replace_remove(root: Path, tmp_path: Path) -> None:
    c = make_client(root)
    slug = new_job(c)
    assert c.get(f"/api/jobs/{slug}").json()["info"] is None
    r = c.put(f"/api/jobs/{slug}/info", content=PACK.encode(), headers={"X-Filename": "pack.md"})
    assert r.status_code == 200, r.text
    assert r.json()["info"]["sections"] == ["Remote work", "Benefits"]
    stored = job_folder(root, slug) / "job_info.md"
    assert stored.read_text(encoding="utf-8").startswith("# Example")
    assert c.get(f"/api/jobs/{slug}").json()["info"]["sections"] == ["Remote work", "Benefits"]
    # replace by paste; a refused document leaves the pack as it was
    bad = c.put(f"/api/jobs/{slug}/info", content=b"  ", headers={"X-Filename": "x.txt"})
    assert bad.status_code == 422 and "Remote work" in stored.read_text(encoding="utf-8")
    r = c.post(f"/api/jobs/{slug}/info", json={"text": "## Salary\nBand 15-20k PLN."})
    assert r.status_code == 200 and r.json()["info"]["sections"] == ["Salary"]
    assert "Remote" not in stored.read_text(encoding="utf-8")
    assert c.delete(f"/api/jobs/{slug}/info").status_code == 200 and not stored.exists()
    gone = c.delete(f"/api/jobs/{slug}/info", headers={"X-UI-Lang": "pl"})
    assert (
        gone.status_code == 404
        and gone.json()["message"] == "to stanowisko nie ma pakietu informacji"
    )
    # the pack never lands in job.json or offer/ (D28: job-level answers, not candidate data)
    spec = load_json(JobSpec, job_folder(root, slug) / "job.json")
    assert "Band" not in json.dumps(spec.__dict__, default=str)


def test_info_pack_is_copied_into_new_interviews_and_refreshed(root: Path) -> None:
    c = make_client(root)
    slug = new_job(c)
    c.post(f"/api/jobs/{slug}/info", json={"text": PACK})
    name = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Ann Example"}).json()["name"]
    folder = job_folder(root, slug) / "interviews" / name
    copy = folder / "docs" / "job_info.md"
    assert copy.read_text(encoding="utf-8") == (job_folder(root, slug) / "job_info.md").read_text(
        encoding="utf-8"
    )
    row = c.get(f"/api/jobs/{slug}").json()["interviews"][0]
    assert row["has_info"] and row["info_current"]
    # the job's pack changes → the row says so; refresh copies it
    c.post(f"/api/jobs/{slug}/info", json={"text": "## Salary\nBand 15-20k PLN."})
    assert c.get(f"/api/jobs/{slug}").json()["interviews"][0]["info_current"] is False
    # a cockpit run folded the old pack into session.json: refresh clears that copy too
    session = load_json(Session, folder / "session.json")
    session.job.info_pack = PACK
    (folder / "session.json").write_text(json.dumps(_as_json(session)), encoding="utf-8")
    session_lock.acquire(folder)
    try:
        assert c.post(f"/api/interviews/{slug}/{name}/info/refresh").status_code == 409
    finally:
        session_lock.release(folder)
    r = c.post(f"/api/interviews/{slug}/{name}/info/refresh")
    assert r.status_code == 200 and r.json()["has_info"] is True
    assert "Band 15-20k" in copy.read_text(encoding="utf-8")
    assert load_json(Session, folder / "session.json").job.info_pack == ""
    from recruiter_copilot.store import load_session

    assert "Band 15-20k" in load_session(folder).job.info_pack  # what the cockpit reads
    # the job drops its pack → refresh removes the interview's copy
    c.delete(f"/api/jobs/{slug}/info")
    assert c.post(f"/api/interviews/{slug}/{name}/info/refresh").json()["has_info"] is False
    assert not copy.exists()


def _as_json(session: Session) -> dict:
    from recruiter_copilot.models import to_dict

    return to_dict(session)


def _styled_docx(path: Path, blocks: list[tuple[str, str]]) -> Path:
    """A synthetic DOCX: (style, text) paragraphs; style "" = Normal, "table" = a 1×2 table."""
    import docx

    document = docx.Document()
    for style, text in blocks:
        if style == "table":
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text, table.cell(0, 1).text = text.split("|")
        elif style:
            document.add_paragraph(text, style=style)
        else:
            document.add_paragraph(text)
    document.save(str(path))
    return path


def test_a_docx_info_pack_gets_sections_from_word_headings(root: Path, tmp_path: Path) -> None:
    """#2067: Title / Heading 1 / Heading 2 paragraphs become the pack's "## " sections at
    intake (tables stay in their section); Heading 3 and Normal text stay body text."""
    c = make_client(root)
    slug = new_job(c)
    pack = _styled_docx(
        tmp_path / "pack.docx",
        [
            ("Title", "Example Sp. z o.o."),
            ("", "Answers for the candidate's questions."),
            ("Heading 1", "Remote work"),
            ("", "Remote two days a week."),
            ("Heading 3", "Office"),
            ("", "The office is in Łódź."),
            ("Heading 2", "Benefits"),
            ("table", "Medical|Private care"),
            ("", "A training budget."),
        ],
    )
    r = c.put(f"/api/jobs/{slug}/info", content=pack.read_bytes(), headers={"X-Filename": "p.docx"})
    assert r.status_code == 200, r.text
    assert r.json()["info"]["sections"] == ["Example Sp. z o.o.", "Remote work", "Benefits"]
    stored = (job_folder(root, slug) / "job_info.md").read_text(encoding="utf-8")
    assert "## Remote work\nRemote two days a week.\nOffice\nThe office is in Łódź." in stored
    assert "## Benefits\nMedical | Private care\nA training budget." in stored
    # a DOCX CV / offer is unchanged: no "## " is added outside the info pack
    from recruiter_copilot.intake import extract_text

    assert "##" not in extract_text(pack) and "Medical | Private care" in extract_text(pack)


def test_a_docx_without_headings_still_has_no_sections(root: Path, tmp_path: Path) -> None:
    c = make_client(root)
    slug = new_job(c)
    flat = _styled_docx(tmp_path / "flat.docx", [("", "Benefits: medical care."), ("", "Remote.")])
    r = c.put(f"/api/jobs/{slug}/info", content=flat.read_bytes(), headers={"X-Filename": "f.docx"})
    assert r.status_code == 200 and r.json()["info"]["sections"] == []  # → the page warns


def test_the_no_heading_warning_says_what_to_do_in_both_languages() -> None:
    """#2067: the no-sections warning is a guide (add "## " headings, paste, MD/TXT, Word
    headings), with its own PDF wording (a PDF keeps no headings) — keyed in en AND pl."""
    static = Path(__file__).resolve().parent.parent / "src" / "recruiter_copilot" / "static"
    cats = {
        lang: json.loads((static / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "pl")
    }
    for lang, cat in cats.items():
        generic, pdf = cat["info.no_sections"], cat["info.no_sections_pdf"]
        assert generic != pdf and "PDF" in pdf and "PDF" not in generic, lang
        for text in (generic, pdf):
            assert "“## ”" in text or "„## ”" in text, (lang, text)
            assert "MD/TXT" in text and "Word" in text, (lang, text)
            assert cat["info.paste_label"] in text  # names the box (it sits above the warning)
        assert cat["info.paste_add"] in pdf  # names the button it tells the recruiter to press
    job = (static / "job.html").read_text(encoding="utf-8")
    assert 'INFO_FROM === "pdf" ? "info.no_sections_pdf" : "info.no_sections";' in job


# ── one-pass prepare: documents first, then ONE run (job + CV) ──────────────────────────────


def test_prepare_creates_the_folder_with_every_document_and_drafts_both(root: Path) -> None:
    chat = StubChat(good_reply(), _cv_reply())
    c = make_client(root, Chats(chat))
    slug = new_job(c)
    c.post(f"/api/jobs/{slug}/info", json={"text": PACK})
    consent = {"informed_by": "Recruiter A", "method": "verbal", "candidate_agreed": True}
    r = prepare(
        c,
        slug,
        docs=[
            ("cv", "CV Zoë.md", CV.encode()),
            ("cover_letter", "letter.txt", COVER.encode()),
            ("previous_summary", "screening.md", SUMMARY.encode()),
        ],
        consent=consent,
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["need_job"] is True and out["consent_recorded"] is True
    assert out["task"]["kind"] == "prepare"
    assert set(out["task"]["parts"]) == {"job", "cv"}
    task = wait_task(c, out["task"])
    assert task["state"] == "done", task
    assert task["parts"]["job"]["state"] == "done" and task["parts"]["cv"]["state"] == "done"
    assert task["parts"]["job"]["calls"] == 1 and task["parts"]["cv"]["calls"] == 1
    folder = job_folder(root, slug) / "interviews" / out["name"]
    docs = {p.name for p in (folder / "docs").iterdir()}
    assert {"cv.md", "cover_letter.txt", "previous_summary.md", "job_info.md"} <= docs
    assert (job_folder(root, slug) / prep.DRAFT_FILE).is_file()  # job draft: pending
    assert (folder / prep.CV_DRAFT_FILE).is_file()  # CV draft: pending, in the interview only
    assert not list((job_folder(root, slug) / "interviews").glob(".upload-*"))
    # the CV prompt saw the job requirements drafted in the SAME run
    assert "r1 [must]" in chat.prompts[1] and "Questions already planned" in chat.prompts[1]
    assert json.loads(job_folder(root, slug).joinpath("job.json").read_text())["questions"] == []
    row = c.get(f"/api/jobs/{slug}").json()["interviews"][0]
    assert row["docs"] == {"cover_letter": True, "previous_summary": True} and row["has_info"]
    # the one editor's content: job questions then CV ones (badged), one plan
    view = c.get(f"/api/interviews/{slug}/{out['name']}/prepare").json()
    assert view["job_source"] == "draft" and view["pending"] is True
    ids = [q["id"] for q in view["questions"]]
    assert ids[:3] == ["q1", "q2", "q3"] and view["cv_ids"] == ["cv1", "cv2", "cv3"]
    assert all(q["cv_tailored"] for q in view["questions"] if q["id"] in view["cv_ids"])
    exp = next(s for s in view["plan"]["sections"] if s["name"] == "experience")
    assert exp["question_ids"][-3:] == ["cv1", "cv2", "cv3"]
    assert view["cv_ungrounded"] == ["cv3"] and view["cv_quotes"]["cv1"]


def test_prepare_with_an_accepted_bank_drafts_cv_questions_only(root: Path) -> None:
    c = make_client(root, Chats(StubChat(good_reply()), StubChat(_cv_reply())))
    slug = _accepted_job(c)
    r = prepare(c, slug)
    assert r.status_code == 200 and r.json()["need_job"] is False
    task = wait_task(c, r.json()["task"])
    assert task["parts"]["job"]["state"] == "skipped" and task["parts"]["cv"]["state"] == "done"
    view = c.get(f"/api/interviews/{slug}/{r.json()['name']}/prepare").json()
    assert view["job_source"] == "bank"


def _regenerated_reply() -> dict:
    """A second job draft whose wording differs from the bank's (good_reply), so the test can
    tell which set the editor shows."""
    reply = good_reply()
    for q in reply["questions"]:
        q["text"] = {lang: f"NEW {text}" for lang, text in q["text"].items()}
    return reply


def test_prepare_regenerate_replaces_the_bank_on_accept(root: Path) -> None:
    """#2067: "regenerate job questions" shows the NEW job draft in place of the bank's job
    questions (route A) — the bank stays in job.json until Accept, which then REPLACES it (it
    used to append, so the editor showed six job questions for a three-question regenerate)."""
    c = make_client(
        root, Chats(StubChat(good_reply()), StubChat(_regenerated_reply(), _cv_reply()))
    )
    slug = _accepted_job(c)
    bank = (job_folder(root, slug) / "job.json").read_text(encoding="utf-8")
    r = prepare(c, slug, regenerate_job=True)
    assert r.json()["need_job"] is True
    task = wait_task(c, r.json()["task"])
    assert task["parts"]["job"]["state"] == "done" and task["parts"]["cv"]["state"] == "done"
    name = r.json()["name"]
    view = c.get(f"/api/interviews/{slug}/{name}/prepare").json()
    job_qs = [q for q in view["questions"] if q["id"] not in view["cv_ids"]]
    assert [q["id"] for q in job_qs] == ["q1", "q2", "q3"]  # the new draft, not bank + draft
    assert all(q["text"]["en"].startswith("NEW ") for q in job_qs)
    assert view["replaces_bank"] == 3 and view["cv_ids"] == ["cv1", "cv2", "cv3"]
    placed = [qid for s in view["plan"]["sections"] for qid in s["question_ids"]]
    assert sorted(placed) == sorted(q["id"] for q in view["questions"])
    # until Accept the bank is untouched
    assert (job_folder(root, slug) / "job.json").read_text(encoding="utf-8") == bank
    out = c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=_editor(view)).json()
    assert out["job_written"] is True
    spec = load_json(JobSpec, job_folder(root, slug) / "job.json")
    assert [q.id for q in spec.questions] == ["q1", "q2", "q3"]
    assert all(q.text["en"].startswith("NEW ") for q in spec.questions)
    # the job page's own draft editor (old path) applies the same rule to a regenerate draft
    c2 = make_client(
        root / "b", Chats(StubChat(good_reply()), StubChat(_regenerated_reply(), _cv_reply()))
    )
    slug2 = _accepted_job(c2)
    wait_task(c2, prepare(c2, slug2, regenerate_job=True).json()["task"])
    draft = c2.get(f"/api/jobs/{slug2}/draft").json()
    assert draft["replaces_bank"] is True
    acc = c2.post(f"/api/jobs/{slug2}/draft/accept", json=editor_body(draft)).json()
    assert acc["accepted"] == ["q1", "q2", "q3"]
    spec2 = load_json(JobSpec, job_folder(root / "b", slug2) / "job.json")
    assert [q.text["en"][:4] for q in spec2.questions] == ["NEW "] * 3


def test_a_plain_job_draft_still_merges_into_the_bank(root: Path) -> None:
    """The old two-step "Generate" on the job page keeps its rule (append, renumber)."""
    c = make_client(root, Chats(StubChat(good_reply()), StubChat(good_reply())))
    slug = _accepted_job(c)
    task = c.post(f"/api/jobs/{slug}/generate", json={"target_minutes": 45, "n_questions": 3})
    wait_task(c, task.json())
    draft = c.get(f"/api/jobs/{slug}/draft").json()
    assert draft["replaces_bank"] is False
    acc = c.post(f"/api/jobs/{slug}/draft/accept", json=editor_body(draft)).json()
    assert acc["accepted"] == ["q4", "q5", "q6"] and acc["already_in_bank"] == 3


def test_one_part_failing_keeps_the_other_parts_draft(root: Path) -> None:
    # the job draft fails its checks twice (first + repair); the CV draft still lands (no job
    # requirements exist then, so this CV reply links none)
    unlinked = _cv_reply()
    for q in unlinked["questions"]:
        q["requirement_ids"] = []
    c = make_client(root, one_chat("not json", "still not json", unlinked))
    slug = new_job(c)
    r = prepare(c, slug)
    task = wait_task(c, r.json()["task"])
    assert task["state"] == "done" and task["parts"]["job"]["state"] == "error"
    assert task["parts"]["job"]["reasons"] and task["parts"]["cv"]["state"] == "done"
    folder = job_folder(root, slug) / "interviews" / r.json()["name"]
    assert (folder / prep.CV_DRAFT_FILE).is_file()
    assert not (job_folder(root, slug) / prep.DRAFT_FILE).exists()
    pl = c.get(f"/api/tasks/{task['id']}", headers={"X-UI-Lang": "pl"}).json()
    assert (
        pl["parts"]["job"]["messages"]
        and pl["parts"]["job"]["messages"] != pl["parts"]["job"]["reasons"]
    )
    # … and the other way round: the CV draft fails, the job draft is kept
    c2 = make_client(root / "b", one_chat(good_reply(), "nope", "nope"))
    slug2 = new_job(c2)
    t2 = wait_task(c2, prepare(c2, slug2).json()["task"])
    assert t2["state"] == "done" and t2["parts"]["job"]["state"] == "done"
    assert t2["parts"]["cv"]["state"] == "error"
    assert (job_folder(root / "b", slug2) / prep.DRAFT_FILE).is_file()


def test_both_parts_failing_fails_the_task(root: Path) -> None:
    c = make_client(root, one_chat("x", "x", "x", "x"))
    slug = new_job(c)
    task = wait_task(c, prepare(c, slug).json()["task"])
    assert task["state"] == "error" and task["reasons"]
    assert {p["state"] for p in task["parts"].values()} == {"error"}


@pytest.mark.parametrize(
    ("bad_kind", "name", "data"),
    [
        ("cv", "cv.exe", b"MZ not a document"),
        ("cv", "cv.txt", b"   \n "),
        ("cover_letter", "letter.txt", b"  "),
        ("previous_summary", "../summary.md", b"text"),
    ],
)
def test_a_refused_document_creates_nothing(
    root: Path, bad_kind: str, name: str, data: bytes
) -> None:
    c = make_client(root, one_chat(good_reply(), _cv_reply()))
    slug = new_job(c)
    docs = {
        "cv": ("cv", "cv.md", CV.encode()),
        "cover_letter": ("cover_letter", "l.txt", COVER.encode()),
    }
    docs[bad_kind] = (bad_kind, name, data)
    r = prepare(c, slug, docs=list(docs.values()))
    assert r.status_code == 422 and r.json()["field"] == bad_kind, r.text
    assert interviews(root, slug) == []  # no folder, not even a stage
    assert c.get("/api/workspace").json()["task"] is None  # no model run started


def test_a_scanned_pdf_cv_creates_nothing(root: Path, tmp_path: Path) -> None:
    c = make_client(root, one_chat(good_reply(), _cv_reply()))
    slug = new_job(c)
    pdf = write_scanned_pdf(tmp_path / "scan.pdf").read_bytes()
    r = prepare(c, slug, docs=[("cv", "scan.pdf", pdf)])
    assert r.status_code == 422 and r.json()["field"] == "cv"
    assert interviews(root, slug) == []


def test_prepare_refuses_before_anything_exists(root: Path) -> None:
    c = make_client(root, Chats(StubChat(good_reply()), StubChat(_cv_reply())))
    no_offer = new_job(c, offer=False)
    r = prepare(c, no_offer)
    assert r.status_code == 422 and "offer documents" in r.json()["error"]
    slug = _accepted_job(c)
    r = prepare(c, slug, docs=[])  # a bank, no CV, no regenerate: nothing to generate
    assert r.status_code == 422 and "nothing to generate" in r.json()["error"]
    pl = c.put(
        f"/api/jobs/{slug}/prepare",
        content=b"",
        headers={
            "X-Interview": quote(json.dumps({"candidate": "A", "files": []})),
            "X-UI-Lang": "pl",
        },
    )
    assert pl.json()["message"].startswith("nie ma czego generować")
    dup = prepare(c, slug, docs=[("cv", "a.md", b"x"), ("cv", "b.md", b"y")])
    assert dup.status_code == 422 and "each at most once" in dup.json()["error"]
    short = c.put(
        f"/api/jobs/{slug}/prepare",
        content=b"abc",
        headers={
            "X-Interview": quote(
                json.dumps(
                    {"candidate": "A", "files": [{"kind": "cv", "name": "c.md", "bytes": 9}]}
                )
            )
        },
    )
    assert short.status_code == 400 and "declared sizes" in short.json()["error"]
    assert interviews(root, slug) == []


def test_prepare_while_the_model_is_busy_creates_nothing(root: Path) -> None:
    import threading

    gate = threading.Event()

    class Slow(StubChat):
        def complete(self, *a, **kw):
            gate.wait(5)
            return super().complete(*a, **kw)

    c = make_client(root, Chats(Slow(good_reply())))
    slug = new_job(c)
    running = c.post(f"/api/jobs/{slug}/generate", json={"target_minutes": 45, "n_questions": 3})
    assert running.status_code == 200
    try:
        r = prepare(c, slug)
        assert r.status_code == 409 and interviews(root, slug) == []
    finally:
        gate.set()
    wait_task(c, running.json())


def test_create_only_takes_the_documents_and_runs_no_model(root: Path) -> None:
    c = make_client(root)  # no chat at all: a model call would fail the test
    slug = new_job(c, offer=False)
    docs = [("cv", "cv.md", CV.encode()), ("previous_summary", "s.md", SUMMARY.encode())]
    r = prepare(c, slug, docs=docs, generate=False)
    assert r.status_code == 200 and r.json()["task"] is None, r.text
    folder = job_folder(root, slug) / "interviews" / r.json()["name"]
    assert (folder / "docs" / "previous_summary.md").is_file() and (
        folder / "docs" / "cv.md"
    ).is_file()
    bad = prepare(
        c, slug, candidate="Other", docs=[("cover_letter", "x.exe", b"MZ")], generate=False
    )
    assert bad.status_code == 422 and bad.json()["field"] == "cover_letter"
    assert len(interviews(root, slug)) == 1


def test_the_page_badges_cv_questions_and_sends_one_request() -> None:
    static = Path(__file__).resolve().parent.parent / "src" / "recruiter_copilot" / "static"
    job = (static / "job.html").read_text(encoding="utf-8")
    js = (static / "workspace.js").read_text(encoding="utf-8")
    assert job.index('id="si1-prep"') < job.index('id="pv-generate"')  # SI1 before Generate
    assert 't("pv.only_chip")' in job and 't("pv.only_note")' in job  # badge + why (templates)
    assert 'uploadBundle(API + "/prepare"' in job and '"X-Interview"' in js
    assert "p.body.cv_ids = allQs().filter((q) => q.cv)" in job
    assert 'ivUrl(iv, "/prepare/accept")' in job and 'data-act="prep-review"' in job
    assert 'data-act-file="doc"' in job and 'data-act="info-refresh"' in job
    assert 'id="info-drop" role="button" tabindex="0"' in job


# ── the one editor's Accept: validated as one, split job ↔ interview ────────────────────────


def _prepared(root: Path) -> tuple[TestClient, str, str]:
    c = make_client(root, one_chat(good_reply(), _cv_reply()))
    slug = new_job(c)
    r = prepare(c, slug)
    wait_task(c, r.json()["task"])
    return c, slug, r.json()["name"]


def _editor(view: dict) -> dict:
    body = editor_body(view)
    body["cv_ids"] = list(view["cv_ids"])
    return body


def test_combined_accept_splits_job_and_interview(root: Path) -> None:
    c, slug, name = _prepared(root)
    view = c.get(f"/api/interviews/{slug}/{name}/prepare").json()
    body = _editor(view)
    by_id = {q["id"]: q for q in body["questions"]}
    by_id["q1"]["text"]["en"] = "Edited job question?"
    by_id["cv1"]["text"]["en"] = "Edited CV question?"
    by_id["cv1"]["ask_language"] = "en"
    r = c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["job_written"] is True and out["cv_questions"] == ["cv1", "cv2", "cv3"]
    spec = load_json(JobSpec, job_folder(root, slug) / "job.json")
    assert [q.id for q in spec.questions] == ["q1", "q2", "q3"]
    assert not any(q.cv_tailored for q in spec.questions)  # D28: no candidate data in the job
    assert spec.questions[0].text["en"] == "Edited job question?"
    assert all("cv" not in qid for s in spec.plan.sections for qid in s.question_ids)
    folder = job_folder(root, slug) / "interviews" / name
    session = load_json(Session, folder / "session.json")
    assert [q.id for q in session.questions] == ["q1", "q2", "q3", "cv1", "cv2", "cv3"]
    cv1 = next(q for q in session.questions if q.id == "cv1")
    assert cv1.cv_tailored and cv1.text["en"] == "Edited CV question?" and cv1.ask_language == "en"
    placed = [qid for s in session.plan.sections for qid in s.question_ids]
    assert sorted(placed) == sorted(q.id for q in session.questions)
    assert sum(s.minutes for s in session.plan.sections) == session.plan.target_minutes
    assert not (job_folder(root, slug) / prep.DRAFT_FILE).exists()  # both drafts archived
    assert not (folder / prep.CV_DRAFT_FILE).exists()
    assert list(job_folder(root, slug).glob("draft.accepted-*.json"))
    assert list(folder.glob("draft_cv.accepted-*.json"))
    # template from the job bank: no CV question to leave out; from the interview: the CV ones
    t = c.post(f"/api/jobs/{slug}/template", json={"name": "Base"}).json()
    assert t["left_out"] == []
    t2 = c.post(f"/api/interviews/{slug}/{name}/template", json={"name": "From iv"}).json()
    assert [x["id"] for x in t2["left_out"]] == ["cv1", "cv2", "cv3"]
    tpl = json.loads((root / "templates" / "from-iv.json").read_text(encoding="utf-8"))
    assert [q["id"] for q in tpl["questions"]] == ["q1", "q2", "q3"]


def test_cv_questions_never_become_job_questions(root: Path) -> None:
    c, slug, name = _prepared(root)
    body = _editor(c.get(f"/api/interviews/{slug}/{name}/prepare").json())
    body["cv_ids"] = []  # a page that "forgets" the badge: the server still knows its CV draft
    for q in body["questions"]:
        q.pop("cv_tailored", None)
    assert c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=body).status_code == 200
    spec = load_json(JobSpec, job_folder(root, slug) / "job.json")
    assert [q.id for q in spec.questions] == ["q1", "q2", "q3"]


def test_combined_accept_with_validator_errors_writes_nothing(root: Path) -> None:
    c, slug, name = _prepared(root)
    job_json = (job_folder(root, slug) / "job.json").read_text(encoding="utf-8")
    folder = job_folder(root, slug) / "interviews" / name
    session_json = (folder / "session.json").read_text(encoding="utf-8")
    body = _editor(c.get(f"/api/interviews/{slug}/{name}/prepare").json())
    body["questions"][0]["text"]["en"] = ""
    body["questions"][-1]["requirement_ids"] = ["r99"]
    r = c.post(
        f"/api/interviews/{slug}/{name}/prepare/accept", json=body, headers={"X-UI-Lang": "pl"}
    )
    assert r.status_code == 422
    assert r.json()["message"] == "szkic nie przeszedł kontroli — nic nie zapisano"
    assert any("questions[0]" in e for e in r.json()["errors"])
    assert any("r99" in e for e in r.json()["errors"]) and len(r.json()["messages"]) == len(
        r.json()["errors"]
    )
    assert (job_folder(root, slug) / "job.json").read_text(encoding="utf-8") == job_json
    assert (folder / "session.json").read_text(encoding="utf-8") == session_json
    assert (job_folder(root, slug) / prep.DRAFT_FILE).is_file()
    assert (folder / prep.CV_DRAFT_FILE).is_file()
    # refused while a cockpit serves the interview
    session_lock.acquire(folder)
    try:
        ok_body = _editor(c.get(f"/api/interviews/{slug}/{name}/prepare").json())
        assert (
            c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=ok_body).status_code == 409
        )
    finally:
        session_lock.release(folder)


def test_job_json_untouched_when_the_job_part_was_not_drafted_or_edited(root: Path) -> None:
    c = make_client(root, Chats(StubChat(good_reply()), StubChat(_cv_reply())))
    slug = _accepted_job(c)
    before = (job_folder(root, slug) / "job.json").read_text(encoding="utf-8")
    r = prepare(c, slug)
    wait_task(c, r.json()["task"])
    name = r.json()["name"]
    body = _editor(c.get(f"/api/interviews/{slug}/{name}/prepare").json())
    next(q for q in body["questions"] if q["id"] == "cv2")["text"]["en"] = "Only a CV edit?"
    out = c.post(f"/api/interviews/{slug}/{name}/prepare/accept", json=body).json()
    assert out["job_written"] is False
    assert (job_folder(root, slug) / "job.json").read_text(encoding="utf-8") == before
    session = load_json(Session, job_folder(root, slug) / "interviews" / name / "session.json")
    assert [q.id for q in session.questions][-3:] == ["cv1", "cv2", "cv3"]


def test_old_two_step_path_still_works(root: Path) -> None:
    c = make_client(root, Chats(StubChat(good_reply()), StubChat(_cv_reply())))
    slug = _accepted_job(c)  # job bank alone: generate → accept
    from test_workspace_app import _cv_put

    r = _cv_put(c, slug, {"candidate": "Old Path"}, CV.encode(), "cv.md")
    name = r.json()["name"]
    task = c.post(f"/api/interviews/{slug}/{name}/tailor", json={"n": 2}).json()
    assert wait_task(c, task)["state"] == "done"
    draft = c.get(f"/api/interviews/{slug}/{name}/cv-draft").json()["draft"]
    acc = c.post(
        f"/api/interviews/{slug}/{name}/cv-draft/accept", json={"questions": draft["questions"]}
    )
    assert acc.status_code == 200 and acc.json()["added"] == ["cv1", "cv2"]
    spec = load_json(JobSpec, job_folder(root, slug) / "job.json")
    assert not any(q.cv_tailored for q in spec.questions)


# ── the interview's other documents ─────────────────────────────────────────────────────────


def test_cover_letter_and_summary_add_replace_and_refusals(root: Path) -> None:
    c = make_client(root, Chats(StubChat(good_reply())))
    slug = _accepted_job(c)
    name = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Doc Example"}).json()["name"]
    folder = job_folder(root, slug) / "interviews" / name
    url = f"/api/interviews/{slug}/{name}/docs"
    r = c.put(f"{url}/cover_letter", content=COVER.encode(), headers={"X-Filename": "l.md"})
    assert r.status_code == 200 and (folder / "docs" / "cover_letter.md").is_file()
    r = c.put(f"{url}/cover_letter", content=b"Second letter.", headers={"X-Filename": "l2.txt"})
    assert r.status_code == 200
    assert not (folder / "docs" / "cover_letter.md").exists()  # replaced, not a -2 copy
    assert (folder / "docs" / "cover_letter.txt").read_text(encoding="utf-8") == "Second letter."
    bad = c.put(f"{url}/cover_letter", content=b"  ", headers={"X-Filename": "l3.txt"})
    assert bad.status_code == 422  # refused → the old one stays
    assert (folder / "docs" / "cover_letter.txt").read_text(encoding="utf-8") == "Second letter."
    s = c.put(f"{url}/previous_summary", content=SUMMARY.encode(), headers={"X-Filename": "s.md"})
    assert s.status_code == 200
    assert c.put(f"{url}/cv", content=b"x", headers={"X-Filename": "c.md"}).status_code == 404
    from recruiter_copilot.store import load_session

    loaded = load_session(folder)
    assert loaded.candidate.cover_letter == "Second letter." and "Screening" in (
        loaded.candidate.previous_summary
    )
    session_lock.acquire(folder)
    try:
        r = c.put(
            f"{url}/cover_letter",
            content=b"Third.",
            headers={"X-Filename": "l4.txt", "X-UI-Lang": "pl"},
        )
        assert r.status_code == 409 and "zastąp dokument" in r.json()["message"]
    finally:
        session_lock.release(folder)
    row = c.get(f"/api/jobs/{slug}").json()["interviews"][0]
    assert row["docs"] == {"cover_letter": True, "previous_summary": True}
    # candidate data stays in the interview: nothing in the job folder outside interviews/
    outside = [
        p for p in job_folder(root, slug).rglob("*") if "interviews" not in p.parts and p.is_file()
    ]
    assert not any("cover" in p.name or "summary" in p.name for p in outside)


def test_new_server_messages_have_a_polish_form() -> None:
    for m in [
        "this job has no info pack",
        "give the info pack as one file or as pasted text",
        "unknown document kind 'x'",
        "nothing to generate — add the CV for CV questions, or tick 'regenerate job questions'",
        "document kind 'cv': use cv, cover_letter or previous_summary, each at most once",
        "the model is busy with a prepare for job/iv — wait for it",
        "iv is being served by a cockpit (PID 7) — stop the cockpit, then refresh the info pack",
    ]:
        pl = ui_i18n.localize(m, "pl")
        assert ui_i18n.known(m) and pl != m and "{" not in pl, (m, pl)
    assert "przygotowanie rozmowy" in ui_i18n.localize(
        "the model is busy with a prepare for job/iv — wait for it", "pl"
    )

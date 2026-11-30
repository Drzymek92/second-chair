"""#2067 — the job page's prep-editor polish in a real browser (D29 notes, D14 notes).

Headless Chrome; every request is answered IN-PROCESS by the workspace app through FastAPI's
TestClient (no server, no port, no network), over a ``tmp_path`` workspace with synthetic documents
and stub chats. Skipped without Playwright or a Chrome/Chromium build (a dev-only tool).

Checks, in English and Polish: an interview row shows ONE review button for its state (a pending
job draft → "Review all questions"; only the row's CV draft → "Review tailored questions";
nothing pending → none); the one editor after "regenerate job questions" shows the new draft (not
bank + draft) under one "Accept replaces the N current job questions" notice.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import write_text_pdf
from fastapi.testclient import TestClient
from test_prep import CV, StubChat, _cv_reply, good_reply
from test_prepare_one_pass import _regenerated_reply, _styled_docx, prepare
from test_workspace_app import Chats, _accepted_job, _cv_put, make_client, wait_task

from recruiter_copilot import ui_i18n

sync_api = pytest.importorskip("playwright.sync_api")

ORIGIN = "http://sc-w35.test"
FORWARD = ("content-type", "x-ui-lang", "x-filename", "x-interview")
LOCALES = [("en-US", "en"), ("pl-PL", "pl")]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        launched = None
        for kwargs in ({}, {"channel": "chrome"}):
            try:
                launched = pw.chromium.launch(headless=True, **kwargs)
                break
            except Exception:  # noqa: BLE001 — no browser build: skip, not fail
                continue
        if launched is None:
            pytest.skip("no Chromium/Chrome build for Playwright on this machine")
        yield launched
        launched.close()


def open_job(browser, client: TestClient, slug: str, locale: str):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        req = route.request
        path = req.url[len(ORIGIN) :] or "/"
        headers = {k: v for k, v in req.headers.items() if k in FORWARD}
        r = client.request(req.method, path, content=req.post_data_buffer, headers=headers)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.goto(f"{ORIGIN}/job/{slug}")
    page.wait_for_selector("#interviews li")
    return ctx, page, errors


def row_buttons(page, name: str) -> list[str]:
    """The review buttons on one interview row (their data-act), in order."""
    sel = f'[data-iv-row="{name}"] button[data-act$="-review"]'
    return [b.get_attribute("data-act") for b in page.locator(sel).all()]


def _rows_in_every_state(root: Path) -> tuple[TestClient, str, str, str]:
    """A job with a bank; interview A has nothing pending, interview B a CV draft (tailor)."""
    c = make_client(
        root, Chats(StubChat(good_reply()), StubChat(_cv_reply()), StubChat(good_reply()))
    )
    slug = _accepted_job(c)
    a = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Row Plain"}).json()["name"]
    b = _cv_put(c, slug, {"candidate": "Row Tailored"}, CV.encode(), "cv.md").json()["name"]
    task = c.post(f"/api/interviews/{slug}/{b}/tailor", json={"n": 2}).json()
    assert wait_task(c, task)["state"] == "done"
    return c, slug, a, b


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_one_review_button_per_row_state(browser, tmp_path: Path, locale: str, lang: str) -> None:
    c, slug, plain, tailored = _rows_in_every_state(tmp_path / "ws")
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        assert row_buttons(page, plain) == []  # nothing pending
        assert row_buttons(page, tailored) == ["cv-review"]  # only this row's CV draft
        label = page.locator(f'[data-iv-row="{tailored}"] button[data-act="cv-review"]')
        assert label.inner_text().strip() == ui_i18n.text("iv.review_tailored", lang)
        assert not errors, errors
    finally:
        ctx.close()
    # a job draft is pending (job page "Generate"): every row → "Review all questions" only
    gen = c.post(f"/api/jobs/{slug}/generate", json={"target_minutes": 45, "n_questions": 3})
    assert wait_task(c, gen.json())["state"] == "done"
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        assert row_buttons(page, plain) == ["prep-review"]
        assert row_buttons(page, tailored) == ["prep-review"]  # its CV draft is in that editor
        label = page.locator(f'[data-iv-row="{plain}"] button[data-act="prep-review"]')
        assert label.inner_text().strip() == ui_i18n.text("pv.review", lang)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_info_pack_panel_after_a_docx_with_headings_and_a_pdf_without(
    browser, tmp_path: Path, locale: str, lang: str
) -> None:
    """#2067: Word headings → listed sections; a PDF (no headings) → the PDF guide."""
    c = make_client(tmp_path / "ws")
    slug = c.post("/api/jobs", json={"title": "Backend Developer", "primary": "en"}).json()["slug"]
    docx = _styled_docx(
        tmp_path / "pack.docx",
        [
            ("Heading 1", "Benefits"),
            ("", "Medical care."),
            ("Heading 2", "Remote"),
            ("", "2 days."),
        ],
    )
    pdf = write_text_pdf(tmp_path / "pack.pdf", ["Benefits", "Medical care.", "Remote: 2 days."])
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        page.set_input_files("#info-file", str(docx))
        page.wait_for_selector("#info-view ul.results li")
        assert page.locator("#info-view ul.results li").all_inner_texts() == ["Benefits", "Remote"]
        page.set_input_files("#info-file", str(pdf))
        page.wait_for_selector("#info-no-sections")
        guide = page.locator("#info-no-sections").inner_text().strip()
        assert guide == ui_i18n.text("info.no_sections_pdf", lang)
        page.fill("#info-paste", "Benefits only, no heading.")
        page.click("#info-paste-add")
        page.wait_for_function(
            "(want) => (document.getElementById('info-no-sections') || {}).textContent === want",
            arg=ui_i18n.text("info.no_sections", lang),
        )
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_regenerate_shows_the_new_draft_under_one_replace_notice(
    browser, tmp_path: Path, locale: str, lang: str
) -> None:
    c = make_client(
        tmp_path / "ws",
        Chats(StubChat(good_reply()), StubChat(_regenerated_reply(), _cv_reply())),
    )
    slug = _accepted_job(c)
    r = prepare(c, slug, regenerate_job=True)
    assert wait_task(c, r.json()["task"])["state"] == "done"
    name = r.json()["name"]
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        assert page.locator("#ed-replaces").is_hidden()  # no editor open: no notice
        page.click(f'[data-iv-row="{name}"] button[data-act="prep-review"]')
        page.wait_for_selector("#editor:not([hidden])")
        notice = page.locator("#ed-replaces")
        n3 = {"en": "3 questions", "pl": "3 pytania"}[lang]
        want = ui_i18n.text("pv.replaces_bank", lang).replace("{questions}", n3)
        assert notice.is_visible() and notice.inner_text().strip() == want
        values = page.eval_on_selector_all(
            "#ed-body textarea, #ed-body input[type=text]", "els => els.map((e) => e.value)"
        )
        bank_wording = "Opowiedz o swoim projekcie w Pythonie."
        assert f"NEW {bank_wording}" in values  # the new draft's wording …
        assert bank_wording not in values  # … and not the bank's beside it
        mode = page.locator("#ed-body p.mode").inner_text()
        assert mode.startswith(ui_i18n.text("pv.mode_regen", lang).split("{name}")[0])
        # the bank's own editor never shows the notice
        page.click("#ed-cancel")
        page.click('#draft-actions button[data-act="edit-bank"]')
        page.wait_for_selector("#editor:not([hidden])")
        assert page.locator("#ed-replaces").is_hidden()
        assert not errors, errors
    finally:
        ctx.close()

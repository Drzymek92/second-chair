"""#2375 / #2376 — the job page's candidate documents in a real browser (EN + PL).

Headless Chrome; every request is answered IN-PROCESS by the workspace app through FastAPI's
TestClient (no server, no port, no network), over a ``tmp_path`` workspace with synthetic
documents and no model (the CVs here are read by the rules). Skipped without Playwright or a
Chrome/Chromium build (a dev-only tool).

Checks: ONE candidate-documents zone with three slots, each showing its file once set, every
slot / offer document / interview document has a Remove that asks first (Cancel keeps it), the
controls are keyboard reachable, a CV-looking offer shows a warning with "Move to candidate
documents", the CV pre-fills "Candidate name" (never over a typed one), and the interview row shows
the title + the three documents together (the CV not in the action bar).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_cv_signals import CV_EN_CLASSIC, CV_PL_CLASSIC
from test_prep import OFFER
from test_prep_profile_dom import ORIGIN, browser, expected, open_job  # noqa: F401 — fixture
from test_prepare_one_pass import prepare
from test_workspace_app import BASE

from recruiter_copilot.config import Settings
from recruiter_copilot.workspace_app import create_workspace_app

pytest.importorskip("playwright.sync_api")

LOCALES = [("en-US", "en"), ("pl-PL", "pl")]


def _client(root: Path) -> tuple[TestClient, str]:
    app = create_workspace_app(Settings(), root, prep_chat_factory=lambda _api: None)
    c = TestClient(app, base_url=BASE)
    slug = c.post("/api/jobs", json={"title": "Data Engineer", "primary": "pl"}).json()["slug"]
    c.post(f"/api/jobs/{slug}/paste", json={"text": OFFER})
    return c, slug


def _file(name: str, text: str) -> dict:
    return {"name": name, "mimeType": "text/markdown", "buffer": text.encode()}


def _confirm(page, yes: bool) -> None:
    dlg = page.locator("dialog[open]")
    dlg.wait_for()
    dlg.locator('[data-act="yes"]' if yes else '[data-act="no"]').click()
    page.wait_for_selector("dialog", state="detached")


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_one_zone_three_slots_prefill_and_remove(
    browser, tmp_path: Path, locale, lang  # noqa: F811
) -> None:
    client, slug = _client(tmp_path / "ws")
    ctx, page, errors = open_job(browser, client, slug, locale)
    try:
        assert page.locator("#cand-drop").count() == 1
        assert page.locator("#cand-drop .slot").count() == 3
        assert page.locator("#cand-h").inner_text() == expected(lang, "cd.h")
        for sel in ("#iv-cv", "#iv-cover", "#iv-summary"):
            assert page.locator(sel).is_hidden()  # one zone, no stray pickers
        # keyboard: Tab reaches each slot's chooser; Enter opens the file chooser
        pick = page.locator('[data-slot-pick="cv"]')
        pick.focus()
        assert page.evaluate("() => document.activeElement.dataset.slotPick") == "cv"
        with page.expect_file_chooser() as fc:
            page.keyboard.press("Enter")
        fc.value.set_files(_file("jan_cv.md", CV_PL_CLASSIC))
        page.wait_for_selector('[data-slot-file="cv"]')
        assert page.locator('[data-slot-file="cv"]').inner_text() == "jan_cv.md"
        # #2376: the rules read the name; "Candidate name" is pre-filled, the note says so
        page.wait_for_function("() => document.getElementById('iv-candidate').value !== ''")
        assert page.input_value("#iv-candidate") == "Jan Testowy"
        found = page.locator("#cd-found").inner_text()
        assert "Jan Testowy · Starszy Inżynier Danych" in found and "{" not in found
        page.set_input_files("#iv-cover", _file("cover.md", "Szanowni Państwo"))
        assert page.locator('[data-slot-file="cover_letter"]').inner_text() == "cover.md"
        # Remove asks first: Cancel keeps the file, Remove clears the slot (and the suggestion)
        page.locator('[data-slot-remove="cv"]').click()
        _confirm(page, yes=False)
        assert page.locator('[data-slot-file="cv"]').count() == 1
        page.locator('[data-slot-remove="cv"]').click()
        _confirm(page, yes=True)
        assert page.locator('[data-slot-file="cv"]').count() == 0
        assert page.input_value("#iv-candidate") == ""  # the untouched suggestion goes with it
        assert page.evaluate("() => document.getElementById('iv-cv').files.length") == 0
        assert page.locator('[data-slot-file="cover_letter"]').count() == 1  # others stay
        assert not errors, errors
    finally:
        ctx.close()


def test_a_typed_name_is_never_overwritten(browser, tmp_path: Path) -> None:  # noqa: F811
    client, slug = _client(tmp_path / "ws")
    ctx, page, errors = open_job(browser, client, slug, "en-US")
    try:
        page.fill("#iv-candidate", "Typed By Recruiter")
        page.set_input_files("#iv-cv", _file("cv.md", CV_EN_CLASSIC))
        page.wait_for_function(
            "() => document.getElementById('cd-found').textContent.includes('John')"
        )
        assert page.input_value("#iv-candidate") == "Typed By Recruiter"
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_offer_remove_and_the_cv_looking_warning(
    browser, tmp_path: Path, locale, lang  # noqa: F811
) -> None:
    client, slug = _client(tmp_path / "ws")
    ctx, page, errors = open_job(browser, client, slug, locale)
    try:
        # a CV dropped as an offer: stored, then a warning that offers the move (nothing moved)
        page.set_input_files("#offer-files", _file("jan.md", CV_PL_CLASSIC))
        warn = page.locator('[data-cv-warn="jan.md"]')
        warn.wait_for()
        text = warn.inner_text()
        assert "Doświadczenie zawodowe" in text and "{" not in text
        assert expected(lang, "cvw.text", cues="").split("(")[0].strip() in text
        assert page.locator("#offer-docs li").count() == 2
        move = warn.locator("[data-offer-move]")
        assert move.inner_text().strip() == expected(lang, "cvw.move")
        move.click()
        _confirm(page, yes=False)  # Cancel: still an offer document
        assert page.locator("#offer-docs li").count() == 2
        move.click()
        _confirm(page, yes=True)
        page.wait_for_selector('[data-slot-file="cv"]')
        assert page.locator("#offer-docs li").count() == 1
        assert page.locator('[data-slot-file="cv"]').inner_text() == "jan.md"
        assert client.get(f"/api/jobs/{slug}").json()["cv_warnings"] == {}
        # every offer document has a Remove that asks first
        rm = page.locator("#offer-docs [data-offer-remove]")
        assert rm.count() == 1 and rm.inner_text().strip() == expected(lang, "doc.remove")
        rm.focus()
        page.keyboard.press("Enter")
        _confirm(page, yes=True)
        page.wait_for_function("() => !document.querySelector('#offer-docs [data-offer-remove]')")
        assert client.get(f"/api/jobs/{slug}").json()["spec"]["offer_docs"] == []
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_interview_row_title_and_three_documents(
    browser, tmp_path: Path, locale, lang  # noqa: F811
) -> None:
    client, slug = _client(tmp_path / "ws")
    r = prepare(
        client,
        slug,
        candidate="Jan Testowy",
        docs=[("cv", "cv.md", CV_PL_CLASSIC.encode()), ("cover_letter", "c.md", b"Dear team")],
        generate=False,
    )
    name = r.json()["name"]
    ctx, page, errors = open_job(browser, client, slug, locale)
    try:
        row = page.locator(f'[data-iv-row="{name}"]')
        assert row.locator("[data-iv-title]").inner_text() == "— Starszy Inżynier Danych"
        docs = row.locator(".cand-docs [data-row-doc]")
        assert docs.count() == 3
        assert row.locator('.cand-docs [data-row-doc="cv"] .slot-file').inner_text() == "cv.md"
        assert row.locator('.actions input[data-act-file="cv"]').count() == 0  # not in the bar
        assert row.locator('.cand-docs [data-act="doc-remove"]').count() == 2  # CV + cover letter
        # the empty summary slot: a keyboard-reachable picker
        picker = row.locator('[data-row-doc="previous_summary"] input[type="file"]')
        picker.focus()
        assert page.evaluate("() => document.activeElement.type") == "file"
        # Remove the CV: asks first, then the title goes with it and the CV slot offers a picker
        row.locator('[data-row-doc="cv"] [data-act="doc-remove"]').click()
        dlg = page.locator("dialog[open]")
        dlg.wait_for()
        assert expected(lang, "cd.remove_title", doc=expected(lang, "cd.cv")) in dlg.inner_text()
        _confirm(page, yes=True)
        page.wait_for_selector(
            f'[data-iv-row="{name}"] [data-row-doc="cv"] input[data-act-file="cv"]'
        )
        assert page.locator(f'[data-iv-row="{name}"] [data-iv-title]').count() == 0
        status = page.locator(f'[data-iv-status="{name}"]').inner_text()
        assert status == expected(lang, "cd.removed", doc=expected(lang, "cd.cv"))
        assert not errors, errors
    finally:
        ctx.close()

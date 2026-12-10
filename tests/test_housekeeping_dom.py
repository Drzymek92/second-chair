"""W6b (#2382 + #2380) in a real browser (headless Chrome), EN + PL: the top bar's running-
cockpit badge, the Interviews page's cockpit list with Open / Stop, the abandoned section with its
Delete… confirm (and the ``.serve.lock`` refusal), and the consent "who informed" pre-fill.

Every request is answered IN-PROCESS through FastAPI's TestClient (no server, no port); cockpit
children are fakes (``test_housekeeping.make``). Skipped without Playwright or a Chrome/Chromium
build (the pattern of ``test_navigation_dom.py``).
"""

from __future__ import annotations

import signal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_housekeeping import BASE, consent, make, with_transcript
from test_navigation_dom import browser, open_page, overflow  # noqa: F401 — browser = fixture

from recruiter_copilot import session_lock, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.config import Settings
from recruiter_copilot.models import Session as SessionModel
from recruiter_copilot.models import load_json
from recruiter_copilot.workspace_app import create_workspace_app

LANGS = [("en-US", "en"), ("pl-PL", "pl")]


def tx(key: str, lang: str, **kw) -> str:
    """The catalogue text as the page renders it (plural by ``n``, placeholders filled)."""
    v = ui_i18n.catalogue(lang)[key]
    if isinstance(v, dict):
        n = kw["n"]
        if lang == "en":
            form = "one" if n == 1 else "other"
        else:
            form = (
                "one"
                if n == 1
                else ("few" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "many")
            )
        v = v[form]
    return v.format(**kw)


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    gone = ws.create_interview(job, "Anna Nowak", "2026-12-01")  # abandoned: nothing at all
    few = with_transcript(ws.create_interview(job, "Łukasz Żak", "2026-12-02"), 2)  # abandoned
    done = with_transcript(ws.create_interview(job, "Celina Done", "2026-12-03"), 30)
    for f in (gone, few, done):
        consent(f)
    return {"root": root, "job": job.name, "gone": gone, "few": few, "done": done}


# ── the badge + the cockpit list with Open / Stop ───────────────────────────────────────────


@pytest.mark.parametrize("locale,lang", LANGS)
def test_badge_counts_running_cockpits_and_stop_clears_it(
    browser, workspace: dict, locale: str, lang: str  # noqa: F811
) -> None:
    client, procs_ = make(workspace["root"])
    job = workspace["job"]
    # nothing running: no badge, and the list says so
    ctx, page, errors = open_page(browser, client, "/interviews", locale)
    try:
        page.wait_for_selector("#cockpits .empty")
        assert page.locator("#cockpits .empty").inner_text() == tx("ck.none", lang)
        assert page.locator("#nav-cockpits").count() == 0
    finally:
        ctx.close()
    for f in (workspace["done"], workspace["gone"]):
        assert client.post(f"/api/interviews/{job}/{f.name}/cockpit").status_code == 200
    # every page's bar shows the count (here: the home)
    ctx, page, errors = open_page(browser, client, "/", locale)
    try:
        badge = page.locator("#nav-interviews #nav-cockpits")
        badge.wait_for()
        assert badge.locator("[aria-hidden=true]").inner_text() == "2"
        assert badge.get_attribute("title") == tx("nav.cockpits", lang, n=2)
        assert badge.locator(".sr-only").inner_text() == tx("nav.cockpits", lang, n=2)
        assert overflow(page) <= 0 and errors == [], errors
    finally:
        ctx.close()
    ctx, page, errors = open_page(browser, client, "/interviews", locale)
    try:
        page.wait_for_selector("#cockpits [data-cockpit]")
        items = page.locator("#cockpits [data-cockpit]")
        assert items.count() == 2
        first = items.nth(0)
        assert "Celina Done" in first.locator("h3").inner_text()
        open_link = first.locator("a.btn")
        assert open_link.inner_text() == tx("ck.open", lang)
        assert open_link.get_attribute("href") == f"http://127.0.0.1:8766/#lang={lang}"
        assert open_link.get_attribute("target") == "_blank"
        assert "port 8766" in first.locator(".meta").inner_text()
        stop = first.locator('[data-act="cockpit-stop"]')
        assert stop.inner_text() == tx("ck.stop", lang)
        stop.click()
        page.wait_for_selector("#ck-status.ok")
        assert page.locator("#ck-status").inner_text() == tx(
            "ck.stopped", lang, candidate="Celina Done"
        )
        assert procs_[0].signals == [signal.SIGINT]  # ONE SIGINT: the child exits
        assert page.locator("#cockpits [data-cockpit]").count() == 1
        page.wait_for_function(
            "document.querySelector('#nav-cockpits [aria-hidden=true]').textContent === '1'"
        )
        page.locator('#cockpits [data-act="cockpit-stop"]').click()
        page.wait_for_selector("#cockpits .empty")
        assert procs_[1].signals == [signal.SIGINT]
        page.wait_for_function("!document.querySelector('#nav-cockpits')")  # badge gone
        assert page.evaluate("document.activeElement.id") == "ck-h"
        assert overflow(page) <= 0 and errors == [], errors
    finally:
        ctx.close()


# ── the abandoned section + Delete… confirm ─────────────────────────────────────────────────


@pytest.mark.parametrize("locale,lang,width", [("en-US", "en", 1280), ("pl-PL", "pl", 390)])
def test_abandoned_section_deletes_only_after_the_confirm(
    browser, workspace: dict, locale: str, lang: str, width: int  # noqa: F811
) -> None:
    client, _ = make(workspace["root"])
    gone, few = workspace["gone"], workspace["few"]
    ctx, page, errors = open_page(browser, client, "/interviews", locale, width=width)
    try:
        page.wait_for_selector("#abandoned [data-abandoned-row]")
        rows = page.locator("#abandoned [data-abandoned-row]")
        assert [rows.nth(i).get_attribute("data-abandoned-row") for i in range(2)] == [
            f"{workspace['job']}/{few.name}",
            f"{workspace['job']}/{gone.name}",
        ]
        assert page.locator("#ab-lead").inner_text() == tx("ab.lead", lang, lines=5, n=1)
        meta = rows.nth(0).locator(".meta").inner_text()
        assert tx("ab.lines", lang, n=2) in meta and "Data Engineer" in meta
        assert tx("ab.no_transcript", lang) in rows.nth(1).locator(".meta").inner_text()
        # the table marks them too (its own rows and states unchanged)
        assert page.locator("#ivs [data-abandoned]").count() == 2
        assert page.locator("#ivs tbody tr").count() == 3
        files = ws.folder_file_count(gone)
        # Cancel: nothing goes
        rows.nth(1).locator('[data-act="delete"]').click()
        dlg = page.locator("dialog")
        body = dlg.locator("p").first.inner_text()
        assert body == tx(
            "ab.delete_body", lang, candidate="Anna Nowak", job="Data Engineer",
            date="2026-12-01", n=files,
        )  # fmt: skip
        assert dlg.locator(".path").inner_text() == f"{workspace['job']}/{gone.name}"
        assert dlg.locator('[data-act="yes"]').inner_text() == tx("iv.purge_confirm", lang)
        dlg.locator('[data-act="no"]').click()
        assert gone.is_dir()
        # the lock refusal: a cockpit took the folder after the page loaded
        session_lock.acquire(gone)
        try:
            rows.nth(1).locator('[data-act="delete"]').click()
            page.locator('dialog [data-act="yes"]').click()
            page.wait_for_selector("#ab-status.err")
            msg = page.locator("#ab-status").inner_text()
            assert gone.is_dir()
            if lang == "pl":
                assert "zatrzymaj ten kokpit" in msg
            else:
                assert "stop that cockpit, then purge" in msg
            # the page re-read the list: a served interview is not offered any more
            page.wait_for_function(
                "document.querySelectorAll('#abandoned [data-abandoned-row]').length === 1"
            )
        finally:
            session_lock.release(gone)
        # the cockpit is gone again: back in the section; confirmed → the purge removes it
        page.reload()
        page.wait_for_function(
            "document.querySelectorAll('#abandoned [data-abandoned-row]').length === 2"
        )
        page.locator(f'[data-abandoned-row$="{gone.name}"] [data-act="delete"]').click()
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_selector("#ab-status.ok")
        assert page.locator("#ab-status").inner_text() == tx(
            "ab.deleted", lang, candidate="Anna Nowak", date="2026-12-01", n=files
        )
        assert not gone.exists() and few.is_dir() and workspace["done"].is_dir()
        assert page.locator("#abandoned [data-abandoned-row]").count() == 1
        assert overflow(page) <= 0 and errors == [], errors
    finally:
        ctx.close()


def test_the_page_in_polish_leaves_no_english_and_no_placeholder(
    browser, workspace: dict  # noqa: F811
) -> None:
    client, _ = make(workspace["root"])
    client.post(f"/api/interviews/{workspace['job']}/{workspace['done'].name}/cockpit")
    en, pl = ui_i18n.catalogue("en"), ui_i18n.catalogue("pl")
    new = [
        k for k in en if k.startswith(("ck.", "ab.")) and isinstance(en[k], str) and en[k] != pl[k]
    ]
    ctx, page, errors = open_page(browser, client, "/interviews", "pl-PL", width=390)
    try:
        page.wait_for_selector("#cockpits [data-cockpit]")
        page.wait_for_selector("#abandoned [data-abandoned-row]")
        # at a phone width the items fold behind the toggle: the badge rides on it too
        badge = page.locator("#topbar-toggle #menu-cockpits")
        assert badge.is_visible() and badge.locator("[aria-hidden=true]").inner_text() == "1"
        assert badge.locator(".sr-only").inner_text() == tx("nav.cockpits", "pl", n=1)
        text = page.evaluate("document.body.innerText")
        left = [en[k] for k in new if len(en[k]) >= 5 and en[k] in text]
        assert not left, left
        assert "{" not in text and overflow(page) <= 0 and errors == [], errors
    finally:
        ctx.close()


# ── the consent "who informed" pre-fill (D18/D30) ───────────────────────────────────────────


def job_client(root: Path, name: str) -> TestClient:
    return TestClient(create_workspace_app(Settings(interviewer_name=name), root), base_url=BASE)


@pytest.mark.parametrize("locale,lang", LANGS)
def test_who_informed_starts_from_settings_and_keeps_what_was_typed(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    open_ = ws.create_interview(job, "Bo Open", "2026-12-02")  # no consent yet: row form
    recorded = ws.create_interview(job, "Ann Recorded", "2026-12-01")
    consent(recorded, by="Recruiter A")
    before = (recorded / "session.json").read_bytes()
    client = job_client(root, "Ola Rekruterka")
    ctx, page, errors = open_page(browser, client, f"/job/{job.name}", locale)
    try:
        top = page.locator("#iv-informed-by")
        page.wait_for_function("document.getElementById('iv-informed-by').value !== ''")
        assert top.input_value() == "Ola Rekruterka"
        label = page.locator("label[for=iv-informed-by]").inner_text()
        assert label == tx("iv.informed_by", lang)
        row = page.locator(f'[data-iv-row="{open_.name}"]')
        assert row.locator('[data-c="by"]').input_value() == "Ola Rekruterka"
        assert page.locator(f'[data-iv-row="{recorded.name}"] [data-c="by"]').count() == 0
        # typed values win, through a re-render (a language switch redraws the rows)
        top.fill("Someone Else")
        row.locator('[data-c="by"]').fill("Row Typed")
        page.evaluate("window.scPrefs.set({lang: 'pl'}); window.scPrefs.set({lang: 'en'})")
        page.evaluate("loadJob()")
        page.wait_for_selector(f'[data-iv-row="{open_.name}"]')
        assert top.input_value() == "Someone Else"
        assert row.locator('[data-c="by"]').input_value() == "Row Typed"
        # cleared by the recruiter = typed: it stays empty
        top.fill("")
        page.evaluate("loadJob()")
        page.wait_for_selector(f'[data-iv-row="{open_.name}"]')
        assert top.input_value() == ""
        # recording the row's consent sends what the field holds; the recorded one is untouched
        row.locator('[data-c="how"]').fill("verbal")
        row.locator('[data-c="agreed"]').check()
        row.locator('[data-act="consent"]').click()
        page.wait_for_selector(f'[data-iv-status="{open_.name}"].ok')
        saved = load_json(SessionModel, open_ / "session.json").consent
        assert saved.informed_by == "Row Typed" and saved.is_complete
        assert (recorded / "session.json").read_bytes() == before
        assert errors == [], errors
    finally:
        ctx.close()


def test_an_empty_settings_name_leaves_the_field_empty(
    browser, tmp_path: Path  # noqa: F811
) -> None:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Data Engineer")
    open_ = ws.create_interview(job, "Bo Open", "2026-12-02")
    ctx, page, errors = open_page(browser, job_client(root, ""), f"/job/{job.name}", "pl-PL")
    try:
        row = page.locator(f'[data-iv-row="{open_.name}"]')
        row.wait_for()
        assert page.locator("#iv-informed-by").input_value() == ""
        assert row.locator('[data-c="by"]').input_value() == ""
        assert errors == [], errors
    finally:
        ctx.close()

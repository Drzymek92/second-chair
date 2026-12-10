"""W6a (#2371) — the top bar, breadcrumbs, the new pages, rename and the cockpit's way back, in a
real browser (headless Chrome), EN + PL.

Every request is answered IN-PROCESS through FastAPI's TestClient (no server, no port, no
network) over a ``tmp_path`` workspace with synthetic names; the cockpit's ``/events`` socket is
stubbed. Skipped without Playwright or a Chrome/Chromium build (the pattern of
``test_settings_dom.py``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_workspace_app import BASE

from recruiter_copilot import procs, ui_i18n
from recruiter_copilot import templates as tpl
from recruiter_copilot import workspace as ws
from recruiter_copilot.config import Settings, load_settings
from recruiter_copilot.models import Consent, Languages, Question, load_json, save_json
from recruiter_copilot.models import Session as SessionModel
from recruiter_copilot.server import create_app
from recruiter_copilot.store import load_session
from recruiter_copilot.workspace_app import create_workspace_app

sync_api = pytest.importorskip("playwright.sync_api")

ORIGIN = "http://sc-nav.test"
FORWARD = ("content-type", "x-ui-lang")
NAV_IDS = ["nav-home", "nav-interviews", "nav-candidates", "nav-templates", "nav-settings"]
PAGES = {  # url → the top bar item marked as the current page
    "/": "nav-home",
    "/interviews": "nav-interviews",
    "/candidates": "nav-candidates",
    "/templates": "nav-templates",
    "/settings": "nav-settings",
    "/job/data-engineer": "nav-home",  # a job is part of "Jobs & interview packages"
}
WS_STUB = """
window.__ws = [];
window.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 1; window.__ws.push(this); }
  send() {} close() {}
};
"""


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


def _consent(folder: Path) -> None:
    session = load_json(SessionModel, folder / "session.json")
    session.consent = Consent("Recruiter A", "2026-12-01T10:00:00+00:00", "verbal", True)
    save_json(session, folder / "session.json")


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    """Two jobs, three interviews (one with a report), one template — all synthetic."""
    root = tmp_path / "ws"
    de = ws.create_job(root, "Data Engineer")
    be = ws.create_job(root, "Backend Developer")
    a = ws.create_interview(de, "Anna Nowak", "2026-11-03")
    b = ws.create_interview(be, "Anna Nowak", "2026-12-04")
    c = ws.create_interview(de, "Łukasz Żak", "2026-12-02")
    for f in (a, b):
        _consent(f)
    (b / "transcript.json").write_text("{}", encoding="utf-8")
    (a / "report_20261103.html").write_text("<p>synthetic</p>", encoding="utf-8")
    tpl.save_template(
        root, "Backend base", [Question(id="q1", text={"en": "Walk me through a project."})],
        Languages(primary="en"),
    )  # fmt: skip
    return {"root": root, "folders": {"a": a, "b": b, "c": c}}


def open_page(browser, client: TestClient, url: str, locale: str = "en-US", width: int = 1280):
    ctx = browser.new_context(viewport={"width": width, "height": 860}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        req = route.request
        path = req.url[len(ORIGIN) :] or "/"
        all_headers = req.all_headers()
        headers = {k: v for k, v in all_headers.items() if k in FORWARD}
        if all_headers.get("origin") == ORIGIN:  # the page's origin → the app's loopback one
            headers["origin"] = BASE
        r = client.request(req.method, path, content=req.post_data_buffer, headers=headers)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.goto(ORIGIN + url)
    page.wait_for_selector("#topbar .topbar")
    return ctx, page, errors


def ws_client(root: Path) -> TestClient:
    return TestClient(create_workspace_app(Settings(), root), base_url=BASE)


def overflow(page) -> int:
    return page.evaluate("document.documentElement.scrollWidth - window.innerWidth")


# ── the top bar on every page ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("pl-PL", "pl")])
def test_one_top_bar_on_every_page_with_the_right_item_marked(
    browser, workspace: dict, locale: str, lang: str
) -> None:
    client = ws_client(workspace["root"])
    for url, active in PAGES.items():
        ctx, page, errors = open_page(browser, client, url, locale)
        try:
            bar = page.locator("#topbar nav.topbar")
            assert bar.count() == 1, url
            ids = page.eval_on_selector_all("#topbar-menu a", "els => els.map((e) => e.id)")
            assert ids == NAV_IDS, url
            current = page.eval_on_selector_all(
                "#topbar [aria-current='page']", "els => els.map((e) => e.id)"
            )
            assert current == [active], (url, current)
            labels = page.locator("#topbar-menu a").all_inner_texts()
            assert labels == [
                ui_i18n.text(k, lang)
                for k in ("nav.home", "nav.interviews", "nav.candidates", "nav.templates")
            ] + [ui_i18n.text("nav.settings", lang)], url
            assert page.locator("#topbar-toggle").is_hidden()  # wide: the items are inline
            assert page.locator("#nav-settings").is_visible()
            assert overflow(page) <= 0, url
            assert errors == [], (url, errors)
        finally:
            ctx.close()


def test_the_bar_folds_into_a_menu_at_390(browser, workspace: dict) -> None:
    client = ws_client(workspace["root"])
    for url in ("/", "/interviews", "/job/data-engineer"):
        ctx, page, errors = open_page(browser, client, url, "pl-PL", width=390)
        try:
            toggle = page.locator("#topbar-toggle")
            assert toggle.is_visible() and toggle.get_attribute("aria-expanded") == "false"
            assert toggle.inner_text() == ui_i18n.text("nav.menu", "pl")
            assert page.locator("#nav-interviews").is_hidden()
            toggle.click()
            assert toggle.get_attribute("aria-expanded") == "true"
            assert all(page.locator(f"#{i}").is_visible() for i in NAV_IDS)
            assert page.evaluate("document.activeElement.id") == "nav-home"  # focus moves in
            box = page.locator("#nav-candidates").bounding_box()
            assert box and box["height"] >= 44 and box["x"] + box["width"] <= 390  # a tap target
            page.keyboard.press("Escape")
            assert toggle.get_attribute("aria-expanded") == "false"
            assert page.locator("#nav-interviews").is_hidden()
            assert page.evaluate("document.activeElement.id") == "topbar-toggle"
            assert overflow(page) <= 0, url
            toggle.click()
            page.locator("#nav-candidates").click()
            page.wait_for_url(ORIGIN + "/candidates")
            page.wait_for_selector("#cands [data-cand]")
            assert errors == [], errors
        finally:
            ctx.close()


# ── breadcrumbs ─────────────────────────────────────────────────────────────────────────────


def test_breadcrumbs_on_the_job_page_and_at_one_interview(browser, workspace: dict) -> None:
    client = ws_client(workspace["root"])
    ctx, page, errors = open_page(browser, client, "/job/data-engineer")
    try:
        page.wait_for_selector("#crumbs li")
        crumbs = page.locator("#crumbs li").all_inner_texts()
        assert crumbs == ["Workspace", "Data Engineer"]
        assert page.locator("#crumbs li").last.get_attribute("aria-current") == "page"
        assert page.locator("#crumbs a").first.get_attribute("href") == "/"
        name = workspace["folders"]["c"].name
        page.goto(f"{ORIGIN}/job/data-engineer?iv={name}")
        page.wait_for_selector("#crumbs li:nth-child(3)")
        crumbs = page.locator("#crumbs li").all_inner_texts()
        assert crumbs[:2] == ["Workspace", "Data Engineer"]
        assert crumbs[2].endswith("2026-12-02 · Łukasz Żak")
        assert page.locator("#crumbs a").nth(1).get_attribute("href") == "/job/data-engineer"
        assert page.locator(f'[data-iv-row="{name}"]').get_attribute("class") == "item focus"
        assert errors == [], errors
    finally:
        ctx.close()


# ── the new pages ───────────────────────────────────────────────────────────────────────────


def test_interviews_page_lists_newest_first_and_renames(browser, workspace: dict) -> None:
    root = workspace["root"]
    client = ws_client(root)
    ctx, page, errors = open_page(browser, client, "/interviews")
    try:
        page.wait_for_selector("#ivs tbody tr")
        rows = page.locator("#ivs tbody tr")
        assert rows.count() == 3
        dates = [rows.nth(i).locator("td").nth(2).inner_text() for i in range(3)]
        assert dates == ["2026-12-04", "2026-12-02", "2026-11-03"]
        states = page.locator("#ivs [data-state]").all_inner_texts()
        assert states == ["captured", "prepared", "analysed"]
        heads = page.locator("#ivs thead th").all_text_contents()  # (shown upper-cased by CSS)
        assert heads == ["Job", "Candidate", "Date", "State", "Reports", "Actions"]
        last = rows.nth(2)
        assert last.locator("a[target=_blank]").inner_text() == "report_20261103.html"
        c = workspace["folders"]["c"]
        open_job = rows.nth(1).locator("a.btn")
        assert open_job.get_attribute("href") == f"/job/data-engineer?iv={c.name}"
        # no consent → no cockpit; the reason is said
        assert rows.nth(1).locator('[data-act="cockpit"]').is_disabled()
        # rename: the dialog, its D18 note, then the row and the folder change
        rows.nth(1).locator('[data-act="rename"]').click()
        dlg = page.locator("dialog")
        assert dlg.is_visible() and "D18" in dlg.locator("#pd-note").inner_text()
        assert page.locator("#pd-input").input_value() == "Łukasz Żak"
        page.fill("#pd-input", "   ")
        dlg.locator('[data-act="yes"]').click()
        assert dlg.locator("#pd-err").inner_text() == ui_i18n.text("rn.need_name", "en")
        page.fill("#pd-input", "Lukasz Zak-Nowy")
        dlg.locator('[data-act="yes"]').click()
        page.wait_for_selector("#ivs-status.ok")
        assert "2026-12-02_lukasz-zak-nowy" in page.locator("#ivs-status").inner_text()
        assert page.locator("#ivs tbody tr").nth(1).locator("td").nth(1).inner_text() == (
            "Lukasz Zak-Nowy"
        )
        assert (c.parent / "2026-12-02_lukasz-zak-nowy").is_dir() and not c.exists()
        assert page.evaluate("document.activeElement.dataset.act") == "rename"
        # a collision is refused with the server's sentence, nothing moves
        (c.parent / "2026-12-02_anna-nowak").mkdir()  # the target name is taken
        page.locator("#ivs tbody tr").nth(1).locator('[data-act="rename"]').click()
        page.fill("#pd-input", "Anna Nowak")
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_selector("#ivs-status.err")
        assert "already exists" in page.locator("#ivs-status").inner_text()
        assert (c.parent / "2026-12-02_lukasz-zak-nowy").is_dir()
        assert errors == [], errors
    finally:
        ctx.close()


def test_rename_from_the_job_page_row(browser, workspace: dict) -> None:
    client = ws_client(workspace["root"])
    a = workspace["folders"]["a"]
    ctx, page, errors = open_page(browser, client, f"/job/data-engineer?iv={a.name}", "pl-PL")
    try:
        row = page.locator(f'[data-iv-row="{a.name}"]')
        row.wait_for()
        row.locator("details").filter(has=page.locator('[data-act="rename"]')).locator(
            "summary"
        ).click()
        row.locator('[data-act="rename"]').click()
        assert page.locator("#pd-title").inner_text() == ui_i18n.text("rn.title", "pl")
        page.fill("#pd-input", "Anna Nowak-Kowalska")
        page.locator('dialog [data-act="yes"]').click()
        new = "2026-11-03_anna-nowak-kowalska"
        page.wait_for_selector(f'[data-iv-status="{new}"].ok')
        assert page.evaluate("window.location.search") == f"?iv={new}"
        crumbs = page.locator("#crumbs li").all_inner_texts()
        assert crumbs[0] == "Obszar roboczy" and crumbs[2].endswith("Anna Nowak-Kowalska")
        moved = a.parent / new
        session = load_json(SessionModel, moved / "session.json")
        assert session.consent.informed_by == "Recruiter A"  # the record as it was (D18)
        assert (moved / "report_20261103.html").is_file()
        assert errors == [], errors
    finally:
        ctx.close()


def test_candidates_page_groups_across_jobs(browser, workspace: dict) -> None:
    client = ws_client(workspace["root"])
    ctx, page, errors = open_page(browser, client, "/candidates", "pl-PL")
    try:
        page.wait_for_selector("#cands [data-cand]")
        cards = page.locator("#cands [data-cand]")
        assert [cards.nth(i).get_attribute("data-cand") for i in range(2)] == [
            "anna-nowak",
            "lukasz-zak",
        ]
        anna = cards.nth(0)
        assert anna.locator("h2").inner_text() == "Anna Nowak"
        assert anna.locator(".meta").inner_text() == "2 rozmowy · 2 stanowiska · 1 raport"
        assert anna.locator("tbody tr").count() == 2
        assert anna.locator("a[target=_blank]").inner_text() == "report_20261103.html"
        assert anna.locator("tbody tr").first.locator("a").first.get_attribute("href") == (
            f"/job/backend-developer?iv={workspace['folders']['b'].name}"
        )
        assert errors == [], errors
    finally:
        ctx.close()


def test_templates_page_lists_shows_and_deletes(browser, workspace: dict) -> None:
    root = workspace["root"]
    client = ws_client(root)
    ctx, page, errors = open_page(browser, client, "/templates")
    try:
        item = page.locator('#templates li[data-tpl="backend-base"]')
        item.wait_for()
        item.locator('[data-act="show"]').click()
        page.wait_for_selector(".tpl-qs li")
        assert item.locator(".tpl-qs li").inner_text() == "Walk me through a project."
        item.locator('[data-act="delete"]').click()
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_selector("#tpl-status.ok")
        assert not (root / "templates" / "backend-base.json").exists()
        assert page.locator("#templates .empty").is_visible()
        # the home keeps a count + link only
        page.goto(ORIGIN + "/")
        page.wait_for_selector("#home-tpl-link")
        assert page.locator("#home-tpl-link").get_attribute("href") == "/templates"
        assert page.locator("#templates li").count() == 0
        assert errors == [], errors
    finally:
        ctx.close()


def test_the_new_pages_in_polish_leave_no_english(browser, workspace: dict) -> None:
    client = ws_client(workspace["root"])
    en, pl = ui_i18n.catalogue("en"), ui_i18n.catalogue("pl")
    new = [
        k
        for k in en
        if k.startswith(("nav.", "ivs.", "cands.", "tpls.", "ivstate.", "rn.", "col."))
        and isinstance(en[k], str)
        and en[k] != pl[k]
    ]
    for url in ("/interviews", "/candidates", "/templates"):
        ctx, page, errors = open_page(browser, client, url, "pl-PL", width=390)
        try:
            page.wait_for_function("!document.body.innerText.includes('Wczytywanie')")
            text = page.evaluate("document.body.innerText")
            left = [en[k] for k in new if len(en[k]) >= 6 and en[k] in text]
            assert not left, (url, left)
            assert "{" not in text, url
            assert overflow(page) <= 0, url
            assert errors == [], errors
        finally:
            ctx.close()


# ── the cockpit's way back ──────────────────────────────────────────────────────────────────


def open_cockpit(browser, client: TestClient, locale: str = "en-US"):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :] or "/"
        r = client.request(route.request.method, path)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.add_init_script(WS_STUB)
    page.goto(ORIGIN + "/")
    return ctx, page, errors


@pytest.mark.parametrize("consented", [True, False])
def test_the_cockpit_links_back_only_when_opened_from_a_home(
    browser, workspace: dict, tmp_path: Path, consented: bool
) -> None:
    folder = workspace["folders"]["a" if consented else "c"]
    settings = load_settings(env_file=tmp_path / "none")
    session = load_session(folder)
    host = "#home-nav" if consented else "#gate-home-nav"
    home = TestClient(
        create_app(settings, session, session_dir=folder, home_url=procs.home_url(8765))
    )
    ctx, page, errors = open_cockpit(browser, home)
    try:
        page.wait_for_selector(f"{host} a")
        links = page.locator(f"{host} a")
        assert links.count() == 2
        assert links.nth(0).get_attribute("href") == "http://127.0.0.1:8765/"
        assert links.nth(1).get_attribute("href") == (
            f"http://127.0.0.1:8765/job/data-engineer?iv={folder.name}"
        )
        assert page.locator(f"{host} li").all_inner_texts() == [
            "Workspace",
            "Data Engineer",
            "Cockpit",
        ]
        assert errors == [], errors
    finally:
        ctx.close()
    # standalone (`serve <folder>` by hand): no home → no link anywhere, never a dead one
    alone = TestClient(create_app(settings, session, session_dir=folder))
    ctx, page, errors = open_cockpit(browser, alone)
    try:
        page.wait_for_selector("#app:not([hidden]), #gate:not([hidden])")
        page.wait_for_load_state("networkidle")
        assert page.locator("#home-nav").is_hidden() and page.locator("#gate-home-nav").is_hidden()
        assert page.locator(".home-nav a").count() == 0
        assert errors == [], errors
    finally:
        ctx.close()

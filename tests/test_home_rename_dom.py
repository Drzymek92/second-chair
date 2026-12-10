"""G39 (2026-12-09) — the workspace HOME's interview rows carry the Rename… action (the W6a
dialog and route), EN + PL, in headless Chrome over an in-process TestClient (the pattern of
``test_navigation_dom.py``, whose fixtures this reuses). Synthetic names; no server, no network."""

from __future__ import annotations

from pathlib import Path

from test_navigation_dom import (  # noqa: F401 — the fixtures are used by name
    browser,
    open_page,
    overflow,
    workspace,
    ws_client,
)

from recruiter_copilot import session_lock, ui_i18n
from recruiter_copilot.models import Session as SessionModel
from recruiter_copilot.models import load_json


def _row(page, folder: Path):
    return page.locator(f'[data-iv-row="data-engineer/{folder.name}"]')


def test_home_row_rename_en(browser, workspace: dict) -> None:  # noqa: F811
    client = ws_client(workspace["root"])
    c = workspace["folders"]["c"]  # Łukasz Żak, 2026-12-02, data-engineer, no consent
    ctx, page, errors = open_page(browser, client, "/")
    try:
        row = _row(page, c)
        row.wait_for()
        heads = page.locator("table.iv").first.locator("thead th").all_text_contents()
        assert heads[-1] == "Actions"
        btn = row.locator('[data-act="rename"]')
        assert btn.inner_text() == ui_i18n.text("iv.rename", "en")
        btn.click()
        dlg = page.locator("dialog")
        assert dlg.is_visible() and page.locator("#pd-input").input_value() == "Łukasz Żak"
        assert "D18" in dlg.locator("#pd-note").inner_text()
        page.fill("#pd-input", "  ")
        dlg.locator('[data-act="yes"]').click()
        assert dlg.locator("#pd-err").inner_text() == ui_i18n.text("rn.need_name", "en")
        page.fill("#pd-input", "Lukasz Zak-Nowy")
        dlg.locator('[data-act="yes"]').click()
        page.wait_for_selector("#home-status.ok")
        new = "2026-12-02_lukasz-zak-nowy"
        assert new in page.locator("#home-status").inner_text()
        assert _row(page, type("F", (), {"name": new})).locator("td").nth(1).inner_text() == (
            "Lukasz Zak-Nowy"
        )
        assert (c.parent / new).is_dir() and not c.exists()
        assert page.evaluate("document.activeElement.dataset.act") == "rename"
        # a taken folder name: the server's sentence, nothing moves
        (c.parent / "2026-12-02_anna-nowak").mkdir()
        _row(page, type("F", (), {"name": new})).locator('[data-act="rename"]').click()
        page.fill("#pd-input", "Anna Nowak")
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_selector("#home-status.err")
        assert "already exists" in page.locator("#home-status").inner_text()
        assert (c.parent / new).is_dir()
        assert errors == [], errors
    finally:
        ctx.close()


def test_home_row_rename_pl_and_a_served_interview_is_disabled(
    browser, workspace: dict  # noqa: F811
) -> None:
    client = ws_client(workspace["root"])
    a, c = workspace["folders"]["a"], workspace["folders"]["c"]
    session_lock.acquire(c)  # a live cockpit (this process) holds Łukasz's interview
    ctx, page, errors = open_page(browser, client, "/", "pl-PL")
    try:
        _row(page, c).wait_for()
        assert _row(page, c).locator('[data-act="rename"]').is_disabled()
        heads = page.locator("table.iv").first.locator("thead th").all_text_contents()
        assert heads[-1] == ui_i18n.text("col.actions", "pl")
        _row(page, a).locator('[data-act="rename"]').click()
        assert page.locator("#pd-title").inner_text() == ui_i18n.text("rn.title", "pl")
        page.fill("#pd-input", "Anna Nowak-Kowalska")
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_selector("#home-status.ok")
        new = "2026-11-03_anna-nowak-kowalska"
        assert new in page.locator("#home-status").inner_text()
        assert page.locator("#home-status").inner_text() == ui_i18n.text("rn.done", "pl").format(
            name="Anna Nowak-Kowalska", folder=new
        )
        moved = a.parent / new
        assert load_json(SessionModel, moved / "session.json").consent.informed_by == "Recruiter A"
        assert (moved / "report_20261103.html").is_file()
        assert errors == [], errors
    finally:
        session_lock.release(c)
        ctx.close()


def test_home_with_the_actions_column_fits_a_phone(browser, workspace: dict) -> None:  # noqa: F811
    client = ws_client(workspace["root"])
    ctx, page, errors = open_page(browser, client, "/", "pl-PL", width=390)
    try:
        page.wait_for_selector('[data-act="rename"]')
        assert overflow(page) <= 0
        assert errors == [], errors
    finally:
        ctx.close()

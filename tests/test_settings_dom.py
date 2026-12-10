"""#2372 — the Settings page in a real browser (headless Chrome), EN + PL.

Every request is answered IN-PROCESS by the workspace app through FastAPI's TestClient (no
server, no port, no network) over a ``tmp_path`` workspace; the config dir is the suite's temp
one (``conftest.isolated_config_dir``). DUMMY keys only. Skipped without Playwright or a
Chrome/Chromium build.

Checks: the page in English and Polish with nothing left untranslated; every control reachable
by keyboard; a typed key is never echoed back (inputs empty after Save, not in the DOM, not in
localStorage, the reply says only "set"); an environment key shows as such with its field
disabled; Forget via the dialog; the interface-language select is the Display control's pref.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_workspace_app import BASE

from recruiter_copilot import ui_i18n
from recruiter_copilot.config import KEYS_FILE, Settings, load_settings
from recruiter_copilot.workspace_app import create_workspace_app

sync_api = pytest.importorskip("playwright.sync_api")

ORIGIN = "http://sc-settings.test"
FORWARD = ("content-type", "x-ui-lang")
DUMMY = "sk-test-DUMMY-dom-not-a-real-key-0004"
PREFS_KEY = "recruiter-copilot.cockpit.prefs"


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


def open_settings(browser, client: TestClient, locale: str, width: int = 1280):
    ctx = browser.new_context(viewport={"width": width, "height": 900}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    sent: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        req = route.request
        path = req.url[len(ORIGIN) :] or "/"
        all_headers = req.all_headers()
        headers = {k: v for k, v in all_headers.items() if k in FORWARD}
        # the page's own origin, as the browser sent it, mapped onto the app's loopback origin
        # (the strict settings rule then sees a matching Origin; a missing one would be refused)
        if all_headers.get("origin") == ORIGIN:
            headers["origin"] = BASE
        if req.post_data_buffer:
            sent.append(req.post_data_buffer.decode("utf-8", "replace"))
        r = client.request(req.method, path, content=req.post_data_buffer, headers=headers)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.goto(f"{ORIGIN}/settings")
    page.wait_for_function(ROUTES_READY)
    return ctx, page, errors, sent


# W3b: the run-mode table is drawn and the model listing has answered
ROUTES_READY = (
    "document.querySelectorAll('#routes-body tr').length > 0 && "
    "!document.getElementById('models-note').textContent.includes('…')"
)


def client_for(tmp_path: Path, settings: Settings | None = None) -> TestClient:
    s = settings if settings is not None else load_settings(environ={})
    return TestClient(create_workspace_app(s, tmp_path / "ws"), base_url=BASE)


def en_only() -> list[str]:
    en, pl = ui_i18n.catalogue("en"), ui_i18n.catalogue("pl")
    return sorted(
        v
        for k, v in en.items()
        if isinstance(v, str) and "{" not in v and len(v) >= 12 and pl[k] != v
    )


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("pl-PL", "pl")])
def test_the_page_in_both_languages_and_a_key_is_never_echoed(
    browser, tmp_path: Path, isolated_config_dir: Path, locale: str, lang: str
) -> None:
    client = client_for(tmp_path)
    ctx, page, errors, sent = open_settings(browser, client, locale)
    try:
        assert page.locator("h1").inner_text() == ui_i18n.text("sp.h1", lang)
        assert page.locator("#state-anthropic").inner_text() == ui_i18n.text(
            "sp.key_state.none", lang
        )
        # W3b: local only by default — the radio says so and every row runs here
        assert page.locator('input[name="run-mode"][value="local"]').is_checked()
        assert page.locator("#routes-body tr").count() == 6  # W4b: + pl_wording
        text = page.evaluate("document.body.innerText")
        if lang == "pl":
            left = [s for s in en_only() if s in text]
            assert not left, left
        assert not re.findall(r"\{[a-z_]+\}", text)
        assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
        # type a key, tick Remember, save with the keyboard
        page.fill("#key-anthropic", DUMMY)
        page.check("#remember-anthropic")
        page.fill("#interviewer", "Ann Recruiter")
        page.focus("#save")
        page.keyboard.press("Enter")
        page.wait_for_function("document.getElementById('save-status').className.includes('ok')")
        assert page.locator("#key-anthropic").input_value() == ""  # never echoed back
        assert page.locator("#state-anthropic").inner_text() == ui_i18n.text(
            "sp.key_state.remembered", lang
        )
        assert DUMMY not in page.content() and DUMMY not in page.evaluate("document.body.innerText")
        storage = page.evaluate("JSON.stringify(Object.assign({}, window.localStorage))")
        assert DUMMY not in storage
        assert any(DUMMY in body for body in sent)  # it went to the server once, in the PUT
        view = client.get("/api/settings")
        assert DUMMY not in view.text and view.json()["keys"]["anthropic"]["source"] == "remembered"
        assert (isolated_config_dir / KEYS_FILE).is_file()
        assert view.json()["fields"]["interviewer_name"]["value"] == "Ann Recruiter"
        # a reload shows the same: set, remembered, empty input
        page.reload()
        page.wait_for_function(ROUTES_READY)
        assert page.locator("#key-anthropic").input_value() == ""
        assert page.locator("#remember-anthropic").is_checked()
        assert page.locator("#interviewer").input_value() == "Ann Recruiter"
        # Forget, through the confirm dialog
        page.click('[data-forget="anthropic"]')
        page.locator('dialog [data-act="yes"]').click()
        page.wait_for_function(
            "document.getElementById('save-status').textContent.length > 0 && "
            "!document.querySelector('dialog')"
        )
        assert page.locator("#state-anthropic").inner_text() == ui_i18n.text(
            "sp.key_state.none", lang
        )
        assert not (isolated_config_dir / KEYS_FILE).exists()
        assert page.locator('[data-forget="anthropic"]').is_disabled()
        assert not errors, errors
    finally:
        ctx.close()


def test_every_control_is_reachable_by_keyboard(browser, tmp_path: Path) -> None:
    ctx, page, errors, _sent = open_settings(browser, client_for(tmp_path), "en-US")
    try:
        page.locator("h1").click()  # start from the top of the page
        seen: list[str] = []
        for _ in range(40):
            page.keyboard.press("Tab")
            seen.append(
                page.evaluate("document.activeElement.id || document.activeElement.tagName")
            )
        want = [
            "key-anthropic",
            "remember-anthropic",
            "key-openai",
            "remember-openai",
            "interviewer",
            "sp-primary",
            "sp-secondary",
            "sp-assess",
            "keep-audio",
            "sp-ui-lang",
            "save",
        ]
        missing = [w for w in want if w not in seen]
        assert not missing, (missing, seen)
        order = [seen.index(w) for w in want]
        assert order == sorted(order), seen  # in reading order
        assert not errors, errors
    finally:
        ctx.close()


def test_an_environment_key_is_shown_and_its_field_disabled(browser, tmp_path: Path) -> None:
    settings = Settings(openai_api_key="sk-test-DUMMY-env-dom-0005")
    ctx, page, errors, _sent = open_settings(browser, client_for(tmp_path, settings), "pl-PL")
    try:
        state = page.locator("#state-openai").inner_text()
        assert state == ui_i18n.text("sp.key_state.env", "pl").replace("{var}", "OPENAI_API_KEY")
        assert page.locator("#key-openai").is_disabled()
        assert page.locator("#remember-openai").is_disabled()
        assert page.locator('[data-forget="openai"]').is_disabled()
        assert "sk-test-DUMMY-env-dom" not in page.content()
        assert not errors, errors
    finally:
        ctx.close()


def test_the_ui_language_select_is_the_display_pref(browser, tmp_path: Path) -> None:
    ctx, page, errors, _sent = open_settings(browser, client_for(tmp_path), "en-US")
    try:
        page.select_option("#sp-ui-lang", "pl")
        assert page.locator("h1").inner_text() == ui_i18n.text("sp.h1", "pl")
        prefs = json.loads(page.evaluate(f"window.localStorage.getItem('{PREFS_KEY}')"))
        assert prefs["lang"] == "pl"
        keys = page.evaluate("Object.keys(window.localStorage)")
        assert keys == [PREFS_KEY]  # one store: the Display control's key, nothing else
        page.click("#display-host summary")
        assert page.locator('#display-host select[data-pref="lang"]').input_value() == "pl"
        assert not errors, errors
    finally:
        ctx.close()

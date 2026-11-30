"""Interface language in a real browser (#2062, D14 note 11-25): the cockpit page from
``static/cockpit.html`` in headless Chrome, every request answered in-process (no server, no port,
no network), the session snapshot built by ``server.session_state`` from the demo bundle read in
memory only. Skipped without Playwright or a Chrome/Chromium build (a dev-only tool).

Checks: the first default is the browser's language; Polish plural forms from the runtime; no
English catalogue string visible in Polish; the switch in Settings applies without a reload, is
stored under the one prefs key and survives a reload.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from recruiter_copilot import ui_i18n
from recruiter_copilot.config import load_settings
from recruiter_copilot.server import COCKPIT_HTML, I18N_JS, session_state
from recruiter_copilot.store import load_session

sync_api = pytest.importorskip("playwright.sync_api")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "http://cockpit.test"
JS = "text/javascript; charset=utf-8"
KEY = "recruiter-copilot.cockpit.prefs"
WS_STUB = """
window.WebSocket = class { constructor(url) { this.url = url; this.readyState = 1;
  setTimeout(() => this.onopen && this.onopen(), 0); } send() {} close() {} };
"""
# Visible text nodes outside the session's own data (question wordings, intents, transcript,
# names): what the page itself says.
CHROME_TEXT = """() => {
  const skip = '.wording .text, .q .meta, .p-evidence, .line, #job-title, #candidate, code, #disclosure strong, script, style, .qid';
  const out = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const n = walk.currentNode; const el = n.parentElement;
    const text = n.textContent.trim();
    if (!text || el.closest(skip) || el.closest('[hidden]') || !el.getClientRects().length) continue;
    out.push(text);
  }
  return out;
}"""


@pytest.fixture(scope="module")
def state(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    settings = load_settings(env_file=tmp_path_factory.mktemp("env") / "none")
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # read in memory only
    return json.loads(json.dumps(session_state(session, [], settings)))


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


def open_cockpit(browser, state: dict, locale: str, prefs: dict | None = None):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :]
        if path in ("/", ""):
            route.fulfill(status=200, body=html, content_type="text/html; charset=utf-8")
        elif path == "/session":
            route.fulfill(status=200, body=json.dumps(state), content_type="application/json")
        elif path == "/static/i18n.js":
            route.fulfill(status=200, body=I18N_JS.read_text(encoding="utf-8"), content_type=JS)
        elif path == "/static/i18n/catalogues.js":
            route.fulfill(status=200, body=ui_i18n.catalogues_script(), content_type=JS)
        else:
            route.fulfill(status=204, body="")

    page.route(ORIGIN + "/**", handle)
    page.add_init_script(WS_STUB)
    if prefs is not None:
        page.add_init_script(
            f"try {{ if (!sessionStorage.getItem('seeded')) {{ localStorage.setItem("
            f"{json.dumps(KEY)}, {json.dumps(json.dumps(prefs))}); sessionStorage.setItem('seeded', 1); }} }}"
            " catch (e) {}"
        )
    page.goto(ORIGIN + "/")
    page.wait_for_selector("#questions li.q")
    return ctx, page, errors


def test_first_default_is_the_browsers_language(browser, state) -> None:
    ctx, page, errors = open_cockpit(browser, state, "pl-PL")
    assert page.evaluate("document.documentElement.lang") == "pl"
    assert page.text_content("#tracker-h") == "Bank pytań"
    assert page.text_content("#live") == "na żywo"
    ctx.close()
    ctx, page, errors2 = open_cockpit(browser, state, "de-DE")  # not offered → English
    assert page.evaluate("document.documentElement.lang") == "en"
    assert page.text_content("#tracker-h") == "Question bank"
    ctx.close()
    assert errors == errors2 == []


def test_polish_plural_forms_in_the_runtime(browser, state) -> None:
    ctx, page, errors = open_cockpit(browser, state, "en-US", {"lang": "pl"})
    got = page.evaluate(
        "() => [1, 2, 4, 5, 12, 22, 25].map((n) => window.scI18n.t('count.questions', { n }))"
    )
    assert got == [
        "1 pytanie",
        "2 pytania",
        "4 pytania",
        "5 pytań",
        "12 pytań",
        "22 pytania",
        "25 pytań",
    ]
    lines = page.evaluate("() => [1, 3, 7].map((n) => window.scI18n.t('tx.new_top', { n }))")
    assert lines == [
        "1 nowy wiersz — wróć na górę",
        "3 nowe wiersze — wróć na górę",
        "7 nowych wierszy — wróć na górę",
    ]
    ctx.close()
    assert errors == []


def test_no_english_chrome_text_in_polish(browser, state) -> None:
    ctx, page, errors = open_cockpit(browser, state, "en-US", {"lang": "pl"})
    en, pl = ui_i18n.catalogue("en"), ui_i18n.catalogue("pl")
    english = {v for k, v in en.items() if isinstance(v, str) and v != pl[k] and len(v) > 2}
    page.click("#settings-btn")  # the dialog's text too
    texts = page.evaluate(CHROME_TEXT)
    assert len(texts) > 40
    leaked = [t for t in texts if t in english]
    assert not leaked, leaked
    assert "Ustawienia wyglądu" in texts and "oczekujące" in " ".join(texts)
    ctx.close()
    assert errors == []


def test_switch_applies_without_reload_and_persists(browser, state) -> None:
    ctx, page, errors = open_cockpit(browser, state, "en-US", {"theme": "dark"})
    assert page.text_content("#tracker-h") == "Question bank"
    page.evaluate("window.__same = 1")  # gone if the page reloads
    page.click("#settings-btn")
    page.click('#settings input[name="lang"][value="pl"]')
    assert page.evaluate("window.__same") == 1
    assert page.evaluate("document.documentElement.lang") == "pl"
    assert page.text_content("#tracker-h") == "Bank pytań"
    assert page.text_content("#settings-h") == "Ustawienia wyglądu"
    badge = page.text_content("#questions .state-badge")
    assert badge == "oczekujące"
    stored = json.loads(page.evaluate(f"localStorage.getItem({json.dumps(KEY)})"))
    assert stored["lang"] == "pl" and stored["theme"] == "dark"  # the one key, other prefs kept
    page.keyboard.press("Escape")
    page.reload()
    page.wait_for_selector("#questions li.q")
    assert page.evaluate("document.documentElement.lang") == "pl"
    assert page.text_content("#tracker-h") == "Bank pytań"
    ctx.close()
    assert errors == []


def _stopped_live_view(tmp_path: Path) -> dict[str, Any]:
    """A real ``LiveCapture.view()`` after the candidate's kept WAV hit a full disk (#2068)."""
    import errno

    from recruiter_copilot.live import LiveCapture

    settings = load_settings(env_file=tmp_path / "none")
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")
    live = LiveCapture(settings, session, lambda: None, None, audio_dir=tmp_path / "audio")
    live.open_stream("candidate")
    live._stop_keeping("candidate", OSError(errno.ENOSPC, "No space left on device"))
    live.open_stream("interviewer")
    live._stop_keeping("interviewer", OSError(errno.EACCES, "Permission denied"))
    return json.loads(json.dumps(live.view()))


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("pl-PL", "pl")])
def test_kept_audio_line_changes_when_a_wav_write_fails(
    browser, state, tmp_path: Path, locale: str, lang: str
) -> None:
    """#2068: the "audio is being kept" line gives way to a plain per-role "no longer kept —
    <reason>" (a full disk in the page's language, any other reason as the system says it)."""
    stopped = {**state, "live": _stopped_live_view(tmp_path)}
    ctx, page, errors = open_cockpit(browser, stopped, locale)
    try:
        assert page.locator("#live-keep-audio").is_hidden()
        line = page.text_content("#live-keep-audio-stopped")
        role = {r: ui_i18n.text(f"speaker.{r}", lang) for r in ("candidate", "interviewer")}
        want = [
            ui_i18n.text("live.keep_audio_stopped", lang)
            .replace("{role}", role["candidate"])
            .replace("{reason}", ui_i18n.text("live.keep_audio_disk_full", lang)),
            ui_i18n.text("live.keep_audio_stopped", lang)
            .replace("{role}", role["interviewer"])
            .replace("{reason}", "Permission denied"),
        ]
        assert line == " ".join(want) and "{" not in line
        assert page.get_attribute("#live-keep-audio-stopped", "hidden") is None
    finally:
        ctx.close()
    assert errors == []

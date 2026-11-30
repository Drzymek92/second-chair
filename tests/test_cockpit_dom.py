"""Cockpit DOM behaviour in a real browser (#2059 ask-in language, #2060 transcript + scrolling).

The page is loaded from ``static/cockpit.html`` into headless Chrome through Playwright with
every request answered in-process (``page.route``) and the ``/events`` WebSocket stubbed, so no
server, port or network is involved; the snapshots pushed to it are built by the real
``server.session_state`` from the demo bundle (read in memory only — ``examples/`` is never
served or written). Skipped when Playwright or a Chrome/Chromium build is not installed (it is a
dev-only tool, not a dependency).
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

# Replaces the page's WebSocket: records instances; the test pushes snapshots with __push(state).
WS_STUB = """
window.__ws = [];
window.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 1; window.__ws.push(this);
    setTimeout(() => this.onopen && this.onopen(), 0); }
  send() {} close() {}
};
window.__push = (s) => {
  const ws = window.__ws.filter((w) => w.url.endsWith('/events')).at(-1);
  ws.onmessage({ data: JSON.stringify(s) });
};
"""


def _line(i: int, provisional: bool = False, text: str | None = None) -> dict[str, Any]:
    who = "interviewer" if i % 2 == 0 else "candidate"
    words = text or f"Synthetic line {i}: " + "a few words about the project " * (1 + i % 3)
    return {
        "t_start": float(i * 5),
        "t_end": float(i * 5 + 4),
        "text": words,
        "speaker": who,
        "lang": "pl",
        "provisional": provisional,
    }


@pytest.fixture(scope="module")
def base_state(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    settings = load_settings(env_file=tmp_path_factory.mktemp("env") / "none")
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # read in memory only
    session.question("q2").ask_language = "en"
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


@pytest.fixture
def page(browser, base_state):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale="en-US")
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :]
        if path in ("/", ""):
            route.fulfill(status=200, body=html, content_type="text/html; charset=utf-8")
        elif path == "/session":
            route.fulfill(status=200, body=json.dumps(base_state), content_type="application/json")
        elif path == "/static/i18n.js":  # #2062: the page's language runtime + catalogues
            route.fulfill(status=200, body=I18N_JS.read_text(encoding="utf-8"), content_type=JS)
        elif path == "/static/i18n/catalogues.js":
            route.fulfill(status=200, body=ui_i18n.catalogues_script(), content_type=JS)
        else:
            route.fulfill(status=204, body="")

    pg.route(ORIGIN + "/**", handle)
    pg.add_init_script(WS_STUB)
    pg.goto(ORIGIN + "/")
    pg.wait_for_selector("#questions li.q")
    pg.wait_for_function("() => window.__ws.length > 0")
    yield pg
    ctx.close()
    assert errors == [], errors


def _push(page, base_state: dict, lines: list[dict]) -> None:
    page.evaluate("(s) => window.__push(s)", {**base_state, "transcript": lines})


def _wording(page, qid: str) -> dict[str, Any]:
    return page.evaluate(
        """(qid) => {
          const li = document.querySelector('#questions button[data-qid="' + CSS.escape(qid) + '"]').closest('li.q');
          const p = li.querySelector('.wording .text');
          const tog = li.querySelector('button.lang-toggle');
          return { lang: p.getAttribute('lang'), text: p.textContent,
                   ask: li.querySelector('.lang-tag').classList.contains('ask'),
                   toggle: tog ? tog.textContent : null };
        }""",
        qid,
    )


def _keys(page) -> list[str]:
    return page.evaluate(
        "() => Array.from(document.querySelectorAll('#transcript li[data-key]')).map((li) => li.dataset.key)"
    )


def test_ask_language_wording_first_and_a_toggle_to_the_other(page, base_state) -> None:
    q2 = _wording(page, "q2")
    assert q2["lang"] == "en" and q2["ask"] and q2["text"].startswith("Which LLM")
    assert q2["toggle"] == "show PL"
    q1 = _wording(page, "q1")
    assert q1["lang"] == "pl" and q1["ask"]  # no ask_language → the primary language
    assert _wording(page, "q4")["toggle"] is None  # one wording only → nothing to toggle
    page.click('#questions button[data-action="toggle-wording"][data-qid="q2"]')
    q2 = _wording(page, "q2")
    assert q2["lang"] == "pl" and not q2["ask"] and q2["toggle"] == "back to EN"
    _push(page, base_state, [_line(0)])  # a broadcast keeps the choice
    assert _wording(page, "q2")["lang"] == "pl"
    page.focus('#questions button[data-action="toggle-wording"][data-qid="q2"]')
    page.keyboard.press("Enter")  # one keypress back
    assert _wording(page, "q2")["lang"] == "en"


def test_transcript_newest_first_provisional_in_place_announced_once(page, base_state) -> None:
    _push(page, base_state, [_line(0), _line(1)])
    assert _keys(page) == ["candidate|5", "interviewer|0"]  # newest on top (JS number keys)
    page.evaluate("() => { document.getElementById('transcript-announce').textContent = ''; }")
    lines = [_line(0), _line(1), _line(2, provisional=True, text="Partial")]
    _push(page, base_state, lines)
    assert _keys(page)[0] == "interviewer|10"
    page.evaluate("() => { document.querySelector('#transcript li').__mark = 1; }")
    announce = "() => document.getElementById('transcript-announce').textContent"
    assert page.evaluate(announce) == ""  # a provisional line is not read out
    lines[2] = _line(2, text="Partial, now final.")
    _push(page, base_state, lines)
    same = page.evaluate("() => document.querySelector('#transcript li').__mark === 1")
    assert same, "the provisional line must be updated in place, not replaced"
    assert page.evaluate(announce) == "interviewer: Partial, now final."
    page.evaluate("() => { document.getElementById('transcript-announce').textContent = ''; }")
    _push(page, base_state, lines)  # the same snapshot again
    assert page.evaluate(announce) == ""  # announced once


def test_scrolled_away_nothing_jumps_and_new_lines_button(page, base_state) -> None:
    lines = [_line(i) for i in range(40)]
    _push(page, base_state, lines)
    tx_state = """() => { const t = document.getElementById('transcript');
      const top = t.getBoundingClientRect().top;
      const li = Array.from(t.children).find((x) => x.getBoundingClientRect().bottom > top);
      const b = document.getElementById('new-lines');
      return { top: t.scrollTop, key: li.dataset.key, off: li.getBoundingClientRect().top - top,
               hidden: b.hidden, label: b.textContent, winY: window.scrollY,
               docH: document.documentElement.scrollHeight, winH: window.innerHeight }; }"""
    assert page.evaluate(tx_state)["top"] == 0
    page.evaluate("() => { document.getElementById('transcript').scrollTop = 300; }")
    before = page.evaluate(tx_state)
    _push(page, base_state, lines + [_line(40), _line(41), _line(42)])
    after = page.evaluate(tx_state)
    assert after["key"] == before["key"] and abs(after["off"] - before["off"]) <= 1
    assert after["top"] > before["top"]  # the content grew above; the view did not move
    assert not after["hidden"] and after["label"] == "3 new lines — back to top"
    assert after["winY"] == 0 and after["docH"] <= after["winH"]  # the page itself never scrolls
    # the button sits in its own row above the list — it never covers a transcript line
    gap = page.evaluate(
        "() => document.getElementById('transcript').getBoundingClientRect().top"
        " - document.getElementById('new-lines').getBoundingClientRect().bottom"
    )
    assert gap >= 0
    page.click("#new-lines")
    back = page.evaluate(tx_state)
    assert back["top"] == 0 and back["hidden"] and back["key"] == "interviewer|210"


def test_bank_and_transcript_scroll_independently(page, base_state) -> None:
    _push(page, base_state, [_line(i) for i in range(40)])
    measure = """() => ({ bank: document.getElementById('bank-scroll').scrollTop,
      tx: document.getElementById('transcript').scrollTop, winY: window.scrollY,
      bankY: getComputedStyle(document.getElementById('bank-scroll')).overflowY,
      txY: getComputedStyle(document.getElementById('transcript')).overflowY,
      head: document.querySelector('.bank-head').getBoundingClientRect().top
          - document.getElementById('bank-scroll').getBoundingClientRect().top })"""
    page.evaluate("() => { document.getElementById('bank-scroll').scrollTop = 200; }")
    a = page.evaluate(measure)
    assert (a["bankY"], a["txY"]) == ("auto", "auto")
    assert a["bank"] == 200 and a["tx"] == 0 and a["winY"] == 0
    assert abs(a["head"]) <= 1  # the bank header is sticky
    page.evaluate("() => { document.getElementById('transcript').scrollTop = 150; }")
    b = page.evaluate(measure)
    assert b["bank"] == 200 and b["tx"] == 150 and b["winY"] == 0
    _push(page, base_state, [_line(i) for i in range(41)])  # a broadcast moves neither
    c = page.evaluate(measure)
    assert c["bank"] == 200 and c["winY"] == 0

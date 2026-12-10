"""#2378 in a real browser: the saved-answer chip says where the answer window started.

Same harness as ``test_save_nudge_dom.py``: ``static/cockpit.html`` in headless Chrome, every
request answered in-process, ``/events`` stubbed; snapshots come from the real
``server.session_state`` over the demo bundle read in memory (``examples/`` is never served or
written). Synthetic spans only. Skipped without Playwright or a Chrome/Chromium build.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_cockpit_dom import JS, ORIGIN, WS_STUB

from recruiter_copilot import ui_i18n
from recruiter_copilot.config import load_settings
from recruiter_copilot.models import AnswerSpan, QuestionState, TranscriptLine
from recruiter_copilot.server import COCKPIT_HTML, I18N_JS, session_state
from recruiter_copilot.store import load_session

sync_api = pytest.importorskip("playwright.sync_api")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINES = [TranscriptLine(float(i * 10), float(i * 10 + 8), f"line {i}") for i in range(8)]


def _state() -> dict[str, Any]:
    """q1: anchored on its question line at 01:05 (clicked later); q2: click fallback; q3: a
    re-asked span in two pieces."""
    settings = load_settings(
        env_file=Path("/nonexistent"), environ={}, config_dir=Path("/nonexistent-config")
    )
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # in memory only
    for qid, at in (("q1", 145.0), ("q2", 200.0), ("q3", 300.0)):
        q = session.question(qid)
        q.state, q.asked_at = QuestionState.ASKED, at
    session.question("q1").asked_anchor_at = 65.0  # the mark recorded its anchor
    session.question("q1").answers = [AnswerSpan(65.0, 140.0, LINES[:1], "t1", anchor_at=65.0)]
    session.question("q2").answers = [AnswerSpan(200.0, 230.0, LINES[1:2], "t2")]
    session.question("q3").answers = [
        AnswerSpan(
            300.0, 420.0, LINES[2:4], "t3", anchor_at=300.0, segments=[[300, 310], [400, 420]]
        )
    ]
    state = json.loads(json.dumps(session_state(session, LINES, settings)))
    state.update(type="snapshot", live=None, replay={"running": False, "error": ""})
    return state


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


def _open(browser, locale: str):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")
    first = _state()

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :]
        if path in ("/", ""):
            route.fulfill(status=200, body=html, content_type="text/html; charset=utf-8")
        elif path == "/session":
            route.fulfill(status=200, body=json.dumps(first), content_type="application/json")
        elif path == "/static/i18n.js":
            route.fulfill(status=200, body=I18N_JS.read_text(encoding="utf-8"), content_type=JS)
        elif path == "/static/i18n/catalogues.js":
            route.fulfill(status=200, body=ui_i18n.catalogues_script(), content_type=JS)
        else:
            route.fulfill(status=204, body="")

    page.route(ORIGIN + "/**", handle)
    page.add_init_script(WS_STUB)
    page.goto(ORIGIN + "/")
    page.wait_for_selector("#questions li.q .answers")
    return ctx, page, errors


CHIPS = """() => Object.fromEntries(Array.from(document.querySelectorAll('#questions li.q'))
  .filter((li) => li.querySelector('.span-meta'))
  .map((li) => [li.querySelector('[data-qid]').dataset.qid,
                li.querySelector('.span-meta').textContent]))"""


@pytest.mark.parametrize(
    "locale, from_q, from_click, reasked",
    [
        ("en-US", "from the question at 01:05", "from your click", "re-asked: 2 parts"),
        ("pl-PL", "od pytania o 01:05", "od Twojego kliknięcia", "pytanie powtórzone: 2 części"),
    ],
)
def test_saved_chip_says_where_the_window_started(
    browser, locale: str, from_q: str, from_click: str, reasked: str
) -> None:
    ctx, page, errors = _open(browser, locale)
    try:
        chips = page.evaluate(CHIPS)
        assert from_q in chips["q1"] and from_click not in chips["q1"]
        assert from_click in chips["q2"]
        assert reasked in chips["q3"] and "05:00" in chips["q3"]
        # "Save up to…" offers lines from the anchored question line, not from the late click
        pick = 'button[data-action="pick-up-to"][data-qid="{}"]'
        assert page.get_attribute(pick.format("q1"), "data-asked-at") == "65"
        assert page.get_attribute(pick.format("q2"), "data-asked-at") == "200"  # no anchor
        assert errors == [], errors
    finally:
        ctx.close()

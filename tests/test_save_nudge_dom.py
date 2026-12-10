"""#2066 save nudge in a real browser: the "Save answer for <q>" chip and "Save all unsaved (N)".

Same harness as ``test_cockpit_dom.py``: ``static/cockpit.html`` in headless Chrome, every request
answered in-process (POSTs are recorded, never served), ``/events`` stubbed; snapshots are built by
the real ``server.session_state`` from the demo bundle read in memory (``examples/`` is never
served or written). Skipped without Playwright or a Chrome/Chromium build.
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


def _state(
    asked: dict[str, float], saved: tuple[str, ...] = (), replay_running: bool = False
) -> dict[str, Any]:
    settings = load_settings(env_file=Path("/nonexistent"), environ={})
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # in memory only
    for qid, at in asked.items():
        q = session.question(qid)
        q.state, q.asked_at = QuestionState.ASKED, at
    for qid in saved:
        session.question(qid).answers.append(AnswerSpan(0.0, 1.0, [], "2026-11-30T10:00:00+00:00"))
    state = json.loads(json.dumps(session_state(session, LINES, settings)))
    state.update(type="snapshot", live=None, replay={"running": replay_running, "error": ""})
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


def _open(browser, locale: str = "en-US", width: int = 1280):
    ctx = browser.new_context(viewport={"width": width, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    posts: list[tuple[str, Any]] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")
    first = _state({})

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :]
        if route.request.method == "POST":
            posts.append((path, json.loads(route.request.post_data or "{}")))
            body = {"saved": [{"question_id": "q1"}, {"question_id": "q2"}]}
            route.fulfill(status=200, body=json.dumps(body), content_type="application/json")
        elif path in ("/", ""):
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
    page.wait_for_selector("#questions li.q")
    page.wait_for_function("() => window.__ws.length > 0")
    return ctx, page, errors, posts


@pytest.fixture
def cockpit(browser):
    ctx, page, errors, posts = _open(browser)
    yield page, posts
    ctx.close()
    assert errors == [], errors


def _push(page, state: dict) -> None:
    page.evaluate("(s) => window.__push(s)", state)


def _wait_posts(page, posts: list, n: int) -> None:
    for _ in range(100):  # bounded: ≤ 2 s
        if len(posts) >= n:
            break
        page.wait_for_timeout(20)
    page.wait_for_timeout(50)  # let the click's reply settle


VIEW = """() => { const c = document.getElementById('save-nudge'), b = document.getElementById('nudge-save'),
  a = document.getElementById('save-all');
  return { chip: !c.hidden && c.offsetParent !== null, label: b.textContent, qid: b.dataset.qid || null,
           all: !a.hidden && a.offsetParent !== null, allLabel: a.textContent,
           announce: document.getElementById('nudge-announce').textContent,
           focus: document.activeElement ? (document.activeElement.dataset.qid || document.activeElement.id) : null }; }"""


def test_chip_appears_when_the_next_question_is_marked_and_saves_on_click(cockpit) -> None:
    page, posts = cockpit
    _push(page, _state({"q1": 0.0}))
    assert not page.evaluate(VIEW)["chip"]  # one asked question: nothing to nudge
    _push(page, _state({"q1": 0.0, "q2": 21.3}, replay_running=True))
    v = page.evaluate(VIEW)
    assert v["chip"] and v["label"] == "Save answer for q1" and v["qid"] == "q1"
    assert "q1 has no saved answer yet" in v["announce"]
    assert not v["all"]  # Save all waits until nothing is running
    page.focus("#nudge-save")  # keyboard reachable
    page.keyboard.press("Enter")
    _wait_posts(page, posts, 1)
    assert posts == [("/question/q1/answer", {})]  # the ordinary save path, no up_to: D25 bound
    _push(page, _state({"q1": 0.0, "q2": 21.3}, saved=("q1",), replay_running=True))
    v = page.evaluate(VIEW)
    assert not v["chip"]  # saved → gone
    assert v["focus"] == "q1"  # focus kept on q1's own Save button, not dropped to <body>


def test_chip_announced_once_moves_on_and_stays_dismissed(cockpit) -> None:
    page, posts = cockpit
    running = {"replay_running": True}
    _push(page, _state({"q1": 0.0, "q2": 21.3}, **running))
    page.evaluate("() => { document.getElementById('nudge-announce').textContent = ''; }")
    _push(page, _state({"q1": 0.0, "q2": 21.3}, **running))  # the same chip again
    assert page.evaluate(VIEW)["announce"] == ""  # announced once per chip
    page.click("#nudge-dismiss")
    assert not page.evaluate(VIEW)["chip"]
    _push(page, _state({"q1": 0.0, "q2": 21.3}, **running))
    assert not page.evaluate(VIEW)["chip"]  # dismissed stays dismissed
    _push(page, _state({"q1": 0.0, "q2": 21.3, "q3": 41.2}, **running))
    v = page.evaluate(VIEW)
    assert v["chip"] and v["qid"] == "q2" and "q2 has no saved answer yet" in v["announce"]
    assert posts == []  # nothing saved without a click (D16)


def test_save_all_shows_when_stopped_and_posts_once(cockpit) -> None:
    page, posts = cockpit
    _push(page, _state({"q1": 0.0, "q2": 21.3}, saved=("q1",), replay_running=True))
    assert not page.evaluate(VIEW)["all"]  # running → only the chip's job
    _push(page, _state({"q1": 0.0, "q2": 21.3}, saved=("q1",)))
    v = page.evaluate(VIEW)
    assert v["all"] and v["allLabel"] == "Save all unsaved (1)" and not v["chip"]
    _push(page, _state({"q1": 0.0, "q2": 21.3, "q3": 41.2}))
    v = page.evaluate(VIEW)
    assert v["all"] and v["allLabel"] == "Save all unsaved (3)"
    assert page.get_attribute("#save-all", "title").startswith("Saves each asked question")
    page.click("#save-all")
    _wait_posts(page, posts, 1)
    assert posts == [("/answers/save-unsaved", {})]
    _push(page, _state({"q1": 0.0, "q2": 21.3, "q3": 41.2}, saved=("q1", "q2", "q3")))
    v = page.evaluate(VIEW)
    assert not v["all"] and not v["chip"]
    assert page.evaluate("() => document.getElementById('save-help').hidden")
    assert v["focus"] == "q1"  # the first saved question's own Save button


@pytest.mark.parametrize("width", [1280, 390])
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_polish_labels_and_no_overflow(browser, width: int, scheme: str) -> None:
    ctx, page, errors, _ = _open(browser, locale="pl-PL", width=width)
    page.emulate_media(color_scheme=scheme)
    try:
        _push(page, _state({"q1": 0.0, "q2": 21.3, "q3": 41.2}))
        v = page.evaluate(VIEW)
        assert v["chip"] and v["label"] == "Zapisz odpowiedź na q2"
        assert v["all"] and v["allLabel"] == "Zapisz wszystkie niezapisane (3)"
        assert page.get_attribute("#nudge-dismiss", "aria-label") == "Zamknij"
        geo = page.evaluate(
            """() => { const r = (id) => document.getElementById(id).getBoundingClientRect();
              const bank = r('bank-scroll');
              return { docW: document.documentElement.scrollWidth, winW: window.innerWidth,
                       chipR: r('save-nudge').right, allR: r('save-all').right, bankR: bank.right }; }"""
        )
        assert geo["docW"] <= geo["winW"]  # no page overflow
        assert geo["chipR"] <= geo["bankR"] + 1 and geo["allR"] <= geo["bankR"] + 1
    finally:
        ctx.close()
    assert errors == [], errors

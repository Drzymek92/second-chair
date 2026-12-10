"""#2373 (W4a) — question types in a real browser, English and Polish.

Job page: the type-mix inputs (pre-filled 40/25/20/15, checked on the page: sum ≠ 100, a
negative, all zero → no request, a message, the inputs marked invalid), the chosen mix sent with
Generate and recorded in the draft, the editor's plan grouped by type with a count per group and
a "Type" select that moves a question between groups. Cockpit: a small type chip per question.

Headless Chrome; every request is answered IN-PROCESS by the app through FastAPI's TestClient (job
page) or a routed stub (cockpit) — no server, no port, no network. Synthetic documents and stub
chats only. Skipped without Playwright or a Chrome/Chromium build (a dev-only tool).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_cockpit_dom import JS, WS_STUB
from test_cockpit_dom import ORIGIN as COCKPIT_ORIGIN
from test_prep import StubChat, good_reply
from test_question_kinds import MIX_8, _reply
from test_workspace_app import Chats, make_client, new_job

from recruiter_copilot import prep, ui_i18n
from recruiter_copilot.config import load_settings
from recruiter_copilot.models import QUESTION_KINDS
from recruiter_copilot.server import COCKPIT_HTML, I18N_JS, session_state
from recruiter_copilot.store import load_session

sync_api = pytest.importorskip("playwright.sync_api")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "http://sc-w4a.test"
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


def open_job(browser, client: TestClient, slug: str, locale: str, width: int = 1280):
    ctx = browser.new_context(viewport={"width": width, "height": 900}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    sent: list[dict] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        req = route.request
        path = req.url[len(ORIGIN) :] or "/"
        headers = {k: v for k, v in req.headers.items() if k in FORWARD}
        if req.method == "POST" and path.endswith("/generate"):
            sent.append(json.loads(req.post_data or "{}"))
        r = client.request(req.method, path, content=req.post_data_buffer, headers=headers)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.goto(f"{ORIGIN}/job/{slug}")
    page.wait_for_selector("#g-ratio input[data-kind]")
    return ctx, page, errors, sent


def ratio_values(page, prefix: str = "g") -> dict[str, str]:
    return page.eval_on_selector_all(
        f'input[data-ratio="{prefix}"]',
        "els => Object.fromEntries(els.map((e) => [e.dataset.kind, e.value]))",
    )


def set_ratio(page, values: dict[str, int | str], prefix: str = "g") -> None:
    for kind, v in values.items():
        page.fill(f"#{prefix}-r-{kind}", str(v))


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_ratio_inputs_prefilled_and_checked_on_the_page(
    browser, tmp_path: Path, locale: str, lang: str
) -> None:
    c = make_client(tmp_path / "ws", Chats())
    slug = new_job(c)
    ctx, page, errors, sent = open_job(browser, c, slug, locale)
    try:
        assert ratio_values(page) == {"experience": "40", "technical": "25", "knowledge": "20",
                                      "behavioural": "15"}  # fmt: skip
        assert ratio_values(page, "pv")["experience"] == "40"  # the prepare form has them too
        labels = page.locator("#g-ratio label").all_inner_texts()
        assert labels == [ui_i18n.text(f"qkind.{k}", lang) + " %" for k in QUESTION_KINDS]
        legend = page.locator("#g-ratio legend").inner_text().strip()
        assert legend == ui_i18n.text("ratio.legend", lang)
        page.fill("#g-questions", "8")
        total = page.locator("#g-ratio-total").inner_text()
        assert total.startswith(ui_i18n.text("ratio.total", lang).format(sum=100))
        assert f"{ui_i18n.text('qkind.experience', lang)} 3" in total  # 8 → 3/2/2/1
        assert f"{ui_i18n.text('qkind.behavioural', lang)} 1" in total

        off = ui_i18n.text("ratio.off", lang)
        bad = ui_i18n.text("ratio.bad", lang)
        for values, want in [
            ({"experience": 50}, off.format(sum=110)),  # sum ≠ 100
            ({"experience": -10, "technical": 75}, bad),  # a negative
            (dict.fromkeys(QUESTION_KINDS, 0), off.format(sum=0)),  # all zero
            ({"experience": 12.5}, bad),  # not a whole number
        ]:
            set_ratio(page, values)
            assert page.locator("#g-ratio-total").inner_text() == want
            assert page.locator("#g-r-experience").get_attribute("aria-invalid") == "true"
            page.click("#generate")
            assert page.locator("#gen-status").inner_text() == want
            assert sent == []  # no request left the page
        set_ratio(page, prep.DEFAULT_KIND_RATIO)
        assert page.locator("#g-r-experience").get_attribute("aria-invalid") is None
        assert page.locator("#gen-status").inner_text() == ""  # the refusal clears once fixed
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_generate_sends_the_mix_and_the_editor_groups_the_plan_by_type(
    browser, tmp_path: Path, locale: str, lang: str
) -> None:
    c = make_client(tmp_path / "ws", Chats(StubChat(_reply(MIX_8))))
    slug = new_job(c)
    ctx, page, errors, sent = open_job(browser, c, slug, locale)
    try:
        page.fill("#g-questions", "8")
        set_ratio(page, {"experience": 40, "technical": 25, "knowledge": 25, "behavioural": 10})
        page.click("#generate")
        page.wait_for_selector('#draft-actions button[data-act="review-draft"]')
        assert sent[0]["kind_ratio"] == {"experience": 40, "technical": 25, "knowledge": 25,
                                         "behavioural": 10}  # fmt: skip
        draft = c.get(f"/api/jobs/{slug}/draft").json()
        assert draft["kind_ratio"] == sent[0]["kind_ratio"]
        assert draft["kind_counts"] == {"experience": 3, "technical": 2, "knowledge": 2,
                                        "behavioural": 1}  # fmt: skip

        page.click('#draft-actions button[data-act="review-draft"]')
        page.wait_for_selector("#ed-types li.type-group")
        groups = page.locator("#ed-types li.type-group")
        assert groups.count() == 4
        heads = groups.locator(".type-head").all_inner_texts()
        for head, kind, n in zip(heads, QUESTION_KINDS, [3, 2, 2, 1]):
            assert head.startswith(ui_i18n.text(f"qkind.{kind}", lang)), head
            assert ui_i18n.text("types.requested", lang).format(n=n) in head, head
        exp = page.locator('#ed-types li.type-group[data-kind="experience"] .type-qs li')
        assert exp.count() == 3
        assert page.locator("#ed-types h3").inner_text() == ui_i18n.text("types.h", lang)
        # every question card: a type chip + a "Type" select in the interface language
        q1 = page.locator("#ed-body li.q").first
        assert q1.locator(".chip.kind").inner_text() == ui_i18n.text("qkind.experience", lang)
        select = q1.locator('select[data-field="qkind"]')
        assert select.locator("option").all_inner_texts() == [
            ui_i18n.text(f"qkind.{k}", lang) for k in QUESTION_KINDS
        ]
        # move q1 to "knowledge": chip, counts and groups follow; the body carries the kind
        select.select_option("knowledge")
        assert q1.locator(".chip.kind").inner_text() == ui_i18n.text("qkind.knowledge", lang)
        assert exp.count() == 2
        know = page.locator('#ed-types li.type-group[data-kind="knowledge"] .type-qs li')
        assert know.count() == 3
        page.click("#ed-accept")
        page.wait_for_selector("#editor", state="hidden")
        spec = c.get(f"/api/jobs/{slug}").json()["spec"]
        assert [q["kind"] for q in spec["questions"]][:1] == ["knowledge"]
        assert sorted(q["kind"] for q in spec["questions"]) == sorted(["knowledge", *MIX_8[1:]])
        assert not errors, errors
    finally:
        ctx.close()


def test_bank_editor_without_a_draft_shows_groups_without_a_requested_count(
    browser, tmp_path: Path
) -> None:
    c = make_client(tmp_path / "ws", Chats(StubChat(good_reply())))
    slug = new_job(c)
    task = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3}).json()
    from test_workspace_app import editor_body, wait_task  # noqa: PLC0415

    assert wait_task(c, task)["state"] == "done"
    body = editor_body(c.get(f"/api/jobs/{slug}/draft").json())
    assert c.post(f"/api/jobs/{slug}/draft/accept", json=body).status_code == 200
    ctx, page, errors, _sent = open_job(browser, c, slug, "en-US")
    try:
        page.click('#draft-actions button[data-act="edit-bank"]')
        page.wait_for_selector("#ed-types li.type-group")
        assert "the mix asks for" not in page.locator("#ed-types").inner_text()
        assert not errors, errors
    finally:
        ctx.close()


# ── cockpit: a type chip per question ───────────────────────────────────────────────────────


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_cockpit_shows_a_type_chip_per_question(
    browser, tmp_path: Path, locale: str, lang: str
) -> None:
    settings = load_settings(env_file=tmp_path / "none")
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # read in memory only
    kinds = {}
    for q, kind in zip(session.questions, ["technical", "knowledge", "behavioural"]):
        q.kind = kind
    for q in session.questions:
        kinds[q.id] = q.kind
    state = json.loads(json.dumps(session_state(session, [], settings)))
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")

    def handle(route) -> None:
        path = route.request.url[len(COCKPIT_ORIGIN) :]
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

    try:
        pg.route(COCKPIT_ORIGIN + "/**", handle)
        pg.add_init_script(WS_STUB)
        pg.goto(COCKPIT_ORIGIN + "/")
        pg.wait_for_selector("#questions li.q .kind-chip")
        chips = pg.eval_on_selector_all(
            "#questions li.q",
            "els => els.map((li) => [li.querySelector('.qid').textContent, "
            "li.querySelector('.kind-chip').dataset.kind, li.querySelector('.kind-chip').textContent])",
        )
        assert [(qid, kind) for qid, kind, _ in chips] == list(kinds.items())
        assert all(text == ui_i18n.text(f"qkind.{kind}", lang) for _q, kind, text in chips)
        assert errors == [], errors
    finally:
        ctx.close()

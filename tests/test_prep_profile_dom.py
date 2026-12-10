"""#2055 — the job page's "Draft with" picker in a real browser (D12 amendment 11-26, D14 notes).

Headless Chrome; every request is answered IN-PROCESS by the workspace app through FastAPI's
TestClient (no server, no port, no network), over a ``tmp_path`` workspace with synthetic documents
and stub chats. Skipped without Playwright or a Chrome/Chromium build (a dev-only tool).

Checks: no key → no picker (the page keeps its single line); with a (dummy) key → the picker, the
"send candidate documents" tick only when API is picked AND the run includes a CV, and the line
under it saying exactly what leaves the machine — every combination, in English and Polish.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_prep import CV, OFFER
from test_workspace_app import BASE

from recruiter_copilot import ui_i18n
from recruiter_copilot.config import DEFAULT_ANALYSER_MODEL, Settings
from recruiter_copilot.workspace_app import create_workspace_app

sync_api = pytest.importorskip("playwright.sync_api")

ORIGIN = "http://sc-w31.test"
FORWARD = ("content-type", "x-ui-lang", "x-filename", "x-interview")
PREP = {"local": {"model": "qwen3:14b"}, "api": {"provider": "openai-compatible", "model": "big"}}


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


def _client(root: Path, settings: Settings, local_up: bool = True) -> tuple[TestClient, str]:
    app = create_workspace_app(
        settings, root, prep_chat_factory=lambda _api: None, local_probe=lambda: local_up
    )
    c = TestClient(app, base_url=BASE)
    slug = c.post("/api/jobs", json={"title": "Backend Developer", "primary": "en"}).json()["slug"]
    c.post(f"/api/jobs/{slug}/paste", json={"text": OFFER})
    return c, slug


def open_job(browser, client: TestClient, slug: str, locale: str):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route) -> None:
        req = route.request
        path = req.url[len(ORIGIN) :] or "/"
        headers = {k: v for k, v in req.headers.items() if k in FORWARD}
        r = client.request(req.method, path, content=req.post_data_buffer, headers=headers)
        route.fulfill(
            status=r.status_code,
            body=r.content,
            content_type=r.headers.get("content-type", "application/octet-stream"),
        )

    page.route(ORIGIN + "/**", handle)
    page.goto(f"{ORIGIN}/job/{slug}")
    page.wait_for_selector("#offer-docs li")
    return ctx, page, errors


def expected(lang: str, key: str, **v: str) -> str:
    text = ui_i18n.text(key, lang)
    for k, val in v.items():
        text = text.replace("{" + k + "}", val)
    return text


def test_no_key_no_picker(browser, tmp_path: Path) -> None:
    client, slug = _client(tmp_path / "ws", Settings())
    ctx, page, errors = open_job(browser, client, slug, "en-US")
    try:
        assert page.locator(".draft-with").count() == 0
        assert page.locator("#dw-gen").is_hidden() and page.locator("#dw-prep").is_hidden()
        assert page.locator("#si1-gen").is_hidden()  # local profile: the page's old single line
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("pl-PL", "pl")])
def test_picker_tick_and_line_follow_the_choice(browser, tmp_path: Path, locale, lang) -> None:
    # W3b: the cloud "Draft with" choice exists in mix / cloud mode only (a key alone: none)
    settings = Settings(openai_api_key="dummy-key-w31-not-real", prep_chat_model="big", mode="mix")
    client, slug = _client(tmp_path / "ws", settings)
    ctx, page, errors = open_job(browser, client, slug, locale)
    local = DEFAULT_ANALYSER_MODEL  # the local model follows OLLAMA_MODEL (#2381: qwen3-16k:14b)
    api = {"provider": "openai-compatible", "model": "big", "local": local}
    try:
        assert "dummy-key" not in page.content()
        gen, prep_line = page.locator("#si1-gen"), page.locator("#si1-prep")
        assert page.locator("#dw-gen .draft-with").count() == 1
        assert gen.inner_text() == expected(lang, "dw.line_local", model=local)
        page.check('#dw-gen input[value="api"]')
        assert gen.inner_text() == expected(lang, "dw.line_job", **api)
        assert page.locator("#dw-gen [data-dw-send]").count() == 0  # no CV in a job draft
        # the prepare form: API without a CV → no tick; a CV → the tick, off by default
        page.check('#dw-prep input[value="api"]')
        assert page.locator("#dw-prep [data-dw-send]").count() == 0
        assert prep_line.inner_text() == expected(lang, "dw.line_job", **api)
        page.set_input_files(
            "#iv-cv", {"name": "cv.md", "mimeType": "text/markdown", "buffer": CV.encode()}
        )
        tick = page.locator("#dw-prep [data-dw-send]")
        assert tick.count() == 1 and not tick.is_checked()
        assert prep_line.inner_text() == expected(lang, "dw.line_job_cvlocal", **api)
        tick.check()
        assert prep_line.inner_text() == expected(lang, "dw.line_job_cv", **api)
        page.check('#dw-prep input[value="local"]')
        assert page.locator("#dw-prep [data-dw-send]").count() == 0
        assert prep_line.inner_text() == expected(lang, "dw.line_local", model=local)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", [("en-US", "en"), ("pl-PL", "pl")])
def test_unreachable_local_model_hint_and_cv_tick_label(
    browser, tmp_path: Path, locale, lang
) -> None:
    """#2048 F2: API picked + a CV + no tick + the local model not answering → a hint that the
    CV questions need the tick (or the local model); the tick names what goes (the CV)."""
    settings = Settings(openai_api_key="dummy-key-w34-not-real", mode="mix")  # W3b: mix
    client, slug = _client(tmp_path / "ws", settings, local_up=False)
    ctx, page, errors = open_job(browser, client, slug, locale)
    hint = page.locator("#dw-prep .dw-hint")
    want_hint = expected(lang, "dw.cv_hint", provider="openai-compatible")
    try:
        assert hint.count() == 0  # local picked: no hint
        page.check('#dw-prep input[value="api"]')
        assert hint.count() == 0  # no CV in the run: no CV questions
        page.set_input_files(
            "#iv-cv", {"name": "cv.md", "mimeType": "text/markdown", "buffer": CV.encode()}
        )
        assert hint.inner_text() == want_hint and "{" not in want_hint
        label = page.locator("#dw-prep .dw-send").inner_text().strip()
        assert label == expected(lang, "dw.send", provider="openai-compatible")
        assert "CV" in label
        page.locator("#dw-prep [data-dw-send]").check()
        assert hint.count() == 0  # the CV goes to the API: nothing to unblock
        assert not errors, errors
    finally:
        ctx.close()
    # the local model answers → never the hint
    client, slug = _client(tmp_path / "ws2", settings, local_up=True)
    ctx, page, errors = open_job(browser, client, slug, locale)
    try:
        page.check('#dw-prep input[value="api"]')
        page.set_input_files(
            "#iv-cv", {"name": "cv.md", "mimeType": "text/markdown", "buffer": CV.encode()}
        )
        assert page.locator("#dw-prep [data-dw-send]").count() == 1
        assert page.locator("#dw-prep .dw-hint").count() == 0
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("lang", ["en", "pl"])
def test_every_disclosure_combination(browser, tmp_path: Path, lang: str) -> None:
    client, slug = _client(tmp_path / "ws", Settings(openai_api_key="dummy-key-w31-not-real"))
    ctx, page, _errors = open_job(browser, client, slug, "pl-PL" if lang == "pl" else "en-US")
    api = {"provider": "openai-compatible", "model": "big", "local": "qwen3:14b"}
    cases: list[tuple[dict[str, Any], dict[str, bool], str]] = [
        ({"draft_with": "local"}, {"job": True, "cv": True}, "dw.line_local"),
        ({"draft_with": "api"}, {"job": True, "cv": False}, "dw.line_job"),
        ({"draft_with": "api", "send_candidate_docs": True}, {"job": True, "cv": True}, "dw.line_job_cv"),
        ({"draft_with": "api", "send_candidate_docs": True}, {"job": False, "cv": True}, "dw.line_cv"),
        ({"draft_with": "api"}, {"job": True, "cv": True}, "dw.line_job_cvlocal"),
        ({"draft_with": "api"}, {"job": False, "cv": True}, "dw.line_cvlocal"),
    ]  # fmt: skip
    try:
        for choice, run, key in cases:
            got = page.evaluate("([p, c, r]) => prepDisclosureText(p, c, r)", [PREP, choice, run])
            want = (
                expected(lang, key, model="qwen3:14b")
                if key == "dw.line_local"
                else expected(lang, key, **api)
            )
            assert got == want and "{" not in got, (choice, run, got)
    finally:
        ctx.close()


def test_drafted_by_line(browser, tmp_path: Path) -> None:
    client, slug = _client(tmp_path / "ws", Settings())
    ctx, page, _errors = open_job(browser, client, slug, "en-US")
    try:
        api = page.evaluate("() => draftedBy({provider: 'openai-compatible', model: 'big'})")
        local = page.evaluate("() => draftedBy({provider: 'ollama', model: 'qwen3:14b'})")
        assert api == "by openai-compatible (big)" and local == "on this machine (qwen3:14b)"
        assert json.dumps(api)  # plain strings
    finally:
        ctx.close()

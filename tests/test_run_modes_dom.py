"""W3b DOM checks in a real browser (headless Chrome), EN + PL: the Settings page's run-mode
table (local / mix / cloud, the disabled cloud cells in local, the Anthropic-only STT note, the
model picker's sizes / windows / warnings, refusals in the page's language) and the cockpit's
"audio leaves this machine" banner + the analysis tick.

Every request is answered in-process (TestClient / ``page.route``); the model listing is a stub
(no Ollama, no nvidia-smi); DUMMY keys only. Skipped without Playwright or a Chrome build.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_run_modes import CATALOGUE_MODELS
from test_settings_dom import ROUTES_READY, browser, en_only, open_settings  # noqa: F401
from test_workspace_app import BASE

from recruiter_copilot import ui_i18n
from recruiter_copilot.config import Settings
from recruiter_copilot.server import COCKPIT_HTML, I18N_JS, session_state
from recruiter_copilot.store import load_session
from recruiter_copilot.workspace_app import create_workspace_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPENAI = "sk-test-DUMMY-w3b-dom-openai-0006"
ANTHROPIC = "sk-ant-test-DUMMY-w3b-dom-0007"
LANGS = [("en-US", "en"), ("pl-PL", "pl")]


def client_for(tmp_path: Path, settings: Settings, free: int | None = 64000) -> TestClient:
    app = create_workspace_app(
        settings, tmp_path / "ws", model_probe=lambda: (CATALOGUE_MODELS, free)
    )
    return TestClient(app, base_url=BASE)


def rows(page) -> list[dict[str, Any]]:
    return page.evaluate(
        """() => Array.from(document.querySelectorAll('#routes-body tr')).map((tr) => {
          const be = tr.querySelector('select[data-backend]');
          const mo = tr.querySelector('select[data-model]');
          return { name: tr.dataset.feature, backend: be.value, beDisabled: be.disabled,
                   cloudDisabled: be.querySelector('option[value="cloud"]').disabled,
                   model: mo.value, meta: tr.querySelector('.model-meta').textContent,
                   warns: Array.from(tr.querySelectorAll('.route-warn li')).map((l) => l.textContent),
                   text: tr.innerText };
        })"""
    )


def no_leftovers(page, lang: str) -> None:
    text = page.evaluate("document.body.innerText")
    # provider identifiers are names, not interface text (one ends in "-transcription")
    text = text.replace("openai-compatible-transcription", "")
    assert not re.findall(r"\{[a-z_]+\}", text)
    if lang == "pl":
        left = [s for s in en_only() if s in text]
        assert not left, left
    assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0


@pytest.mark.parametrize("locale,lang", LANGS)
def test_local_mode_table_has_every_row_local_and_the_cloud_cells_off(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    ctx, page, errors, _sent = open_settings(browser, client_for(tmp_path, Settings()), locale)
    try:
        got = rows(page)
        assert [r["name"] for r in got] == [
            "prep",
            "pl_wording",  # W4b (#2374)
            "analysis",
            "matcher_llm",
            "stt_live",
            "stt_posthoc",
        ]
        assert all(r["backend"] == "local" and r["beDisabled"] and r["cloudDisabled"] for r in got)
        assert page.locator("#cloud-off").is_visible()
        assert page.locator("#runs-si1").is_hidden()  # nothing leaves the machine
        assert page.locator("#stt-anthropic-only").is_hidden()
        heads = page.locator("#routes thead th").all_inner_texts()
        cols = ("sp.col_feature", "sp.col_backend", "sp.col_model")
        assert heads == [ui_i18n.text(k, lang) for k in cols]
        first = got[0]["text"]
        assert ui_i18n.text("feature.prep", lang) in first
        by_name = {r["name"]: r for r in got}
        assert ui_i18n.text("feature.pl_wording", lang) in by_name["pl_wording"]["text"]
        assert by_name["pl_wording"]["model"] == "qwen3-16k:14b"  # W4b: prep's model
        analysis = by_name["analysis"]
        assert analysis["model"] == "qwen3-16k:14b"
        baked = ui_i18n.text("sp.meta.window_baked", lang).split("{")[0]
        assert "16" in analysis["meta"] and baked in analysis["meta"]
        assert analysis["warns"] == []  # 11 GB fits 64 GB free; 16384 window; no 2nd model
        assert ui_i18n.text("sp.unused", lang) in by_name["matcher_llm"]["text"]  # lexical
        assert ui_i18n.text("sp.info_pack", lang) in page.evaluate("document.body.innerText")
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_only_an_anthropic_key_shows_the_stt_note_and_a_cloud_stt_row_is_refused(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    client = client_for(tmp_path, Settings(anthropic_api_key=ANTHROPIC))
    ctx, page, errors, _sent = open_settings(browser, client, locale)
    try:
        note = page.locator("#stt-anthropic-only")
        want_note = ui_i18n.text("sp.stt_anthropic_only", lang)
        assert note.is_visible() and note.inner_text() == want_note
        page.check('input[name="run-mode"][value="mix"]')
        assert not page.locator("#be-stt_live").is_disabled()
        page.select_option("#be-stt_live", "cloud")
        page.click("#save")
        page.wait_for_function("document.getElementById('save-status').className.includes('err')")
        status = page.locator("#save-status").inner_text()
        want = "ma działać w chmurze" if lang == "pl" else "Anthropic has no transcription endpoint"
        assert want in status, status
        assert client.get("/api/settings").json()["runs"]["mode"] == "local"  # nothing applied
        no_leftovers(page, lang)
        assert ANTHROPIC not in page.content()
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_mix_saves_a_cloud_row_with_its_model_and_names_it_in_the_si1_line(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    client = client_for(tmp_path, Settings(openai_api_key=OPENAI, anthropic_api_key=ANTHROPIC))
    ctx, page, errors, sent = open_settings(browser, client, locale)
    try:
        page.check('input[name="run-mode"][value="mix"]')
        page.select_option("#be-analysis", "cloud")
        options = page.eval_on_selector_all("#mo-analysis option", "els => els.map(e => e.value)")
        assert "anthropic:claude-sonnet-5-5" in options and "openai:gpt-4o-mini" in options
        page.select_option("#mo-analysis", "openai:gpt-4o")
        meta = next(r for r in rows(page) if r["name"] == "analysis")["meta"]
        assert ui_i18n.text("sp.meta.size_cloud", lang) in meta and "128" in meta
        page.select_option("#be-analysis", "local")  # back: analysis stays here …
        page.select_option("#be-stt_posthoc", "cloud")  # … the recording goes to the cloud
        page.select_option("#mo-stt_posthoc", "gpt-4o-transcribe")
        page.select_option("#mo-prep", "llama3.1:8b")  # a second local model next to analysis
        page.click("#save")
        page.wait_for_function("document.getElementById('save-status').className.includes('ok')")
        runs = client.get("/api/settings").json()["runs"]
        got = {f["name"]: (f["backend"], f["provider"], f["model"]) for f in runs["features"]}
        assert got["stt_posthoc"] == (
            "cloud",
            "openai-compatible-transcription",
            "gpt-4o-transcribe",
        )
        assert got["analysis"] == ("local", "ollama", "qwen3-16k:14b")
        assert got["prep"] == ("local", "ollama", "llama3.1:8b") and runs["mode"] == "mix"
        si1 = page.locator("#runs-si1")
        assert si1.is_visible() and ui_i18n.text("feature.stt_posthoc", lang) in si1.inner_text()
        assert ui_i18n.text("feature.prep", lang) not in si1.inner_text()
        page.wait_for_function(
            "document.querySelectorAll('tr[data-feature=\"prep\"] .route-warn li').length > 0"
        )
        warn = rows(page)[0]["warns"][0]
        assert "llama3.1:8b" in warn and "qwen3-16k:14b" in warn
        assert warn.startswith("llama3.1:8b " + ("loads" if lang == "en" else "wczyta"))
        assert not any(OPENAI in b or ANTHROPIC in b for b in sent)  # keys never re-sent
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_cloud_mode_shows_every_row_in_the_cloud_and_the_vram_warning_in_local(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    s = Settings(openai_api_key=OPENAI, mode="cloud")
    ctx, page, errors, _sent = open_settings(browser, client_for(tmp_path, s, free=6000), locale)
    try:
        got = rows(page)
        assert all(r["backend"] == "cloud" and r["beDisabled"] for r in got)
        assert page.locator("#runs-si1").is_visible()
        page.check('input[name="run-mode"][value="local"]')
        page.click("#save")
        page.wait_for_function("document.getElementById('save-status').className.includes('ok')")
        page.wait_for_function(
            "document.querySelectorAll('tr[data-feature=\"analysis\"] .route-warn li').length > 0"
        )
        warn = rows(page)[1]["warns"][0]
        assert "qwen3-16k:14b" in warn and ("GPU" in warn)
        free_note = ui_i18n.text("sp.vram_free", lang).split("{")[0]
        assert page.locator("#models-note").inner_text().startswith(free_note)
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


# ── the cockpit: the banner + the analysis tick ─────────────────────────────────────────────

WS_STUB = """
window.__ws = [];
window.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 1; window.__ws.push(this);
    setTimeout(() => this.onopen && this.onopen(), 0); }
  send() {} close() {}
};
"""
ORIGIN = "http://cockpit-w3b.test"
JS = "text/javascript; charset=utf-8"


def open_cockpit(chrome, state: dict, locale: str, width: int = 1280, gate: bool = False):
    ctx = chrome.new_context(viewport={"width": width, "height": 800}, locale=locale)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    html = COCKPIT_HTML.read_text(encoding="utf-8")

    def handle(route) -> None:
        path = route.request.url[len(ORIGIN) :]
        if path in ("/", ""):
            route.fulfill(status=200, body=html, content_type="text/html; charset=utf-8")
        elif path == "/session":
            body = {"disclosure": state["disclosure"]} if gate else state
            route.fulfill(status=403 if gate else 200, body=json.dumps(body),
                          content_type="application/json")  # fmt: skip
        elif path == "/static/i18n.js":
            route.fulfill(status=200, body=I18N_JS.read_text(encoding="utf-8"), content_type=JS)
        elif path == "/static/i18n/catalogues.js":
            route.fulfill(status=200, body=ui_i18n.catalogues_script(), content_type=JS)
        else:
            route.fulfill(status=204, body="")

    page.route(ORIGIN + "/**", handle)
    page.add_init_script(WS_STUB)
    page.goto(ORIGIN + "/")
    page.wait_for_selector("#gate:not([hidden])" if gate else "#questions li.q")
    return ctx, page, errors


def cockpit_state(settings: Settings, saved: bool = False) -> dict:
    session = load_session(PROJECT_ROOT / "examples" / "demo_session")  # read in memory only
    state = json.loads(json.dumps(session_state(session, [], settings)))
    if saved:
        state["live"] = {
            "roles": {},
            "lines": 2,
            "saved": {"session_dir": "/tmp/sc-bundle", "path": "/tmp/sc-bundle/transcript.json",
                      "at": "2026-12-03T10:00:00", "lines": 2},  # fmt: skip
        }
    return state


@pytest.mark.parametrize("locale,lang", LANGS)
def test_the_cockpit_banner_shows_when_live_stt_is_in_the_cloud(
    browser, locale: str, lang: str  # noqa: F811
) -> None:
    cloud = Settings(openai_api_key=OPENAI, mode="mix", feature_backend={"stt_live": "cloud"})
    for gate in (True, False):  # before consent (the gate) and in the cockpit itself
        ctx, page, errors = open_cockpit(browser, cockpit_state(cloud), locale, gate=gate)
        try:
            banner = page.locator("#audio-out")
            assert banner.is_visible()
            want = ui_i18n.text("cockpit.audio_out", lang).format(
                provider="openai-compatible-transcription", model="whisper-1"
            )
            assert banner.inner_text() == want
            if not gate:  # the live panel no longer says "this machine only"
                sub = page.locator("#live-sub").inner_text()
                assert sub == ui_i18n.text("live.sub_cloud", lang)
            assert OPENAI not in page.content()
            assert not errors, errors
        finally:
            ctx.close()
    ctx, page, errors = open_cockpit(browser, cockpit_state(Settings()), locale, width=390)
    try:
        assert page.locator("#audio-out").is_hidden()  # local live STT: no banner
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_the_analyse_command_gets_the_docs_flag_only_with_the_tick(
    browser, locale: str, lang: str  # noqa: F811
) -> None:
    cloud = Settings(anthropic_api_key=ANTHROPIC, mode="mix", feature_backend={"analysis": "cloud"})
    ctx, page, errors = open_cockpit(browser, cockpit_state(cloud, saved=True), locale, width=390)
    try:
        assert page.locator("#analyse-cloud").is_visible()
        assert page.locator("#analyse-cmd").inner_text() == "second-chair analyse /tmp/sc-bundle"
        label = page.locator("#analyse-docs-label").inner_text()
        assert label == ui_i18n.text("live.analyse_docs", lang).format(provider="anthropic")
        page.check("#analyse-docs")
        assert page.locator("#analyse-cmd").inner_text() == (
            "second-chair analyse /tmp/sc-bundle --send-candidate-docs"
        )
        assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
        assert not errors, errors
    finally:
        ctx.close()
    ctx, page, errors = open_cockpit(browser, cockpit_state(Settings(), saved=True), locale)
    try:
        assert page.locator("#analyse-cloud").is_hidden()  # local analysis: no tick, no flag
        assert page.locator("#analyse-cmd").inner_text() == "second-chair analyse /tmp/sc-bundle"
        assert not errors, errors
    finally:
        ctx.close()

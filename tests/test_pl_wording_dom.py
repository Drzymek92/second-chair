"""W4b (#2374) DOM checks in a real browser (headless Chrome), EN + PL: the Settings page's
"Polish questions" card (register radios + the review tick; saved; an environment value shown
locked) and the job editor's review line (reviewed / fell back) with the task line while the
review call runs.

Every request is answered in-process (TestClient / ``page.route``); stub chats, no model, no
network. Skipped without Playwright or a Chrome build.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_pl_wording import JOB_REVIEW, Reviewer
from test_prep import good_reply, review_reply
from test_prep_editor_dom import open_job
from test_run_modes import CATALOGUE_MODELS
from test_run_modes_dom import no_leftovers
from test_settings_dom import ROUTES_READY, browser, open_settings  # noqa: F401
from test_workspace_app import BASE, new_job, wait_task

from recruiter_copilot import config, prep, ui_i18n
from recruiter_copilot.config import Settings, load_settings
from recruiter_copilot.workspace_app import create_workspace_app

LANGS = [("en-US", "en"), ("pl-PL", "pl")]


def settings_client(tmp_path: Path, settings: Settings) -> TestClient:
    app = create_workspace_app(
        settings, tmp_path / "ws", model_probe=lambda: (CATALOGUE_MODELS, 64000)
    )
    return TestClient(app, base_url=BASE)


@pytest.mark.parametrize("locale,lang", LANGS)
def test_the_polish_card_saves_the_register_and_the_review_tick(
    browser, tmp_path: Path, isolated_config_dir: Path, locale: str, lang: str  # noqa: F811
) -> None:
    client = settings_client(tmp_path, load_settings(environ={}))
    ctx, page, errors, _sent = open_settings(browser, client, locale)
    try:
        assert page.locator("#pl-h").text_content() == ui_i18n.text("sp.pl_h", lang)  # CSS caps
        formal = page.locator('input[name="pl-register"][value="formal"]')
        assert formal.is_checked() and page.locator("#pl-review").is_checked()  # the defaults
        assert page.locator("#pl-register-lock").is_hidden()
        label = page.locator("label", has=page.locator('input[value="informal"]')).inner_text()
        assert label.strip() == ui_i18n.text("sp.pl_register.informal", lang)
        page.check('input[name="pl-register"][value="informal"]')
        page.uncheck("#pl-review")
        page.click("#save")
        page.wait_for_function("document.getElementById('save-status').className.includes('ok')")
        f = client.get("/api/settings").json()["fields"]
        assert f["pl_register"]["value"] == "informal" and f["pl_review"]["value"] is False
        assert config.read_settings_file(isolated_config_dir)["pl_register"] == "informal"
        page.reload()
        page.wait_for_function(ROUTES_READY)
        assert page.locator('input[name="pl-register"][value="informal"]').is_checked()
        assert not page.locator("#pl-review").is_checked()
        # the run-mode table has the new row, named in the page's language
        row = page.locator('tr[data-feature="pl_wording"]').inner_text()
        assert ui_i18n.text("feature.pl_wording", lang) in row
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_an_environment_register_is_shown_locked(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    s = load_settings(environ={"PREP_PL_REGISTER": "informal", "PREP_PL_REVIEW": "off"})
    client = settings_client(tmp_path, s)
    ctx, page, errors, sent = open_settings(browser, client, locale)
    try:
        informal = page.locator('input[name="pl-register"][value="informal"]')
        assert informal.is_checked() and informal.is_disabled()
        review = page.locator("#pl-review")
        assert review.is_disabled() and not review.is_checked()
        lock = page.locator("#pl-register-lock")
        assert lock.is_visible() and lock.inner_text() == ui_i18n.text("sp.locked.env", lang)
        page.fill("#interviewer", "Ann Recruiter")  # another field still saves …
        page.click("#save")
        page.wait_for_function("document.getElementById('save-status').className.includes('ok')")
        assert all("pl_register" not in body for body in sent)  # … the locked ones are not sent
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


def _job_with_draft(root: Path, review: Reviewer) -> tuple[TestClient, str]:
    app = create_workspace_app(
        Settings(),
        root,
        prep_chat_factory=lambda _api: Reviewer("ollama", "qwen3-16k:14b", good_reply()),
        review_chat_factory=lambda _backend: review,
    )
    c = TestClient(app, base_url=BASE)
    slug = new_job(c)
    task = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3}).json()
    assert wait_task(c, task)["state"] == "done"
    c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Synthetic Candidate"})
    return c, slug


@pytest.mark.parametrize("locale,lang", LANGS)
def test_the_editor_says_the_draft_was_reviewed(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    c, slug = _job_with_draft(tmp_path / "ws", Reviewer("ollama", "qwen3-16k:14b",
                                                        review_reply(*JOB_REVIEW)))  # fmt: skip
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        page.click('button[data-act="review-draft"]')
        page.wait_for_selector("#editor:not([hidden])")
        line = page.locator("#ed-review").inner_text()
        register = ui_i18n.text("ed.register.formal", lang)
        head = ui_i18n.text("ed.review_ran", lang).split("{who}")[0].replace("{register}", register)
        assert line.startswith(head) and "qwen3-16k:14b" in line and "3" in line
        assert "warn" not in (page.locator("#ed-review").get_attribute("class") or "")
        values = page.eval_on_selector_all("#ed-body textarea", "els => els.map((e) => e.value)")
        assert "Proszę opisać (q1)." in values  # the reviewed Polish wording is in the editor
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()


@pytest.mark.parametrize("locale,lang", LANGS)
def test_the_editor_warns_when_the_review_fell_back(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    bad = review_reply(("q1", "experience"))  # one question back for three sent
    c, slug = _job_with_draft(tmp_path / "ws", Reviewer("ollama", "qwen3-16k:14b", bad))
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        page.click('button[data-act="review-draft"]')
        page.wait_for_selector("#editor:not([hidden])")
        review = page.locator("#ed-review")
        assert "warn" in (review.get_attribute("class") or "")
        head = ui_i18n.text("ed.review_fell_back", lang).split("(")[0]
        assert review.inner_text().startswith(head)
        notes = page.locator("#ed-notes").inner_text()
        assert ui_i18n.localize(prep.PL_REVIEW_MISMATCH, lang) in notes
        no_leftovers(page, lang)
        assert not errors, errors
    finally:
        ctx.close()

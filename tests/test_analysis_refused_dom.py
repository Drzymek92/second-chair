"""#2381 — the job page shows a refused `analyse` run on its interview row (real browser).

Headless Chrome, every request answered in-process by the workspace app (TestClient), synthetic
workspace. Skipped without Playwright or a Chrome/Chromium build (a dev-only tool).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_prep_editor_dom import LOCALES, browser, open_job  # noqa: F401 — the shared fixture
from test_workspace_app import make_client

from recruiter_copilot.llm import ANALYSIS_REFUSED_FILE

pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("locale,lang", LOCALES)
def test_refusal_line_on_the_interview_row(
    browser, tmp_path: Path, locale: str, lang: str  # noqa: F811
) -> None:
    root = tmp_path / "ws"
    c = make_client(root)
    slug = c.post("/api/jobs", json={"title": "Analyst", "primary": "en"}).json()["slug"]
    refused = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Row Refused"}).json()
    clean = c.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Row Clean"}).json()
    record = {"model": "qwen3:14b", "window": 4096, "need": 7334, "questions": ["q1"]}
    record["at"] = "2026-12-01T19:00:00"
    folder = root / "jobs" / slug / "interviews" / refused["name"]
    (folder / ANALYSIS_REFUSED_FILE).write_text(json.dumps(record), encoding="utf-8")
    ctx, page, errors = open_job(browser, c, slug, locale)
    try:
        line = page.locator(f'[data-iv-row="{refused["name"]}"] [data-analysis-refused]')
        text = line.inner_text()
        assert "7334" in text and "4096" in text and "qwen3:14b" in text
        assert ("odrzucona" in text) == (lang == "pl") and ("refused" in text) == (lang == "en")
        assert page.locator(f'[data-iv-row="{clean["name"]}"] [data-analysis-refused]').count() == 0
        assert not errors, errors
    finally:
        ctx.close()

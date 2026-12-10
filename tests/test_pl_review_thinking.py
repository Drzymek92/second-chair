"""G32 (#2402): the Polish review pass with thinking OFF while the draft keeps thinking ON.

``pl_review_thinking`` (env PREP_PL_REVIEW_THINKING, CLI --pl-review-thinking/--no-…, default on
= unchanged): off, every builder of the ``pl_wording`` row's LOCAL chat — the CLI, the workspace
factory and the eval — gets ``reasoning_effort: "none"`` through ``config.settings_for``; the
prep row's chat keeps its thinking. A cloud row is untouched. No model, no network.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from recruiter_copilot import cli
from recruiter_copilot.cli import build_parser, settings_from_args
from recruiter_copilot.config import Settings, load_settings, settings_for
from recruiter_copilot.llm import OllamaProvider, build_feature_chat, build_prep_chat_provider
from recruiter_copilot.workspace_app import _default_review_chat_factory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import eval_prep as ev  # noqa: E402


def _effort(chat: object) -> str:
    return str(getattr(chat, "reasoning_effort", "") or "")


def test_default_on_and_env(tmp_path: Path) -> None:
    def load(env: dict[str, str]) -> Settings:
        return load_settings(env_file=tmp_path / "none", environ=env, config_dir=tmp_path)

    assert load({}).pl_review_thinking is True
    assert load({"PREP_PL_REVIEW_THINKING": "off"}).pl_review_thinking is False
    assert load({"PREP_PL_REVIEW_THINKING": "on"}).pl_review_thinking is True


def test_default_sends_exactly_what_it_sent_before() -> None:
    s = Settings()
    assert settings_for(s, "pl_wording").ollama_reasoning_effort == s.ollama_reasoning_effort == ""
    assert _effort(build_feature_chat(s, "pl_wording")) == ""
    assert _effort(cli._pl_reviewer(s, io.StringIO(), ["pl"])) == ""
    assert _effort(_default_review_chat_factory(s)("local")) == ""


def test_off_turns_off_the_review_only() -> None:
    s = Settings(pl_review_thinking=False)
    assert settings_for(s, "pl_wording").ollama_reasoning_effort == "none"
    assert settings_for(s, "prep").ollama_reasoning_effort == ""  # the draft keeps thinking
    assert settings_for(s, "analysis").ollama_reasoning_effort == ""
    review = build_feature_chat(s, "pl_wording")
    assert isinstance(review, OllamaProvider) and _effort(review) == "none"
    assert _effort(build_prep_chat_provider(s, use_api=False)) == ""
    assert _effort(cli._pl_reviewer(s, io.StringIO(), ["pl"])) == "none"  # CLI
    assert _effort(_default_review_chat_factory(s)("local")) == "none"  # workspace


def test_prep_thinking_off_still_turns_off_both() -> None:
    s = Settings(prep_thinking=False)  # pl_review_thinking on (default): unchanged behaviour
    assert _effort(cli._pl_reviewer(s, io.StringIO(), ["pl"])) == "none"
    assert _effort(build_prep_chat_provider(s, use_api=False)) == "none"


def test_a_cloud_review_row_is_untouched() -> None:
    s = Settings(
        mode="mix",
        feature_backend={"pl_wording": "cloud"},
        openai_api_key="dummy-key-g32-not-real",
        pl_review_thinking=False,
    )
    assert settings_for(s, "pl_wording").ollama_reasoning_effort == ""
    assert not isinstance(build_feature_chat(s, "pl_wording"), OllamaProvider)
    # the local fallback for CV questions without the tick still drops thinking
    assert settings_for(s, "pl_wording", "local").ollama_reasoning_effort == "none"


def test_cli_and_eval_flags(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SECOND_CHAIR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("PREP_PL_REVIEW_THINKING", raising=False)
    env = ["--env-file", str(tmp_path / "none.env")]
    args = build_parser().parse_args(
        ["job", "generate", "slug", "--workspace", str(tmp_path), *env, "--no-pl-review-thinking"]
    )
    assert settings_from_args(args).pl_review_thinking is False
    args = build_parser().parse_args(
        ["job", "generate", "slug", "--workspace", str(tmp_path), *env]
    )
    assert settings_from_args(args).pl_review_thinking is True
    ap_args = type("A", (), {"prep_profile": None, "model": None, "pl_review_thinking": False})()
    assert ev.eval_overrides(ap_args)["pl_review_thinking"] is False

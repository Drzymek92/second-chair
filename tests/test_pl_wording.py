"""W4b (#2374): natural Polish questions — the register setting, the register-driven prompt rules,
the term list (prompt + deterministic warning), the PL review pass (the ``pl_wording`` registry
row, fallback, the CV-question tick rule) and the W4a carry-over (a model draft's question the plan
left out is placed in code). No model, no network, no real key: stub chats record every prompt;
every text is synthetic.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_prep import CV, OFFER, StubChat, _cv_reply, good_reply, review_reply
from test_prepare_one_pass import prepare
from test_settings import SAME
from test_workspace_app import BASE, new_job, wait_task

from recruiter_copilot import config, prep, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.cli import build_parser, main
from recruiter_copilot.config import Settings, SettingsError, load_settings, route_for
from recruiter_copilot.llm import (
    AnthropicChatProvider,
    ChatError,
    OllamaProvider,
    build_feature_chat,
)
from recruiter_copilot.models import Languages, Question
from recruiter_copilot.workspace_app import create_workspace_app

KEY = "dummy-key-w4b-not-real"
CV_LINES = [ln for ln in CV.splitlines() if ln.strip()]
JOB_REVIEW = (("q1", "experience"), ("q2", "technical"), ("q3", "experience"))


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    folder = ws.create_job(
        tmp_path / "ws", "Backend Developer", Languages("pl", "en", assess_language="en")
    )
    ws.add_offer_docs(folder, pasted_text=OFFER)
    return folder


# ── the register → the prompt rules (job, CV, repair) ───────────────────────────────────────


def test_the_job_prompt_follows_the_register_and_carries_the_term_list() -> None:
    formal = prep.build_prep_prompt("Dev", OFFER, ["pl", "en"], 45, 8, "en")
    assert prep.polish_rule("formal") in formal and "'Proszę opowiedzieć…'" in formal
    assert "Never the informal 'ty'" in formal and "never the plural 'wy'" in formal
    assert "'opisał/a'" in formal and "udało się" in formal  # gender-neutral, no slash forms
    assert "'kolegą/koleżanką'" in formal and "PRESENT-tense verb only" in formal
    assert "addressing the candidate as 'ty'" not in formal
    assert "ticket, tickety, ticketowy → zgłoszenie (system zgłoszeń)" in formal
    informal = prep.build_prep_prompt("Dev", OFFER, ["pl", "en"], 45, 8, "en", register="informal")
    assert "addressing the candidate as 'ty'" in informal and "FORMAL" not in informal
    assert "'opisał/a'" in informal and "'musiałeś'" in informal and "zgłoszenie" in informal
    english = prep.build_prep_prompt("Dev", OFFER, ["en"], 45, 8, None)
    assert "Polish wording" not in english and "Polish terms" not in english


def test_the_cv_prompt_follows_the_register_too() -> None:
    reqs = prep.validate_prep(
        good_reply(), languages=["pl", "en"], offer=OFFER, target_minutes=45
    ).requirements
    formal = prep.build_cv_prompt(CV, reqs, [], ["pl", "en"], 3)
    assert prep.polish_rule("formal") in formal and "same meaning in each" in formal
    informal = prep.build_cv_prompt(CV, reqs, [], ["pl", "en"], 3, register="informal")
    assert prep.polish_rule("informal") in informal
    assert "Polish wording" not in prep.build_cv_prompt(CV, reqs, [], ["en"], 3)


def test_the_repair_call_keeps_the_register(job_dir: Path) -> None:
    bad = good_reply()
    bad["questions"][0]["text"].pop("en")  # fails the language check → one repair call
    chat = StubChat(bad, good_reply())
    prep.draft_job_prep(job_dir, chat, register="informal")
    assert len(chat.prompts) == 2 and "YOUR PREVIOUS REPLY" in chat.prompts[1]
    assert prep.polish_rule("informal") in chat.prompts[1]
    chat = StubChat(bad, good_reply())
    draft = prep.draft_job_prep(job_dir, chat)
    assert prep.polish_rule("formal") in chat.prompts[1] and draft.pl_register == "formal"


def test_the_register_is_recorded_in_the_draft(job_dir: Path, tmp_path: Path) -> None:
    draft = prep.draft_job_prep(job_dir, StubChat(good_reply()), register="informal")
    assert draft.pl_register == "informal" and prep.load_draft(job_dir).pl_register == "informal"
    assert draft.pl_review.skipped == "off" and not draft.pl_review.ran  # no reviewer = off
    en = ws.create_job(tmp_path / "ws2", "Data Engineer", Languages("en"))
    ws.add_offer_docs(en, pasted_text=OFFER)
    reply = good_reply()
    for q in reply["questions"]:
        q["text"].pop("pl")
    plain = prep.draft_job_prep(en, StubChat(reply), reviewer=StubChat())
    assert plain.pl_register == "" and plain.pl_review.skipped == "no_polish"


# ── the setting: env / CLI / settings file, locked the D30 way ──────────────────────────────


def test_register_and_review_defaults_env_cli_and_bad_values(tmp_path: Path) -> None:
    s = load_settings(environ={})
    assert (s.pl_register, s.pl_review) == ("formal", True) and "pl_register" not in s.sources
    s = load_settings(environ={"PREP_PL_REGISTER": "Informal", "PREP_PL_REVIEW": "off"})
    assert (s.pl_register, s.pl_review) == ("informal", False)
    assert s.sources["pl_register"] == s.sources["pl_review"] == "env"
    s = load_settings(overrides={"pl_register": "formal"}, environ={"PREP_PL_REGISTER": "informal"})
    assert s.pl_register == "formal" and s.sources["pl_register"] == "cli"
    with pytest.raises(SettingsError, match="formal \\(Pan/Pani\\) or informal"):
        load_settings(environ={"PREP_PL_REGISTER": "casual"})
    args = build_parser().parse_args(["job", "generate", "x", "--pl-register", "informal"])
    assert args.pl_register == "informal"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["job", "generate", "x", "--pl-register", "casual"])
    for argv in (["serve"], ["interview", "tailor", "x"]):
        assert build_parser().parse_args([*argv, "--pl-register", "formal"]).pl_register


def test_the_settings_file_round_trip_and_a_bad_value_is_ignored(
    isolated_config_dir: Path,
) -> None:
    config.write_settings_file(isolated_config_dir, {"pl_register": "informal", "pl_review": False})
    assert config.read_settings_file(isolated_config_dir) == {
        "pl_register": "informal",
        "pl_review": False,
    }
    s = load_settings(environ={})
    assert (s.pl_register, s.pl_review) == ("informal", False)
    assert s.sources["pl_register"] == "settings"
    s = load_settings(environ={"PREP_PL_REGISTER": "formal"})  # the environment wins
    assert s.pl_register == "formal" and s.sources["pl_register"] == "env"
    config.write_settings_file(isolated_config_dir, {"pl_register": "loud", "pl_review": "yes"})
    assert config.read_settings_file(isolated_config_dir) == {}  # skipped with a warning


def test_the_settings_page_saves_both_and_an_env_value_is_locked(
    tmp_path: Path, isolated_config_dir: Path
) -> None:
    c = TestClient(create_workspace_app(load_settings(environ={}), tmp_path / "ws"), base_url=BASE)
    f = c.get("/api/settings").json()["fields"]
    assert f["pl_register"] == {"value": "formal", "source": "default", "locked": False}
    assert f["pl_review"] == {"value": True, "source": "default", "locked": False}
    r = c.put(
        "/api/settings", json={"fields": {"pl_register": "informal", "pl_review": False}},
        headers=SAME,
    )  # fmt: skip
    assert r.status_code == 200, r.text
    assert r.json()["fields"]["pl_register"]["value"] == "informal"
    assert config.read_settings_file(isolated_config_dir) == {
        "pl_register": "informal",
        "pl_review": False,
    }
    bad = c.put("/api/settings", json={"fields": {"pl_register": "casual"}}, headers=SAME)
    assert bad.status_code == 422 and "formal or informal" in bad.json()["error"]
    bad = c.put("/api/settings", json={"fields": {"pl_review": "yes"}}, headers=SAME)
    assert bad.status_code == 422 and "pl_review must be true or false" == bad.json()["error"]
    locked = load_settings(environ={"PREP_PL_REGISTER": "formal"})
    c = TestClient(create_workspace_app(locked, tmp_path / "ws"), base_url=BASE)
    assert c.get("/api/settings").json()["fields"]["pl_register"]["locked"] is True
    r = c.put("/api/settings", json={"fields": {"pl_register": "informal"}}, headers=SAME)
    assert r.status_code == 409 and "set by the environment" in r.json()["error"]
    pl = ui_i18n.localize(r.json()["error"], "pl")
    assert "forma zwracania się" in pl


# ── the term list: data file, prompt line, deterministic warning (never a rewrite) ──────────


def test_the_term_list_file_is_read_and_a_broken_one_is_empty(tmp_path: Path, caplog) -> None:
    terms = prep.load_pl_terms()
    assert prep.PL_TERMS_FILE.is_file() and len(terms) >= 3
    hits = [w for w, _t in prep.pl_term_hits("Jak obsługiwał Pan tickety i system biletów?")]
    assert hits == ["tickety", "biletów"]
    assert prep.pl_term_hits("Proszę opisać system zgłoszeń.") == []
    bad = tmp_path / "terms.json"
    bad.write_text("{not json", encoding="utf-8")
    assert prep.load_pl_terms(bad) == () and "drafting without it" in caplog.text
    assert prep.polish_terms_rule(()) == ""


def test_a_term_hit_is_a_warning_and_the_text_is_kept(job_dir: Path) -> None:
    reply = good_reply()
    reply["questions"][1]["text"]["pl"] = "Jak obsługuje Pan tickety w systemie biletów?"
    draft = prep.draft_job_prep(job_dir, StubChat(reply))
    warnings = [w for w in draft.warnings if w.startswith("Polish wording with a term")]
    assert warnings == [
        "Polish wording with a term to replace: q2 'tickety' → zgłoszenie (system zgłoszeń); "
        "q2 'biletów' → zgłoszenie (system zgłoszeń) — edit the Polish wording"
    ]
    assert draft.questions[1].text["pl"] == "Jak obsługuje Pan tickety w systemie biletów?"
    pl = ui_i18n.localize(warnings[0], "pl")
    assert pl.startswith("Polskie brzmienie z określeniem do zmiany: q2 'tickety'")
    # an edited bank / accept warns too (draft_warnings), English-only questions never
    qs = [Question(id="q1", text={"en": "tickets"}), Question(id="q2", text={"pl": "feedback"})]
    assert prep.pl_term_warnings(qs) == [
        "Polish wording with a term to replace: q2 'feedback' → informacja zwrotna — edit the "
        "Polish wording"
    ]


def test_the_form_detector_by_register() -> None:
    found = prep.pl_form_problems(
        "Opisz sytuację, w której miał Pan/Pani konflikt z kolegą/koleżanką. Jak to opisał/a?"
    )
    assert ("Opisz", "informal") in found and ("kolegą/koleżanką", "slash") in found
    assert ("opisał/a", "slash") in found and ("miał Pan/Pani", "gendered") in found
    assert prep.pl_form_problems("Proszę opisać projekt, w którym Pan/Pani pracował.")[0] == (
        "Pan/Pani pracował",
        "gendered",
    )
    clean = (
        "Proszę opowiedzieć o sytuacji, w której trzeba było użyć narzędzi CI/CD i/lub "
        "architektury frontend/backend. Jak Pan/Pani ocenia efekt? Jaki był Pana/Pani udział?"
    )
    assert prep.pl_form_problems(clean) == []
    assert prep.pl_form_problems("Opowiedz o projekcie.", "informal") == []
    assert prep.pl_form_problems("Jak Pan ocenia projekt?", "informal") == [("Pan", "formal")]
    assert prep.pl_form_problems("Jak to zrobiłeś?", "informal") == [("zrobiłeś", "gendered")]


def test_form_problems_are_a_draft_note_after_the_draft(job_dir: Path) -> None:
    draft = prep.draft_job_prep(job_dir, StubChat(good_reply()))  # the fixture says 'ty'
    note = next(w for w in draft.warnings if w.startswith("Polish wording to check"))
    assert note == (
        "Polish wording to check: q1 'Opowiedz' (the informal 'ty' form); q3 'Opisz' (the "
        "informal 'ty' form) — edit the Polish wording"
    )
    assert ui_i18n.localize(note, "pl") == (
        "Polskie brzmienie do sprawdzenia: q1 'Opowiedz' (forma „ty”); q3 'Opisz' (forma „ty”) "
        "— popraw polskie brzmienie"
    )
    informal = prep.draft_job_prep(job_dir, StubChat(good_reply()), register="informal")
    assert not [w for w in informal.warnings if w.startswith("Polish wording to check")]


# ── the PL review pass ──────────────────────────────────────────────────────────────────────


class Reviewer(StubChat):
    """A review stub that names its provider (``ollama`` = local, else cloud)."""

    def __init__(self, provider: str, model: str, *replies: object, fail: bool = False) -> None:
        super().__init__(*replies)
        self.name = f"{provider}:{model}"
        self.model_name = model
        self.fail = fail

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        if self.fail:
            raise ChatError(f"{self.name} unreachable: connection refused")
        self.systems = [*getattr(self, "systems", []), system]
        return super().complete(prompt, system, max_tokens)


def test_the_review_rewrites_only_the_polish_wording(job_dir: Path) -> None:
    before = prep.validate_prep(
        good_reply(), languages=["pl", "en"], offer=OFFER, target_minutes=45
    ).questions
    reviewer = Reviewer("ollama", "qwen3-16k:14b", review_reply(*JOB_REVIEW))
    draft = prep.draft_job_prep(job_dir, StubChat(good_reply()), reviewer=reviewer)
    r = draft.pl_review
    assert r.ran and not r.fell_back and r.reviewed == 3 and r.changed == ["q1", "q2", "q3"]
    assert (r.feature, r.backend, r.provider, r.model) == (
        "pl_wording",
        "local",
        "ollama",
        "qwen3-16k:14b",
    )
    for old, new in zip(before, draft.questions):
        assert new.text["pl"] == f"Proszę opisać ({old.id})."
        assert new.text["en"] == old.text["en"]  # only "pl" changed
        assert (new.id, new.kind, new.intent, new.requirement_ids) == (
            old.id,
            old.kind,
            old.intent,
            old.requirement_ids,
        )
        assert new.assesses_language == old.assesses_language
    prompt = reviewer.prompts[0]
    assert '"en": "Tell me about…"' in prompt and '"pl": "Opowiedz o swoim projekcie' in prompt
    assert prep.polish_rule("formal") in prompt and "same order" in prompt
    # code's own findings lead the prompt: what to fix, per question
    assert "- q1: 'Opowiedz' (the informal 'ty' form)" in prompt
    assert "- q3: 'Opisz' (the informal 'ty' form)" in prompt and "- q2:" not in prompt
    assert reviewer.systems == [prep.PL_REVIEW_SYSTEM]
    saved = json.loads((job_dir / prep.DRAFT_FILE).read_text(encoding="utf-8"))
    assert saved["pl_review"]["ran"] is True and saved["pl_register"] == "formal"
    assert not [w for w in draft.warnings if w.startswith("Polish review")]


@pytest.mark.parametrize(
    "reply,why",
    [
        (review_reply(("q1", "experience"), ("q2", "technical")), "2 question(s) back, 3 sent"),
        (review_reply(("q1", "experience"), ("q2", "technical"), ("q9", "experience")), "'q9'"),
        (review_reply(("q1", "experience"), ("q2", "knowledge"), ("q3", "experience")), "kind"),
        (review_reply(("q1", "experience"), ("q1", "experience"), ("q3", "experience")), "twice"),
        ({"questions": [{"id": "q1", "kind": "experience", "pl": " "}]}, "no Polish wording"),
        ("not json at all", "not a JSON object"),
    ],
)
def test_a_review_that_changes_ids_count_or_kinds_falls_back_with_a_note(
    job_dir: Path, reply: object, why: str
) -> None:
    draft = prep.draft_job_prep(
        job_dir, StubChat(good_reply()), reviewer=Reviewer("ollama", "m", reply)
    )
    r = draft.pl_review
    assert r.ran and r.fell_back and why in r.note and r.changed == []
    assert draft.questions[0].text["pl"] == "Opowiedz o swoim projekcie w Pythonie."
    assert prep.PL_REVIEW_MISMATCH in draft.warnings
    assert ui_i18n.localize(prep.PL_REVIEW_MISMATCH, "pl").startswith("Nie zastosowano przeglądu")


def test_a_failed_review_call_falls_back_and_never_fails_the_draft(job_dir: Path) -> None:
    draft = prep.draft_job_prep(
        job_dir, StubChat(good_reply()), reviewer=Reviewer("ollama", "m", fail=True)
    )
    assert draft.pl_review.fell_back and "unreachable" in draft.pl_review.note
    assert prep.PL_REVIEW_FAILED in draft.warnings and (job_dir / prep.DRAFT_FILE).is_file()


def test_the_review_is_off_without_a_reviewer_and_absent_without_polish(tmp_path: Path) -> None:
    en = ws.create_job(tmp_path / "ws", "Data Engineer", Languages("en"))
    ws.add_offer_docs(en, pasted_text=OFFER)
    reply = good_reply()
    for q in reply["questions"]:
        q["text"].pop("pl")
    reviewer = Reviewer("ollama", "m")
    draft = prep.draft_job_prep(en, StubChat(reply), reviewer=reviewer)
    assert reviewer.prompts == [] and draft.pl_review.skipped == "no_polish"
    qs = [Question(id="q1", text={"en": "a"})]
    assert prep.review_pl_wording(qs, ["pl", "en"], reviewer).skipped == "no_polish"
    assert reviewer.prompts == []  # no Polish wording at all → no call either


def test_the_pl_wording_row_is_in_the_registry_and_routes_like_the_others() -> None:
    assert "pl_wording" in config.FEATURE_NAMES and config.BY_FEATURE["pl_wording"].kind == "chat"
    assert "pl_wording" not in config.INTERVIEW_FEATURES  # setup-time (D16), not the interview
    s = Settings()
    r = route_for(s, "pl_wording")
    assert (r.backend, r.provider, r.model) == ("local", "ollama", config.DEFAULT_ANALYSER_MODEL)
    assert isinstance(build_feature_chat(s, "pl_wording"), OllamaProvider)
    own = Settings(feature_model={"pl_wording.local": "llama3.1:8b"})
    assert route_for(own, "pl_wording").model == "llama3.1:8b"
    assert route_for(own, "prep").model == config.DEFAULT_ANALYSER_MODEL  # its own model
    mix = load_settings(
        environ={
            "SECOND_CHAIR_MODE": "mix",
            "SECOND_CHAIR_BACKEND_PL_WORDING": "cloud",
            "SECOND_CHAIR_CLOUD_MODEL_PL_WORDING": "anthropic:claude-haiku-4-5",
            "ANTHROPIC_API_KEY": KEY,
        }
    )
    cloud = route_for(mix, "pl_wording")
    assert (cloud.backend, cloud.provider, cloud.model) == (
        "cloud",
        "anthropic",
        "claude-haiku-4-5",
    )
    assert route_for(mix, "prep").backend == "local"
    assert isinstance(build_feature_chat(mix, "pl_wording"), AnthropicChatProvider)
    assert config.cloud_features(mix) == ["pl_wording"] and not mix.data_leaves_machine()
    assert "SECOND_CHAIR_BACKEND_PL_WORDING" in config.feature_env_vars("pl_wording")
    lines = ui_i18n.si1_route_lines(mix)
    assert ui_i18n.feature_label("pl_wording", "en") in lines["en"]
    assert ui_i18n.feature_label("pl_wording", "pl") in lines["pl"]
    with pytest.raises(SettingsError, match="pl_wording is set to run in the cloud"):
        load_settings(
            environ={"SECOND_CHAIR_MODE": "mix", "SECOND_CHAIR_BACKEND_PL_WORDING": "cloud"}
        )


# ── the workspace: routing, the CV-question tick rule (fake-provider payload assertions) ────


def make(
    root: Path, settings: Settings, local: Reviewer, api: Reviewer, reviews: dict
) -> TestClient:
    """Draft stubs per backend + review stubs per backend; every prompt is recorded."""
    built: list[str] = []

    def review_factory(backend: str) -> Reviewer:
        built.append(backend)
        return reviews[backend]

    app = create_workspace_app(
        settings,
        root,
        prep_chat_factory=lambda use_api: api if use_api else local,
        review_chat_factory=review_factory,
        local_probe=lambda: True,
    )
    client = TestClient(app, base_url=BASE)
    client.review_built = built  # type: ignore[attr-defined]
    return client


def cloud_review_settings(**kw) -> Settings:
    """mix: prep may run on the api; the pl_wording row is in the cloud."""
    return Settings(
        openai_api_key=KEY,
        prep_chat_model="big-model",
        mode="mix",
        feature_backend={"pl_wording": "cloud"},
        **kw,
    )


def has_cv(prompts: list[str]) -> bool:
    return any(line in p for p in prompts for line in CV_LINES)


def test_generate_reviews_on_the_rows_route_and_says_so_before_sending(tmp_path: Path) -> None:
    local = Reviewer("ollama", "qwen3:14b", good_reply())
    cloud = Reviewer("openai-compatible", "big-model", review_reply(*JOB_REVIEW))
    c = make(tmp_path / "ws", cloud_review_settings(), local, Reviewer("x", "y"),
             {"cloud": cloud, "local": Reviewer("ollama", "m")})  # fmt: skip
    slug = new_job(c)
    r = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3, "draft_with": "local"})
    egress = r.json()["egress"]
    assert egress["job_docs"] is False and egress["cv"] is False  # the offer stays here …
    assert egress["pl_review"] == {  # … the drafted questions go to the review row
        "provider": "openai-compatible",
        "model": "big-model",
        "job_questions": True,
        "cv_questions": False,
    }
    task = wait_task(c, r.json())
    assert task["state"] == "done" and task["calls"] == 1  # the review is not a draft call
    assert len(cloud.prompts) == 1 and OFFER.splitlines()[0] not in cloud.prompts[0]
    d = c.get(f"/api/jobs/{slug}/draft").json()
    assert (
        d["pl_review"]["backend"] == "cloud" and d["pl_review"]["provider"] == "openai-compatible"
    )
    assert d["questions"][0]["text"]["pl"] == "Proszę opisać (q1)."
    assert c.review_built == ["cloud"]  # type: ignore[attr-defined]


def test_cv_questions_reach_a_cloud_review_only_on_the_tick(tmp_path: Path) -> None:
    cv_review = review_reply(*[(f"cv{i}", "experience") for i in (1, 2, 3)])
    # tick off: the CV part drafts locally (the D12 rule) and its review stays local too
    local = Reviewer("ollama", "qwen3:14b", _cv_reply())
    api = Reviewer("openai-compatible", "big-model", good_reply())
    reviews = {
        "cloud": Reviewer("openai-compatible", "big-model", review_reply(*JOB_REVIEW)),
        "local": Reviewer("ollama", "qwen3:14b", cv_review),
    }
    c = make(tmp_path / "ws1", cloud_review_settings(), local, api, reviews)
    slug = new_job(c)
    r = prepare(c, slug, draft_with="api")
    assert r.json()["task"]["egress"]["pl_review"]["cv_questions"] is False
    task = wait_task(c, r.json()["task"])
    assert task["parts"]["job"]["state"] == "done" and task["parts"]["cv"]["state"] == "done"
    sent_cloud = api.prompts + reviews["cloud"].prompts
    assert sent_cloud and not has_cv(sent_cloud)  # nothing from the CV left the machine
    assert "Proszę opisać (q1)" not in "".join(reviews["local"].prompts)
    assert len(reviews["local"].prompts) == 1 and '"cv1"' in reviews["local"].prompts[0]
    assert '"cv1"' not in "".join(reviews["cloud"].prompts)
    view = c.get(f"/api/interviews/{slug}/{r.json()['name']}/prepare").json()
    assert view["pl_review"]["job"]["backend"] == "cloud"
    assert view["pl_review"]["cv"]["backend"] == "local" and view["pl_register"] == "formal"
    # tick on: both parts and both reviews may go to the cloud
    cloud_reviews = Reviewer("openai-compatible", "big-model", review_reply(*JOB_REVIEW), cv_review)
    api = Reviewer("openai-compatible", "big-model", good_reply(), _cv_reply())
    c = make(tmp_path / "ws2", cloud_review_settings(), Reviewer("ollama", "m"), api,
             {"cloud": cloud_reviews, "local": Reviewer("ollama", "m")})  # fmt: skip
    slug = new_job(c)
    r = prepare(c, slug, draft_with="api", send_candidate_docs=True)
    assert r.json()["task"]["egress"]["pl_review"]["cv_questions"] is True
    assert wait_task(c, r.json()["task"])["state"] == "done"
    assert len(cloud_reviews.prompts) == 2 and '"cv1"' in cloud_reviews.prompts[1]
    assert c.review_built == ["cloud"]  # type: ignore[attr-defined]


def test_tailor_without_the_tick_reviews_the_cv_questions_locally(tmp_path: Path) -> None:
    from test_prep_profile import cv_reply_unlinked

    cv_review = review_reply(*[(f"cv{i}", "experience") for i in (1, 2, 3)])
    reviews = {
        "cloud": Reviewer("openai-compatible", "big"),
        "local": Reviewer("ollama", "m", cv_review),
    }
    local = Reviewer("ollama", "m", cv_reply_unlinked())
    c = make(tmp_path / "ws", cloud_review_settings(), local, Reviewer("x", "y"), reviews)
    slug = new_job(c)
    name = prepare(c, slug, generate=False).json()["name"]
    off = c.post(f"/api/interviews/{slug}/{name}/tailor", json={"n": 3}).json()
    assert off["egress"] == {}  # nothing leaves: neither the CV nor its questions
    assert wait_task(c, off)["state"] == "done"
    assert reviews["cloud"].prompts == [] and len(reviews["local"].prompts) == 1


def test_the_off_switch_and_a_job_without_polish_make_no_review_call(tmp_path: Path) -> None:
    local = Reviewer("ollama", "m", good_reply())
    reviews = {"local": Reviewer("ollama", "m"), "cloud": Reviewer("x", "y")}
    c = make(tmp_path / "ws", Settings(pl_review=False), local, Reviewer("x", "y"), reviews)
    slug = new_job(c)
    task = wait_task(c, c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3}).json())
    assert task["state"] == "done" and reviews["local"].prompts == []
    assert c.get(f"/api/jobs/{slug}/draft").json()["pl_review"]["skipped"] == "off"
    assert c.review_built == []  # type: ignore[attr-defined]


def test_a_review_provider_that_cannot_be_built_falls_back_visibly(tmp_path: Path) -> None:
    def broken(_backend: str):
        raise ChatError("pl_wording is set to run in the cloud on anthropic, but no key is held")

    app = create_workspace_app(
        Settings(),
        tmp_path / "ws",
        prep_chat_factory=lambda _api: Reviewer("ollama", "m", good_reply()),
        review_chat_factory=broken,
    )
    c = TestClient(app, base_url=BASE)
    slug = new_job(c)
    task = wait_task(c, c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3}).json())
    assert task["state"] == "done"  # the draft stands
    d = c.get(f"/api/jobs/{slug}/draft", headers={"X-UI-Lang": "pl"}).json()
    assert d["pl_review"]["fell_back"] and "no key is held" in d["pl_review"]["note"]
    assert ui_i18n.localize(prep.PL_REVIEW_FAILED, "pl") in d["warnings"]


def test_the_cli_review_line_and_the_tick_rule(tmp_path: Path, monkeypatch) -> None:
    from recruiter_copilot import cli

    out = io.StringIO()
    settings = cloud_review_settings()
    assert cli._pl_reviewer(settings, out, ["en"]) is None  # no Polish: no reviewer
    chat = cli._pl_reviewer(settings, out, ["pl", "en"])
    assert chat.model_name == "big-model" and "WILL be sent to openai-compatible" in out.getvalue()
    out = io.StringIO()
    chat = cli._pl_reviewer(settings, out, ["pl", "en"], cv=True, send_docs=False)
    assert isinstance(chat, OllamaProvider) and "Polish review on this machine" in out.getvalue()
    out = io.StringIO()
    cli._pl_reviewer(settings, out, ["pl", "en"], cv=True, send_docs=True)
    assert "the drafted CV questions WILL be sent" in out.getvalue()
    assert cli._pl_reviewer(cloud_review_settings(pl_review=False), out, ["pl"]) is None
    think_off = cli._pl_reviewer(Settings(prep_thinking=False), io.StringIO(), ["pl"])
    assert think_off.reasoning_effort == "none"


def test_main_generate_with_the_review_off_makes_one_call(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "ws"
    job = ws.create_job(root, "Backend Developer", Languages("pl", "en", assess_language="en"))
    ws.add_offer_docs(job, pasted_text=OFFER)
    chat = StubChat(good_reply())
    monkeypatch.setattr("recruiter_copilot.llm.build_chat_provider", lambda settings: chat)
    monkeypatch.setenv("PREP_PL_REVIEW", "off")
    out = io.StringIO()
    rc = main(
        ["job", "generate", job.name, "--pl-register", "informal", "--workspace", str(root),
         "--env-file", str(tmp_path / "none.env")],
        out=out,
    )  # fmt: skip
    assert rc == 0 and len(chat.prompts) == 1 and "Polish review" not in out.getvalue()
    assert prep.polish_rule("informal") in chat.prompts[0]
    assert prep.load_draft(job).pl_review.skipped == "off"


# ── the W4a carry-over: a model draft's question the plan left out is placed in code ────────


def _knowledge_reply() -> dict:
    """The 12-07 shape: two knowledge questions in no section (there is no 'knowledge' one)."""
    reply = good_reply()
    reply["questions"][1]["kind"] = "knowledge"
    reply["questions"].append(
        {
            "id": "q4",
            "kind": "knowledge",
            "text": {"pl": "Na czym polega indeks?", "en": "What is an index?"},
            "intent": "SQL basics",
            "expected_signals": ["B-tree"],
            "requirement_ids": [],
            "assesses_language": False,
        }
    )
    sections = reply["plan"]["sections"]
    sections[2]["question_ids"] = []  # q2 in no section
    return reply


def test_a_question_left_out_of_the_plan_is_placed_without_a_repair_call(job_dir: Path) -> None:
    chat = StubChat(_knowledge_reply())
    ratio = {"experience": 50, "technical": 0, "knowledge": 50, "behavioural": 0}
    draft = prep.draft_job_prep(job_dir, chat, n_questions=4, ratio=ratio)
    assert len(chat.prompts) == 1 and draft.stats.first_try_valid  # no repair call
    assert draft.stats.placed_questions == ["q2 → technical", "q4 → technical"]
    tech = next(s for s in draft.plan.sections if s.name == "technical")
    assert tech.question_ids == ["q2", "q4"] and draft.plan.total_minutes == 45
    note = (
        "Placed q2 in 'technical' (the model left it out of the plan) — check that the section fits"
    )
    assert note in draft.warnings
    assert ui_i18n.localize(note, "pl").startswith("Umieszczono q2 w sekcji „część techniczna”")


def test_placement_rules_shared_requirement_kind_and_language() -> None:
    plan = {
        "sections": [
            {"name": "intro", "minutes": 5, "question_ids": []},
            {"name": "experience", "minutes": 20, "question_ids": ["q1"]},
            {"name": "technical", "minutes": 10, "question_ids": []},
            {"name": "language check", "minutes": 10, "question_ids": []},
        ]
    }
    qs = [
        Question(id="q1", text={}, kind="technical", requirement_ids=["r1"]),
        Question(id="q2", text={}, kind="technical", requirement_ids=["r1"]),  # shares r1 → q1's
        Question(id="q3", text={}, kind="behavioural"),  # → experience
        Question(id="q4", text={}, kind="knowledge"),  # → technical
        Question(id="q5", text={}, kind="experience", assesses_language=True),  # → language
    ]
    out, placed = prep.place_unplaced_questions(plan, qs)
    assert placed == [
        "q2 → experience",
        "q3 → experience",
        "q4 → technical",
        "q5 → language check",
    ]
    assert plan["sections"][1]["question_ids"] == ["q1"]  # the input is not mutated
    assert out["sections"][1]["question_ids"] == ["q1", "q2", "q3"]
    # a malformed plan or a question listed twice is left for the validator
    assert prep.place_unplaced_questions({"sections": "x"}, qs) == ({"sections": "x"}, [])
    twice = {"sections": [{"name": "intro", "minutes": 45, "question_ids": ["q1", "q1"]}]}
    assert prep.place_unplaced_questions(twice, qs[:1])[1] == []


def test_an_edited_draft_is_never_placed_in_code(job_dir: Path) -> None:
    v = prep.validate_prep(
        _knowledge_reply(), languages=["pl", "en"], offer=OFFER, target_minutes=45
    )  # an edit / accept: no kind_ratio → the recruiter's arrangement is checked as it is
    assert "plan: question 'q2' must appear in exactly one section, found 0" in v.errors
    assert v.placed == []


def test_new_notes_and_refusals_have_a_polish_form() -> None:
    for m in (
        prep.PL_REVIEW_FAILED,
        prep.PL_REVIEW_MISMATCH,
        "Placed q3 in 'experience' (the model left it out of the plan) — check that the section fits",
        "pl_register must be formal or informal",
        "pl_review must be true or false",
    ):
        assert ui_i18n.known(m) and ui_i18n.localize(m, "pl") != m, m


def test_a_review_reply_is_parsed_after_think_blocks() -> None:
    qs = [Question(id="q1", text={"pl": "Opowiedz o projekcie.", "en": "Tell me."})]
    reply = "<think>…</think>" + json.dumps(review_reply(("q1", "experience")))
    chat = SimpleNamespace(
        name="ollama:m",
        model_name="m",
        complete=lambda *a, **k: SimpleNamespace(text=reply, input_tokens=9, output_tokens=4),
    )
    rec = prep.review_pl_wording(qs, ["pl", "en"], chat)
    assert rec.changed == ["q1"] and qs[0].text == {"pl": "Proszę opisać (q1).", "en": "Tell me."}
    assert (rec.input_tokens, rec.output_tokens) == (9, 4)

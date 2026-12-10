"""#2373 (W4a): question types (``Question.kind``) and the type mix set at generation.

Schema round-trip + old files, the ratio contract (prep + server), the validator's ±1 rule,
the prompt's per-type rules and counts, CV-tailored kinds, the cockpit payload and the report's
by-type grouping. Stub chat only — no model, no GPU; every workspace is a ``tmp_path``; every
offer / CV is synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_prep import CV, OFFER, StubChat, _cv_reply, good_reply
from test_prepare_one_pass import prepare
from test_workspace_app import Chats, make_client, new_job, wait_task

from recruiter_copilot import prep, ui_i18n
from recruiter_copilot import workspace as ws
from recruiter_copilot.models import (
    DEFAULT_QUESTION_KIND,
    QUESTION_KINDS,
    Consent,
    InterviewPlan,
    Languages,
    PlanSection,
    ProviderDisclosure,
    Profile,
    Question,
    QuestionAnalysis,
    Report,
    Session,
    dumps,
    from_dict,
    load_json,
    loads,
    to_dict,
)
from recruiter_copilot.report import findings_by_kind, render_html, render_markdown
from recruiter_copilot.server import question_view
from recruiter_copilot.store import SESSION_FILE
from recruiter_copilot.templates import apply_template, load_template, save_template

LANGS = Languages(primary="pl", secondary="en", assess_language="en")


def _q(qid: str, kind: str | None = None) -> Question:
    q = Question(id=qid, text={"pl": f"Opowiedz o {qid}.", "en": f"Tell me about {qid}."})
    if kind is not None:
        q.kind = kind
    return q


def _job(tmp_path: Path) -> Path:
    folder = ws.create_job(tmp_path / "ws", "Backend Developer", LANGS)
    ws.add_offer_docs(folder, pasted_text=OFFER)
    return folder


def _reply(kinds: list[str | None]) -> dict:
    """good_reply's shape with one question per entry of ``kinds`` (None = no "kind" key)."""
    reply = good_reply()
    base = reply["questions"][0]
    qs = []
    for i, kind in enumerate(kinds, start=1):
        q = {**base, "id": f"q{i}", "text": {"pl": f"Pytanie {i}?", "en": f"Question {i}?"}}
        q.pop("kind", None)
        if kind is not None:
            q["kind"] = kind
        qs.append(q)
    reply["questions"] = qs
    reply["plan"]["sections"][1]["question_ids"] = [q["id"] for q in qs]  # experience
    for s in reply["plan"]["sections"][2:]:
        s["question_ids"] = []
    reply["plan"]["sections"] = [
        s for s in reply["plan"]["sections"] if s["name"] != "language check"
    ]
    reply["plan"]["sections"][1]["minutes"] = 24  # 5 + 24 + 6 + 6 + 4 = 45 (no language check)
    return reply


MIX_8 = ["experience"] * 3 + ["technical"] * 2 + ["knowledge"] * 2 + ["behavioural"]


# ── 1. schema: the field, its default, the round trips ─────────────────────────────────────


def test_kind_round_trips_and_old_files_load_with_the_documented_default() -> None:
    q = _q("q1", "technical")
    assert to_dict(q)["kind"] == "technical" and loads(Question, dumps(q)) == q
    old = {"id": "q1", "text": {"pl": "Opowiedz o zespole"}}  # a file older than the field
    assert from_dict(Question, old).kind == DEFAULT_QUESTION_KIND == "experience"
    odd = from_dict(Question, {**old, "kind": "philosophy"})  # hand-edited: loads, reads default
    assert odd.kind == "philosophy" and odd.kind_or_default() == "experience"
    assert QUESTION_KINDS == ("experience", "technical", "knowledge", "behavioural")


def test_an_old_bundle_job_and_template_load_and_keep_kinds_through_the_round_trip(
    tmp_path: Path,
) -> None:
    job = _job(tmp_path)
    spec = ws.load_job(job)
    spec.questions = [_q("q1", "knowledge"), _q("q2", "behavioural")]
    ws.save_job(job, spec)
    assert [q.kind for q in ws.load_job(job).questions] == ["knowledge", "behavioural"]

    # job.json without the key (pre-#2373) loads, schema stays v1
    raw = json.loads((job / ws.JOB_FILE).read_text(encoding="utf-8"))
    for q in raw["questions"]:
        del q["kind"]
    (job / ws.JOB_FILE).write_text(json.dumps(raw), encoding="utf-8")
    assert [q.kind for q in ws.load_job(job).questions] == ["experience", "experience"]
    ws.save_job(job, spec)  # back to typed

    # bundle: a new interview copies the kinds (fresh_question keeps them) …
    bundle = ws.create_interview(job, "Synthetic Person", "2026-12-07")
    session = load_json(Session, bundle / SESSION_FILE)
    assert [q.kind for q in session.questions] == ["knowledge", "behavioural"]
    # … and an old session.json without the key still loads
    raw_s = json.loads((bundle / SESSION_FILE).read_text(encoding="utf-8"))
    for q in raw_s["questions"]:
        q.pop("kind")
    (bundle / SESSION_FILE).write_text(json.dumps(raw_s), encoding="utf-8")
    old = load_json(Session, bundle / SESSION_FILE)
    assert [q.kind for q in old.questions] == ["experience", "experience"]
    assert old.schema_version == 1

    # template: saved, loaded and applied with the kinds; an old template without them loads
    root = tmp_path / "ws"  # templates live under the workspace root
    path, _ = save_template(root, "kinds", spec.questions, LANGS)
    assert [q["kind"] for q in json.loads(path.read_text(encoding="utf-8"))["questions"]] == [
        "knowledge",
        "behavioural",
    ]
    assert [q.kind for q in load_template(root, "kinds").questions] == [
        "knowledge",
        "behavioural",
    ]
    other = ws.create_job(tmp_path / "ws", "Other", LANGS)
    apply_template(other, "kinds")
    assert [q.kind for q in ws.load_job(other).questions] == ["knowledge", "behavioural"]
    raw_t = json.loads(path.read_text(encoding="utf-8"))
    for q in raw_t["questions"]:
        del q["kind"]
    path.write_text(json.dumps(raw_t), encoding="utf-8")
    assert [q.kind for q in load_template(root, "kinds").questions] == ["experience"] * 2


# ── 2. the ratio contract ──────────────────────────────────────────────────────────────────


def test_kind_counts_largest_remainder_rule() -> None:
    default = prep.DEFAULT_KIND_RATIO
    assert default == {"experience": 40, "technical": 25, "knowledge": 20, "behavioural": 15}
    assert prep.kind_counts(default, 8) == {
        "experience": 3,
        "technical": 2,
        "knowledge": 2,
        "behavioural": 1,
    }
    assert list(prep.kind_counts(default, 3).values()) == [1, 1, 1, 0]
    assert list(prep.kind_counts(default, 10).values()) == [4, 3, 2, 1]  # 2.5 → tie to earlier
    even = dict.fromkeys(QUESTION_KINDS, 25)
    assert list(prep.kind_counts(even, 2).values()) == [1, 1, 0, 0]  # ties → earlier types
    only = {"experience": 0, "technical": 100, "knowledge": 0, "behavioural": 0}
    assert list(prep.kind_counts(only, 5).values()) == [0, 5, 0, 0]
    for n in range(1, 31):
        assert sum(prep.kind_counts(default, n).values()) == n


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({"experience": 50, "technical": 25, "knowledge": 20, "behavioural": 15}, "add up to 100"),
        ({"experience": -10, "technical": 60, "knowledge": 35, "behavioural": 15}, "whole number"),
        (dict.fromkeys(QUESTION_KINDS, 0), "add up to 100, got 0"),  # all zero
        ({"experience": 40.5, "technical": 24.5, "knowledge": 20, "behavioural": 15}, "whole"),
        ({"experience": True, "technical": 59, "knowledge": 25, "behavioural": 15}, "whole"),
        ({"experience": 100, "technical": 0, "knowledge": 0}, "a share for each"),
        ({**prep.DEFAULT_KIND_RATIO, "trivia": 0}, "a share for each"),
        ([40, 25, 20, 15], "a share for each"),
    ],
)
def test_kind_ratio_is_refused_unless_whole_shares_add_up_to_100(raw: object, error: str) -> None:
    errors = prep.kind_ratio_errors(raw)
    assert errors and error in errors[0], errors
    with pytest.raises(prep.PrepError):
        prep.kind_ratio(raw)
    pl = ui_i18n.localize(errors[0], "pl")  # the server's refusal is localised
    assert ui_i18n.known(errors[0]) and pl != errors[0] and "{" not in pl, (errors[0], pl)


def test_a_valid_ratio_and_the_default() -> None:
    assert prep.kind_ratio_errors({"experience": 100, "technical": 0, "knowledge": 0,
                                   "behavioural": 0}) == []  # fmt: skip
    assert prep.kind_ratio(None) == prep.DEFAULT_KIND_RATIO
    assert prep.kind_ratio({"behavioural": 25, "knowledge": 25, "technical": 25, "experience": 25})
    assert list(prep.kind_ratio(dict.fromkeys(QUESTION_KINDS, 25))) == list(QUESTION_KINDS)


def test_server_refuses_a_bad_ratio_on_generate_and_prepare_localised(tmp_path: Path) -> None:
    c = make_client(tmp_path / "ws", Chats())
    slug = new_job(c)
    for bad, needle in [
        ({"experience": 50, "technical": 25, "knowledge": 20, "behavioural": 15}, "add up to 100"),
        ({"experience": -5, "technical": 50, "knowledge": 40, "behavioural": 15}, "whole number"),
        (dict.fromkeys(QUESTION_KINDS, 0), "add up to 100, got 0"),
    ]:
        r = c.post(
            f"/api/jobs/{slug}/generate",
            json={"n_questions": 3, "kind_ratio": bad},
            headers={"X-UI-Lang": "pl"},
        )
        assert r.status_code == 422 and needle in r.json()["error"], r.text
        assert r.json()["message"] != r.json()["error"]  # Polish
        p = prepare(c, slug, kind_ratio=bad)
        assert p.status_code == 422 and needle in p.json()["error"], p.text
    folder = tmp_path / "ws" / ws.JOBS_DIR / slug / ws.INTERVIEWS_DIR
    assert not folder.exists() or not any(folder.iterdir())  # a refused ratio creates nothing
    assert c.get(f"/api/jobs/{slug}").json()["defaults"]["kind_ratio"] == prep.DEFAULT_KIND_RATIO


def test_the_chosen_ratio_is_sent_and_recorded_in_the_draft(tmp_path: Path) -> None:
    chat = StubChat(good_reply())
    c = make_client(tmp_path / "ws", Chats(chat))
    slug = new_job(c)
    ratio = {"experience": 70, "technical": 30, "knowledge": 0, "behavioural": 0}
    r = c.post(f"/api/jobs/{slug}/generate", json={"n_questions": 3, "kind_ratio": ratio})
    assert r.status_code == 200, r.text
    assert wait_task(c, r.json())["state"] == "done"
    draft = c.get(f"/api/jobs/{slug}/draft").json()
    assert draft["kind_ratio"] == ratio
    assert draft["kind_counts"] == {"experience": 2, "technical": 1, "knowledge": 0,
                                    "behavioural": 0}  # fmt: skip
    assert "draft exactly 2 experience and 1 technical questions" in chat.prompts[0]
    assert "(no knowledge or behavioural question)" in chat.prompts[0]
    assert [q["kind"] for q in draft["questions"]] == ["experience", "technical", "experience"]


def test_prepare_sends_the_ratio_to_the_job_part(tmp_path: Path) -> None:
    chat = StubChat(good_reply(), _cv_reply())
    c = make_client(tmp_path / "ws", Chats(chat))
    slug = new_job(c)
    ratio = {"experience": 34, "technical": 33, "knowledge": 33, "behavioural": 0}
    r = prepare(c, slug, kind_ratio=ratio)
    assert r.status_code == 200, r.text
    assert wait_task(c, r.json()["task"])["state"] == "done"
    assert "draft exactly 1 experience, 1 technical and 1 knowledge questions" in chat.prompts[0]
    name = r.json()["name"]
    view = c.get(f"/api/interviews/{slug}/{name}/prepare").json()
    assert view["kind_counts"] == {"experience": 1, "technical": 1, "knowledge": 1,
                                   "behavioural": 0}  # fmt: skip
    kinds = {q["id"]: q["kind"] for q in view["questions"]}
    assert kinds["q2"] == "technical" and all(k in QUESTION_KINDS for k in kinds.values())


# ── 3. the validator: a kind on every question, the ±1 mix rule ─────────────────────────────


def _validate(reply: dict, ratio: dict | None = prep.DEFAULT_KIND_RATIO) -> list[str]:
    return prep.validate_prep(
        reply, languages=["pl", "en"], offer=OFFER, target_minutes=45, kind_ratio=ratio
    ).errors


def test_a_model_draft_needs_a_valid_kind_on_every_question() -> None:
    errors = _validate(_reply([*MIX_8[:-1], None]))
    assert errors == [
        "questions[7] (q8): question kind is missing — use one of experience, technical, "
        "knowledge, behavioural"
    ]
    errors = _validate(_reply([*MIX_8[:-1], "trivia"]))
    assert errors == [
        "questions[7] (q8): question kind 'trivia' is not one of experience, technical, "
        "knowledge, behavioural"
    ]
    assert _validate(_reply([*MIX_8[:-1], " Behavioral "])) == []  # US spelling, case, spaces
    # an edit / accept (no ratio): a missing kind reads as the default, any mix is fine
    v = prep.validate_prep(
        _reply([None] * 8), languages=["pl", "en"], offer=OFFER, target_minutes=45
    )
    assert v.errors == [] and {q.kind for q in v.questions} == {"experience"}
    assert _validate(_reply(["experience"] * 8), None) == []


@pytest.mark.parametrize(
    ("kinds", "ok"),
    [
        (MIX_8, True),  # exactly 3/2/2/1
        (["experience"] * 4 + ["technical"] + ["knowledge"] * 2 + ["behavioural"], True),  # ±1
        (["experience"] * 2 + ["technical"] * 3 + ["knowledge"] * 3, True),  # every type ±1
        (["experience"] * 5 + ["technical"] + ["knowledge"] + ["behavioural"], False),  # +2 / -1
        (["experience"] * 8, False),
        (["technical"] * 3 + ["knowledge"] * 3 + ["behavioural"] * 2, False),  # no experience
    ],
)
def test_kind_counts_must_be_within_one_of_the_requested(kinds: list[str], ok: bool) -> None:
    errors = _validate(_reply(kinds))
    assert (errors == []) is ok, errors
    if not ok:
        assert errors[0].startswith("questions: kind counts experience ")
        assert errors[0].endswith(
            "of the requested experience 3, technical 2, knowledge 2, behavioural 1"
        )


def test_the_mix_applies_to_the_number_of_questions_the_draft_has() -> None:
    # 7 questions (one short of the asked 8): judged against kind_counts(ratio, 7) = 3/2/1/1
    assert prep.kind_counts(prep.DEFAULT_KIND_RATIO, 7) == {
        "experience": 3,
        "technical": 2,
        "knowledge": 1,
        "behavioural": 1,
    }
    assert _validate(_reply(MIX_8[:-1])) == []


def test_a_mix_off_draft_is_repaired_with_the_reason_in_the_repair_prompt(tmp_path: Path) -> None:
    job = _job(tmp_path)
    chat = StubChat(_reply(["experience"] * 8), _reply(MIX_8))
    draft = prep.draft_job_prep(job, chat)
    assert draft.stats.first_try_valid is False and draft.stats.repair_used is True
    assert len(chat.prompts) == 2 and "kind counts experience 8" in chat.prompts[1]
    assert prep.count_kinds(draft.questions) == prep.kind_counts(prep.DEFAULT_KIND_RATIO, 8)
    assert draft.kind_ratio == prep.DEFAULT_KIND_RATIO
    assert draft.kind_counts == {"experience": 3, "technical": 2, "knowledge": 2, "behavioural": 1}
    on_disk = json.loads((job / prep.DRAFT_FILE).read_text(encoding="utf-8"))
    assert on_disk["kind_counts"] == draft.kind_counts
    assert [q["kind"] for q in on_disk["questions"]] == MIX_8


def test_a_mix_still_off_after_the_repair_raises_and_writes_nothing(tmp_path: Path) -> None:
    job = _job(tmp_path)
    with pytest.raises(prep.PrepError) as e:
        prep.draft_job_prep(job, StubChat(_reply(["experience"] * 8), _reply(["knowledge"] * 8)))
    assert e.value.reasons[0].startswith("questions: kind counts experience 0, technical 0")
    assert not (job / prep.DRAFT_FILE).exists()


def test_a_bad_ratio_is_refused_before_any_model_call(tmp_path: Path) -> None:
    chat = StubChat()
    with pytest.raises(prep.PrepError):
        prep.draft_job_prep(_job(tmp_path), chat, ratio=dict.fromkeys(QUESTION_KINDS, 10))
    assert chat.prompts == []


def test_accept_keeps_the_kinds_and_the_editor_body_carries_them(tmp_path: Path) -> None:
    job = _job(tmp_path)
    draft = prep.draft_job_prep(job, StubChat(_reply(MIX_8)))
    reply = prep._draft_as_reply(draft)  # noqa: SLF001 — the editor's own body shape
    assert [q["kind"] for q in reply["questions"]] == MIX_8
    draft.questions[0].kind = "behavioural"  # the recruiter's edit; any mix is accepted
    prep.accept_draft(job, draft)
    assert [q.kind for q in ws.load_job(job).questions] == ["behavioural", *MIX_8[1:]]


@pytest.mark.parametrize("lang", ["en", "pl"])
def test_every_new_validator_reason_reads_as_a_sentence(lang: str) -> None:
    reasons = [
        _validate(_reply([*MIX_8[:-1], None]))[0],
        _validate(_reply([*MIX_8[:-1], "trivia"]))[0],
        _validate(_reply(["experience"] * 8))[0],
    ]
    plain = prep.plain_reasons(reasons, lang)
    assert all(p != r and "[" not in p for p, r in zip(plain, reasons)), plain
    if lang == "pl":
        assert "doświadczenie 8" in plain[2] and "wiedza 2" in plain[2], plain[2]
        assert "postawa" in plain[0], plain[0]
    else:
        assert plain[2].startswith("The question types do not follow the requested mix")
        assert plain[0] == (
            "Question 8 needs a type: experience, technical, knowledge or behavioural."
        )


# ── 4. the prompt: counts + per-type rules (the Polish register line untouched) ─────────────


def test_prompt_carries_the_counts_and_the_per_type_rules() -> None:
    p = prep.build_prep_prompt("Dev", OFFER, ["pl", "en"], 45, 8, "en")
    assert (
        "kind is the question type, one of experience, technical, knowledge, behavioural: draft "
        "exactly 3 experience, 2 technical, 2 knowledge and 1 behavioural questions." in p
    )
    exp = p.index("experience = the candidate's PAST experience")
    assert p.index("never a hypothetical") > exp  # the past-only rule is the experience rule
    tech = p.index("technical = ")
    know = p.index("knowledge = ")
    beh = p.index("behavioural = character and teamwork")
    assert exp < tech < know < beh
    for form in ("'Explain how…'", "'Walk me through…'", "'What is the difference between…'"):
        assert p.index(form) > tech
    assert "Open questions only, every kind: never start with a yes/no opener" in p
    assert "'Do you', 'Have you', 'Czy'" in p
    assert '"kind": "..."' in p
    # W4b (#2374) replaced the 'ty' line with the register rule (formal by default)
    assert prep.polish_rule("formal") in p
    custom = prep.build_prep_prompt(
        "Dev", OFFER, ["en"], 45, 4, None, counts={"experience": 0, "technical": 4,
                                                   "knowledge": 0, "behavioural": 0}
    )  # fmt: skip
    assert (
        "draft exactly 4 technical questions (no experience or knowledge or behavioural" in custom
    )


# ── CV-tailored questions: typed, not counted toward the mix ────────────────────────────────


def test_cv_questions_get_a_kind_and_do_not_count_toward_the_mix(tmp_path: Path) -> None:
    job = _job(tmp_path)
    prep.draft_job_prep(job, StubChat(good_reply()))
    prep.accept_draft(job)
    cv_file = tmp_path / "cv.md"
    cv_file.write_text(CV, encoding="utf-8")
    bundle = ws.create_interview(job, "Synthetic Person", "2026-12-07", cv_file=cv_file)
    reply = _cv_reply()
    reply["questions"][0]["kind"] = "technical"
    reply["questions"][2]["kind"] = "nonsense"
    chat = StubChat(reply, _cv_reply())
    qs = prep.draft_cv_questions(bundle, chat, n=3)
    assert "kind = the question type, one of experience, technical, knowledge, behavioural" in (
        chat.prompts[0]
    )
    assert "nonsense" in chat.prompts[1]  # the bad kind went to the repair call
    assert [q.kind for q in qs] == ["experience"] * 3  # the repaired reply had no kinds: default
    v = prep.validate_cv_questions(
        {"questions": [{**q, "kind": "technical"} for q in _cv_reply()["questions"]]},
        languages=["pl", "en"],
        requirement_ids={"r1", "r2", "r3"},
        cv=CV,
        taken=set(),
        n=3,
    )
    assert v.errors == [] and {q.kind for q in v.questions} == {"technical"}  # no mix rule


def test_cv_accept_route_keeps_the_kind(tmp_path: Path) -> None:
    errors: list[str] = []
    q = prep.parse_question(
        {"id": "cv1", "text": {"pl": "a", "en": "b"}, "kind": "knowledge"},
        "questions[0]",
        ["pl", "en"],
        errors,
    )
    assert errors == [] and q.kind == "knowledge"


# ── display: cockpit payload, report grouping ───────────────────────────────────────────────


def test_cockpit_payload_carries_the_kind() -> None:
    assert question_view(_q("q1", "knowledge"), LANGS)["kind"] == "knowledge"
    assert question_view(_q("q2"), LANGS)["kind"] == "experience"
    assert question_view(_q("q3", "odd"), LANGS)["kind"] == "experience"


def _report(kinds: dict[str, str]) -> Report:
    return Report(
        session_id="synthetic",
        generated_at="2026-12-07T10:00:00+00:00",
        disclosure=ProviderDisclosure(Profile.LOCAL, "stub-stt", "stub-chat"),
        consent=Consent("Recruiter", "2026-12-07T09:00:00+00:00", "verbal", True),
        analyses=[
            QuestionAnalysis("q1", summary="a", score=4, confidence=0.8),
            QuestionAnalysis("q2", not_evidenced=True),
            QuestionAnalysis("q3", summary="c", score=3, confidence=0.6),
            QuestionAnalysis("q4", summary="d", score=5, confidence=0.9),
        ],
        question_kinds=kinds,
    )


def test_report_groups_findings_by_type() -> None:
    rep = _report({"q1": "technical", "q2": "experience", "q3": "technical", "q4": "behavioural"})
    groups = findings_by_kind(rep)
    assert [(k, [qa.question_id for qa in qas]) for k, qas in groups] == [
        ("experience", ["q2"]),
        ("technical", ["q1", "q3"]),
        ("behavioural", ["q4"]),
    ]
    md = render_markdown(rep)
    assert md.index("### Experience questions (1)") < md.index("#### q2 — NOT EVIDENCED")
    assert md.index("### Technical questions (2)") < md.index("#### q1 — score 4/5")
    assert md.index("#### q3 — score 3/5") < md.index("### Behavioural questions (1)")
    assert "Knowledge questions" not in md  # an empty group is left out
    html = render_html(rep)
    assert "<h3>Technical questions (2)</h3>" in html and "<h4>q1 — score 4/5" in html


def test_report_of_one_type_or_without_kinds_renders_as_before() -> None:
    plain = render_markdown(_report({}))
    one = render_markdown(_report(dict.fromkeys(["q1", "q2", "q3", "q4"], "experience")))
    assert plain == one and "### q1 — score 4/5" in plain and "questions (" not in plain
    assert render_html(_report({})) == render_html(
        _report(dict.fromkeys(["q1", "q2", "q3", "q4"], "experience"))
    )


def test_build_report_takes_the_kinds_from_the_session(tmp_path: Path) -> None:
    from recruiter_copilot.analysis import AnalysisResult  # noqa: PLC0415
    from recruiter_copilot.config import load_settings  # noqa: PLC0415
    from recruiter_copilot.report import build_report  # noqa: PLC0415

    job = _job(tmp_path)
    bundle = ws.create_interview(job, "Synthetic Person", "2026-12-07")
    session = load_json(Session, bundle / SESSION_FILE)
    session.questions = [_q("q1", "technical"), _q("q2")]
    session.plan = InterviewPlan(sections=[PlanSection("technical", 10, ["q1", "q2"])])
    rep = build_report(
        session,
        AnalysisResult(analyses=[QuestionAnalysis("q1"), QuestionAnalysis("q2")]),
        load_settings(environ={}, env_file=Path("/nonexistent")),
        generated_at="2026-12-07T10:00:00+00:00",
    )
    assert rep.question_kinds == {"q1": "technical", "q2": "experience"}

"""Offline tests for scripts/eval_prep.py's deterministic scorers (#2042) — no model, no GPU.

Every draft here is hand-made and synthetic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import eval_prep as ev  # noqa: E402


def _q(qid: str, en: str = "", pl: str = "", reqs: list[str] | None = None, lang: bool = False):
    text = {k: v for k, v in (("en", en), ("pl", pl)) if v}
    return {"id": qid, "text": text, "requirement_ids": reqs or [], "assesses_language": lang}


def _draft(questions: list[dict], sections: list[dict], languages=("en",)) -> dict:
    return {
        "languages": list(languages),
        "target_minutes": 45,
        "requirements": [
            {"id": "r1", "kind": "must", "grounded": True},
            {"id": "r2", "kind": "must", "grounded": True},
            {"id": "r3", "kind": "nice", "grounded": False},
        ],
        "questions": questions,
        "plan": {"target_minutes": 45, "sections": sections},
    }


def test_hypothetical_matches_anywhere_per_language() -> None:
    d = _draft(
        [
            _q("q1", en="Walk us through how you would model a star schema."),
            _q("q2", en="Imagine the pipeline fails at 3 am."),
            _q("q3", en="Tell me about a time you modelled a star schema."),
            _q("q4", pl="Jak byś zaprojektował API?", en="Tell me about an API you built."),
            _q("q5", pl="Co byś zrobił, gdyby baza padła?"),
            _q("q6", pl="Wyobraź sobie awarię."),
            _q("q7", pl="Jakbyś opisał swój zespół?"),
            _q("q8", pl="Opowiedz o sytuacji, gdy optymalizowałeś zapytanie."),
        ],
        [],
        languages=("pl", "en"),
    )
    assert ev.hypothetical_questions(d) == ["q1", "q2", "q4", "q5", "q6", "q7"]


def test_language_patterns_apply_only_to_their_language() -> None:
    # a Polish wording is never checked against the English pattern and vice versa
    d = _draft([_q("q1", pl="imagine — to słowo po angielsku"), _q("q2", en="Czy is Polish")], [])
    assert ev.hypothetical_questions(d) == []
    assert ev.closed_questions(d) == []


def test_closed_counts_only_yes_no_openers() -> None:
    d = _draft(
        [
            _q("q1", en="Do you use Airflow?"),
            _q("q2", en="Have you ever led a migration?"),
            _q("q3", en="What tools do you use for monitoring?"),  # not an opener
            _q("q4", pl="Czy posiadaliście znajomość niemieckiego?"),
            _q("q5", pl="Opisz, czy i jak testowałeś kod."),  # 'czy' mid-sentence
            _q("q6", en="  Can you describe a SQL query you tuned?"),
            _q("q7", pl="Czyściłeś kiedyś dane?"),  # 'Czy' only as a prefix of a word
        ],
        [],
        languages=("pl", "en"),
    )
    assert ev.closed_questions(d) == ["q1", "q2", "q4", "q6"]


def test_nonlang_in_language_check() -> None:
    d = _draft(
        [_q("q1", en="a", lang=True), _q("q2", en="b"), _q("q3", en="c")],
        [
            {"name": "technical", "minutes": 20, "question_ids": ["q3"]},
            {"name": "Language_Check", "minutes": 5, "question_ids": ["q1", "q2"]},
        ],
    )
    assert ev.nonlang_in_language_check(d) == ["q2"]


def test_unlinked_and_unprobed_musts() -> None:
    d = _draft([_q("q1", en="a", reqs=["r1"])], [])
    assert ev.unlinked_requirements(d) == ["r2", "r3"]
    assert ev.unlinked_requirements(d, "must") == ["r2"]


def test_score_draft_numbers() -> None:
    d = _draft(
        [_q("q1", en="Do you know SQL?", reqs=["r1"]), _q("q2", pl="tylko po polsku", reqs=["r2"])],
        [
            {"name": "intro", "minutes": 5, "question_ids": []},
            {"name": "technical", "minutes": 40, "question_ids": ["q1", "q2"]},
        ],
        languages=("pl", "en"),
    )
    s = ev.score_draft(d)
    assert s["grounded_pct"] == 66.7
    assert s["lang_coverage"] == "0/2"  # neither question has both wordings
    assert s["plan_sum"] == "45/45"
    assert s["closed"] == ["q1"]
    assert s["unprobed_musts"] == [] and s["unlinked"] == ["r3"]


def test_stats_row_splits_first_and_repair_calls() -> None:
    calls = [
        {"input_tokens": 760, "output_tokens": 2000, "truncation": []},
        {"input_tokens": 2300, "output_tokens": 2100, "truncation": ["context"]},
    ]
    row = ev.stats_row({"first_try_valid": False, "repair_used": True, "wall_seconds": 99}, calls)
    assert row["prompt_tok_first"] == 760 and row["prompt_tok_repair"] == 2300
    assert row["truncation"] == ["context"] and row["calls"] == 2
    assert ev.stats_row(None, [])["prompt_tok_first"] is None


def test_recording_chat_records_each_call_and_delegates() -> None:
    class Inner:
        name = "stub"
        model_name = "m"
        context_window = 4096

        def complete(self, prompt, system=None, max_tokens=None):
            return SimpleNamespace(
                text="{}", input_tokens=len(prompt), output_tokens=1, truncation_signals=()
            )

    chat = ev.RecordingChat(Inner())
    chat.complete("abc", system="s")
    chat.complete("abcdef")
    assert [c["input_tokens"] for c in chat.calls] == [3, 6]
    assert [c["answer_chars"] for c in chat.calls] == [2, 2]  # #2047: len("{}")
    assert ev.stats_row(None, chat.calls)["answer_chars"] == [2, 2]
    assert chat.context_window == 4096 and chat.model_name == "m"


def test_summary_and_rescore(tmp_path: Path) -> None:
    d = _draft(
        [_q("q1", en="How would you test it?", reqs=["r1", "r2"])],
        [{"name": "technical", "minutes": 45, "question_ids": ["q1"]}],
    )
    d["stats"] = {"first_try_valid": True, "wall_seconds": 40.0}
    (tmp_path / "en_data_run1.json").write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "unknown_run1.json").write_text(json.dumps(d), encoding="utf-8")  # skipped
    rows = ev.rescore(tmp_path)
    assert [(r["offer"], r["run"]) for r in rows] == [("en_data", 1)]
    table = ev.summarise(rows)
    assert "| en_data | 1 | 1/1 | 0/1 | 40.0 |" in table
    assert ev.main(["--rescore", str(tmp_path)]) == 0


def test_unlinked_questions_and_nice_lines_without_requirement() -> None:
    d = _draft([_q("q1", en="a", reqs=["r1"]), _q("q2", en="b")], [])
    assert ev.unlinked_questions(d) == ["q2"]
    offer = (
        "# Job\n## Must have\n- SQL\n## Nice to have\n- dbt\n- Terraform (IaC)\n## Benefits\n- x\n"
    )
    d["requirements"] = [{"id": "r1", "kind": "nice", "source_quote": "Terraform"}]
    assert ev.nice_lines_without_requirement(d, offer) == ["dbt"]
    assert ev.score_draft(d, offer)["nice_missing"] == ["dbt"]
    assert ev.score_draft(d)["nice_missing"] == []  # no offer → not scored


def test_prep_thinking_flag_becomes_a_settings_override() -> None:
    """#2047: --prep-thinking/--no-prep-thinking → prep_thinking; omitted → None (env/default)."""
    import argparse

    ns = argparse.Namespace(prep_profile=None, model=None, prep_thinking=False)
    assert ev.eval_overrides(ns)["prep_thinking"] is False
    ns.prep_thinking = None
    assert ev.eval_overrides(ns)["prep_thinking"] is None


def test_main_rejects_unknown_offer(tmp_path: Path) -> None:
    assert ev.main(["--offers", "nope", "--out", str(tmp_path / "x")]) == 2


# ── #2373: question types ───────────────────────────────────────────────────────────────────


def _typed(qid: str, kind: str | None, en: str) -> dict:
    q = _q(qid, en=en)
    if kind is not None:
        q["kind"] = kind
    return q


def test_hypothetical_counts_only_experience_questions() -> None:
    d = _draft(
        [
            _typed("q1", "experience", "How would you handle a late delivery?"),
            _typed("q2", "knowledge", "Explain how you would partition a large table."),
            _typed("q3", "technical", "Walk me through how you would debug a slow join."),
            _typed("q4", "behavioural", "Imagine a teammate disagrees with your design."),
            _typed("q5", None, "What would you change in your last project?"),  # old: experience
            _typed("q6", "odd", "Imagine a new stack."),  # unknown kind reads as experience
        ],
        [],
    )
    assert ev.hypothetical_questions(d) == ["q1", "q5", "q6"]
    assert ev.score_draft(d)["hypothetical"] == ["q1", "q5", "q6"]


def test_kind_mix_against_the_requested_ratio() -> None:
    kinds = ["experience"] * 3 + ["technical"] * 2 + ["knowledge"] * 2 + ["behavioural"]
    d = _draft([_typed(f"q{i}", k, "Tell me.") for i, k in enumerate(kinds, 1)], [])
    m = ev.kind_mix(d)
    assert m["kind_counts"] == {"experience": 3, "technical": 2, "knowledge": 2, "behavioural": 1}
    assert m["kind_requested"] == m["kind_counts"] and m["kind_mix_ok"] and m["kind_max_dev"] == 0
    d["questions"][0]["kind"] = "behavioural"  # 2/2/2/2: every type within ±1
    assert ev.kind_mix(d)["kind_mix_ok"] is True
    for q in d["questions"]:
        q.pop("kind")  # an old draft: all experience → 8 vs 3
    m = ev.kind_mix(d)
    assert m["kind_mix_ok"] is False and m["kind_max_dev"] == 5
    d["kind_ratio"] = {"experience": 100, "technical": 0, "knowledge": 0, "behavioural": 0}
    assert ev.kind_mix(d)["kind_mix_ok"] is True  # the draft's own ratio is the reference
    assert ev.kind_mix(_draft([], []))["kind_mix_ok"] is False  # no questions: not "within"


def test_summary_reports_the_type_mix_share_and_totals() -> None:
    base = {"grounded_pct": 100.0, "lang_coverage": "1/1", "plan_sum": "45/45", "n_requirements": 2}
    base.update({k: [] for k in ev.COUNT_KEYS})
    rows = [
        {**base, "offer": "en_data", "valid": True, "first_try_valid": True, "wall_s": 30.0,
         "kind_mix_ok": True},
        {**base, "offer": "en_data", "valid": True, "first_try_valid": False, "wall_s": 50.0,
         "kind_mix_ok": False},
        {"offer": "pl_backend", "valid": False, "first_try_valid": False, "wall_s": 70.0},
    ]  # fmt: skip
    table = ev.summarise(rows)
    assert table.splitlines()[0].endswith("| type mix ±1 |")
    assert "| en_data | 2 | 1/2 |" in table and table.splitlines()[2].endswith("| 1/2 |")
    assert table.splitlines()[3].endswith("| 0/0 |")  # no valid pl_backend draft
    assert "All offers: valid 1st 1/3 · type mix within ±1 1/2 valid drafts · mean time 50.0 s" in (
        table
    )


def test_kind_ratio_flag() -> None:
    assert ev.parse_ratio(None) is None
    assert ev.parse_ratio("50,30,10,10") == {
        "experience": 50,
        "technical": 30,
        "knowledge": 10,
        "behavioural": 10,
    }
    for bad in ("50,30,10", "50,30,10,20", "a,b,c,d", "-10,60,40,10"):
        try:
            ev.parse_ratio(bad)
        except ev.prep.PrepError:
            continue
        raise AssertionError(f"{bad!r} was accepted")
    assert ev.main(["--kind-ratio", "50,50,50,50", "--rescore", "x"]) == 2


def test_stats_row_counts_kind_problems_of_the_first_try() -> None:
    s = {"first_try_errors": ["questions: kind counts experience 8, … ", "plan: missing section"]}
    assert ev.stats_row(s, [])["first_try_kind_errors"] == 1


# ── #2374 (W4b): the Polish-wording rubric ──────────────────────────────────────────────────


def test_pl_2sg_forms() -> None:
    for wording in (
        "Opowiedz o sytuacji, gdy zespół miał opóźnienie.",
        "Opisz swój ostatni projekt.",
        "Jak rozwiązałeś problem z wydajnością?",
        "Jak rozwiązałaś problem?",
        "Co byś zmienił, gdybyś mógł? Mógłbyś podać przykład.",
        "Jaka była twoja rola?",
        "Jak wykorzystujesz Pythona na co dzień?",
        "Czego nauczyło cię to doświadczenie?",
        "Wyjaśnij różnicę między REST a gRPC.",
    ):
        assert ev.pl_hits(wording)["pl_2sg"], wording
    for wording in (
        "Proszę opowiedzieć o sytuacji, w której trzeba było szybko naprawić błąd.",
        "Jak Pan podchodzi do przeglądu kodu?",
        "Na czym polega różnica między REST a gRPC?",
        "Jaki był Pana udział w naszym projekcie?",  # "nasz" is not a verb
        "Proszę wyjaśnić, czym jest arkusz kalkulacyjny.",
        "Co udało się osiągnąć w poprzednim zespole?",
    ):
        assert ev.pl_hits(wording)["pl_2sg"] == [], wording


def test_pl_slash_and_gendered_forms() -> None:
    hits = ev.pl_hits("Jak Pan/Pani opisał/a projekt? Czy był(a) Pan zadowolony?")
    assert hits["pl_slash"] == ["opisał/a", "był(a)"]
    assert ev.pl_hits("Proszę użyć narzędzi CI/CD i/lub Terraform.")["pl_slash"] == []
    assert ev.pl_hits("Konflikt z kolegą/koleżanką?")["pl_slash"] == ["kolegą/koleżanką"]
    assert ev.pl_hits("Architektura frontend/backend.")["pl_slash"] == []
    assert ev.pl_hits("Pan/Pani pracował z zespołem?")["pl_gendered"] == ["Pan/Pani pracował"]
    assert ev.pl_hits("Jaki był Pana/Pani udział?")["pl_gendered"] == []  # a noun, not a verb
    gendered = (
        "Kiedy musiał Pan zmienić plan?",
        "Jak Pani zrobiła migrację?",
        "Jak Pan nie prowadził zespołu?",
        "Gdy musiałeś zmienić plan…",
        "Co zrobiłaby Pani inaczej?",
    )
    for wording in gendered:
        assert ev.pl_hits(wording)["pl_gendered"], wording
    for wording in (
        "Proszę opowiedzieć, jak udało się zmienić plan.",
        "Jaki był Pana udział w projekcie?",  # "był" agrees with "udział"
        "Jak wyglądał zespół, w którym Pan pracuje?",
    ):
        assert ev.pl_hits(wording)["pl_gendered"] == [], wording


def test_pl_terms_and_pan_pani() -> None:
    hits = ev.pl_hits("Jak Pan obsługiwał tickety w systemie biletów? Pani feedback?")
    assert hits["pl_terms"] == ["tickety", "biletów", "feedback"]
    assert hits["pl_pan_pani"] == ["Pan", "Pani"]
    assert ev.pl_hits("Proszę opisać system zgłoszeń.")["pl_terms"] == []
    assert ev.pl_hits("Opowiedz o panelu.")["pl_pan_pani"] == []  # "panel" is not "Pan"


def test_pl_case_flags_a_nominative_name_after_a_preposition() -> None:
    """G34: the 12-07 q8 kind ("między Kafka a RabbitMQ") — synthetic wordings."""
    hit = ev.pl_hits
    assert hit("Na czym polega różnica między Kafka a RabbitMQ?")["pl_case"] == ["między Kafka"]
    assert hit("Różnica między Redis a Memcached?")["pl_case"] == [
        "między Redis",
        "między Memcached",
    ]
    assert hit("Jak pracował Pan z Docker i Kubernetes?")["pl_case"] == [
        "z Docker",
        "z Kubernetes",
    ]
    assert hit("Co działa pod Linux?")["pl_case"] == ["pod Linux"]
    assert hit("Przed Jenkins był inny system?")["pl_case"] == ["Przed Jenkins"]
    for clean in (
        "Na czym polega różnica między Kafką a RabbitMQ?",  # declined; camel-case left as is
        "Na czym polega różnica między Django a FastAPI?",  # -o / acronym: usually undeclined
        "Jak praca z Dockerem i Kubernetesem wpłynęła na zespół?",  # instrumental -em
        "Czego nauczył się Pan z Pythona?",  # z + genitive -a is valid
        "Jak wyglądała praca z AWS i SQL?",  # all-caps: left out
        "Z Pana doświadczenia: co było najtrudniejsze?",  # Pan/Pani forms are not names
        "Jaka jest różnica między kolejką a tematem?",  # lower-case Polish nouns
        "Co Pan robił przed Panią z zespołu?",
    ):
        assert hit(clean)["pl_case"] == [], clean


def test_pl_sie_flags_a_sentence_ending_on_sie() -> None:
    """G34: the 12-07 q7 kind ("Jak to rozwiązywało się?") — synthetic wordings."""
    hit = ev.pl_hits
    assert hit("Jak to rozwiązywało się?")["pl_sie"] == ["rozwiązywało się"]
    two = "Proszę opisać konflikt w zespole. Jak to zakończyło się?"
    assert hit(two)["pl_sie"] == ["zakończyło się"]
    assert hit("Czego nauczył Pan się")["pl_sie"] == ["Pan się"]  # no full stop: the end counts
    for clean in (
        "Jak to się rozwiązało?",
        "Co udało się osiągnąć w projekcie?",
        "Udało się?",  # too short to judge
        "Jak to się skończyło, i co Pan zmienił?",
    ):
        assert hit(clean)["pl_sie"] == [], clean
    assert ev.sentence_final_sie("") == []


def test_pl_rubric_counts_the_new_categories() -> None:
    d = _draft(
        [
            _q("q1", en="Compare.", pl="Na czym polega różnica między Kafka a RabbitMQ?"),
            _q("q2", en="Resolve?", pl="Jak to rozwiązywało się?"),
        ],
        [],
        languages=("pl", "en"),
    )
    r = ev.pl_rubric(d)
    assert r["pl_case"] == ["q1"] and r["pl_sie"] == ["q2"]
    assert r["pl_words"]["pl_case"] == ["między Kafka"]
    assert {"pl_case", "pl_sie"} <= set(ev.PL_KEYS)


def test_pl_rubric_on_a_draft_and_its_review_record() -> None:
    d = _draft(
        [
            _q("q1", en="Tell me.", pl="Opowiedz o tickecie."),
            _q("q2", en="Describe.", pl="Proszę opisać projekt, który Pan prowadził."),
            _q("q3", en="Only English."),
        ],
        [],
        languages=("pl", "en"),
    )
    r = ev.pl_rubric(d)
    assert r["pl_questions"] == 2
    assert r["pl_2sg"] == ["q1"] and r["pl_terms"] == ["q1"]
    assert r["pl_pan_pani"] == ["q2"] and r["pl_gendered"] == ["q2"] and r["pl_slash"] == []
    assert r["pl_words"]["pl_terms"] == ["tickecie"]
    assert r["pl_review_ran"] is False and r["pl_review_s"] is None  # a pre-W4b draft
    d["pl_register"] = "formal"
    d["pl_review"] = {"ran": True, "fell_back": True, "wall_seconds": 12.5, "backend": "local",
                      "model": "m"}  # fmt: skip
    r = ev.pl_rubric(d)
    assert (r["pl_review_ran"], r["pl_review_fell_back"], r["pl_review_s"]) == (True, True, 12.5)
    assert r["pl_review_route"] == "local:m" and r["pl_register"] == "formal"
    assert ev.score_draft(d)["pl_2sg"] == ["q1"]
    en_only = ev.pl_rubric(_draft([_q("q1", en="Tell me about it.")], []))
    assert en_only["pl_questions"] == 0 and all(en_only[k] == [] for k in ev.PL_KEYS)


def test_summary_has_the_polish_table_only_with_polish() -> None:
    base = {"grounded_pct": 100.0, "lang_coverage": "1/1", "plan_sum": "45/45", "n_requirements": 2}
    base.update({k: [] for k in ev.COUNT_KEYS})
    pl = {**base, **{k: [] for k in ev.PL_KEYS}}
    rows = [
        {**pl, "offer": "pl_backend", "valid": True, "pl_questions": 8, "pl_2sg": ["q1", "q2"],
         "pl_register": "formal", "pl_review_ran": True, "pl_review_s": 20.0},
        {**pl, "offer": "pl_backend", "valid": True, "pl_questions": 8, "pl_terms": ["q3"],
         "pl_register": "formal", "pl_review_ran": True, "pl_review_fell_back": True,
         "pl_review_s": 30.0},
        {**base, "offer": "en_data", "valid": True, "pl_questions": 0},
    ]  # fmt: skip
    table = ev.summarise(rows)
    row = "| pl_backend | 2 | 8.0 | formal | 1.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 2/2 | 1/2 | 25.0 |"
    assert row in table and "| name case | final się |" in table
    assert "| en_data | 1 | 8.0" not in table and ev.summarise_pl(rows[2:]) == ""


def test_extra_offer_file_is_registered(tmp_path: Path) -> None:
    offer = tmp_path / "offer.txt"
    offer.write_text("Job ad", encoding="utf-8")
    ev.register_offer("ad", "Analyst", offer, "pl,en", "en")
    try:
        title, path, langs = ev.OFFERS["ad"]
        assert (title, Path(path), langs.codes(), langs.assess_language) == (
            "Analyst",
            offer.resolve(),
            ["pl", "en"],
            "en",
        )
        assert (ev.FIXTURES / path).read_text(encoding="utf-8") == "Job ad"  # absolute wins
    finally:
        ev.OFFERS.pop("ad")

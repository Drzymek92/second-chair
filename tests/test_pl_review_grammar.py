"""G34 (#2402): the PL review pass's grammar rules — ``się`` placement, a foreign name declined
after its preposition (or a rephrasing), the other language's meaning kept, natural phrasing over
stiff impersonal forms. Prompt text only (no model, no network); synthetic questions.
"""

from __future__ import annotations

from recruiter_copilot import prep
from recruiter_copilot.models import Question


def _qs() -> list[Question]:
    return [
        Question(
            "q1",
            {
                "en": "What is the difference between Kafka and RabbitMQ?",
                "pl": "Na czym polega różnica między Kafka a RabbitMQ?",
            },
            kind="knowledge",
        ),
        Question(
            "q2",
            {"en": "How did you resolve it?", "pl": "Jak to rozwiązywało się?"},
            kind="behavioural",
        ),
    ]


def test_the_review_prompt_carries_the_grammar_rules() -> None:
    prompt = prep.build_pl_review_prompt(_qs(), ["pl", "en"])
    rule = prep.pl_grammar_rule("en")
    assert rule in prompt
    assert "'Jak to się rozwiązało?'" in rule and "'się' never ends a question" in rule
    assert "'między Kafką a RabbitMQ'" in rule and "rephrase so no" in rule
    assert "keep the English meaning" in rule and "gender rule above still wins" in rule
    # code's own findings lead the prompt (review prompt only)
    assert "- q1: 'między Kafka' (decline the name after the preposition)" in prompt
    assert "- q2: 'rozwiązywało się' ('się' at the end of the question)" in prompt
    # the W4b rules stay, in order: register, grammar, terms
    assert prompt.index(prep.polish_rule("formal")) < prompt.index(rule)
    assert prompt.index(rule) < prompt.index(prep.polish_terms_rule())


def test_the_rules_ban_nothing_of_the_formal_register() -> None:
    rule = prep.pl_grammar_rule("en")
    for formal in ("Pan", "Pani", "Proszę opowiedzieć", "Proszę opisać"):
        assert f"never '{formal}" not in rule and f"not '{formal}" not in rule
    informal = prep.build_pl_review_prompt(_qs(), ["pl", "en"], register="informal")
    assert rule in informal  # register-blind


def test_without_a_reference_language_the_meaning_rule_stays_generic() -> None:
    assert "keep the meaning: nothing added or dropped" in prep.pl_grammar_rule(None)
    pl_only = [Question("q1", {"pl": "Jak to rozwiązywało się?"})]
    assert prep.pl_grammar_rule(None) in prep.build_pl_review_prompt(pl_only, ["pl"])


def test_grammar_hints() -> None:
    hints = prep.pl_grammar_hints
    assert hints("Różnica między Kafka a Redis?") == [
        ("między Kafka", "decline the name after the preposition"),
        ("między Redis", "decline the name after the preposition"),
    ]
    assert [w for w, _ in hints("Jak pracował zespół z Docker?")] == ["z Docker"]
    assert [w for w, _ in hints("Jakie narzędzia wykorzystywało się?")] == ["wykorzystywało się"]
    for clean in (
        "Na czym polega różnica między Kafką a RabbitMQ?",
        "Różnica między Django a FastAPI?",
        "Czego nauczył się zespół z Pythona?",
        "Jak praca z Dockerem wyglądała u Pana?",
        "Co Pan sądzi o rozmowie z Panem Kowalskim?",
        "Jak to się rozwiązało?",
        "Udało się?",
        "",
    ):
        assert hints(clean) == [], clean


def test_only_the_review_prompt_changes() -> None:
    rule_bit = "'się' never ends a question"
    job = prep.build_prep_prompt("Dev", "Offer: Python, Kafka.", ["pl", "en"], 45, 8, "en")
    assert rule_bit not in job
    # the draft note (pl_form_problems) is untouched: grammar hints are not recruiter warnings
    assert prep.pl_form_problems("Jak to rozwiązywało się? Różnica między Kafka a Redis?") == []

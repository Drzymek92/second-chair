"""G45 (#2402): a strong-match span for a question asked but never marked.

``UNMARKED_SPAN_MIN_CONFIDENCE`` (default 0.85 since 12-09, user's choice; ``off`` = the W7 rule:
only a marked question opens a window): with ``--derive-unsaved`` in a session with marks, a never-marked question whose matched interviewer line scores
at or above the threshold opens a window as if that line had been clicked — the same earliest-
matched-line anchor and the same ends-at-the-next-question rules (D25). A weaker match still only
closes other windows.

Synthetic transcripts only — no real call, no model, no network. Scores come from the existing
lexical matcher (D16/D21): the verbatim q3 line scores 1.05, "And the payment queue incident,
what happened?" 0.91, "Any production incident?" 0.74 and "Do you have questions about the
queue?" 0.525 against the bank below.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recruiter_copilot.analysis import assign_answers
from recruiter_copilot.cli import build_parser, settings_from_args
from recruiter_copilot.config import Settings, SettingsError, load_settings
from recruiter_copilot.models import (
    Candidate,
    Consent,
    Job,
    Languages,
    Question,
    QuestionState,
    Session,
    Speaker,
    TranscriptLine,
)
from recruiter_copilot.spans import build_timeline, derived_segments, line_matches

IV, CA = Speaker.INTERVIEWER, Speaker.CANDIDATE

Q1 = "Describe the ingestion pipeline you built with Airflow?"
Q2 = "How do you test SQL transformations in dbt?"
Q3 = "Tell me about a production incident with the payment queue?"
STRONG = Q3  # 1.05
MID_HIGH = "And the payment queue incident, what happened?"  # 0.91
MID = "Any production incident?"  # 0.74
WEAK = "Do you have questions about the queue?"  # 0.525 — the 12-01 closing-line kind


def _session() -> Session:
    return Session(
        id="synthetic-unmarked",
        created_at="2026-12-09T09:00:00+00:00",
        job=Job("Data engineer"),
        candidate=Candidate("Synthetic Candidate"),
        questions=[
            Question("q1", {"en": Q1}),
            Question("q2", {"en": Q2}),
            Question("q3", {"en": Q3}),
        ],
        languages=Languages(primary="en"),
        consent=Consent(
            informed_by="i", informed_at="2026-12-09", method="verbal", candidate_agreed=True
        ),
    )


def _ln(t: float, text: str, who: Speaker = CA, dur: float = 4.0) -> TranscriptLine:
    return TranscriptLine(t, t + dur, text, who, "en")


def _mark(s: Session, qid: str, at: float) -> None:
    q = s.question(qid)
    q.state, q.asked_at = QuestionState.ASKED, at


def _call(q3_line: str) -> list[TranscriptLine]:
    """q2 is asked and marked; q3 is asked at 260 (never marked), answered at 265 and 290."""
    return [
        _ln(200.0, Q2, IV),
        _ln(205.0, "I compare outputs with dbt tests."),
        _ln(260.0, q3_line, IV),
        _ln(265.0, "The payment queue stalled; I rolled back the release."),
        _ln(290.0, "Then we added a dead-letter queue."),
    ]


def _marked_session() -> Session:
    s = _session()
    _mark(s, "q2", 210.0)
    return s


def test_scores_the_fixtures_rely_on():
    bank = _session().questions
    scores = {
        text: line_matches([_ln(0.0, text, IV)], bank)[0] for text in (STRONG, MID, WEAK, MID_HIGH)
    }
    assert all(m is not None and m[0] == "q3" for m in scores.values())
    assert scores[STRONG][1] >= 0.95 and scores[MID_HIGH][1] >= 0.85
    assert 0.65 <= scores[MID][1] < 0.85 and 0.45 <= scores[WEAK][1] < 0.65


def test_off_is_the_w7_rule():
    s, lines = _marked_session(), _call(STRONG)
    assert build_timeline(s, lines) == build_timeline(s, lines, unmarked_min_confidence=None)
    assert build_timeline(s, lines).unmarked == frozenset()
    answers = assign_answers(s, lines, derive_unsaved=True)
    assert "q3" not in answers  # never marked → no window, no matcher span
    assert [ln.t_start for ln in answers["q2"]] == [205.0]


def test_strong_unmarked_line_opens_a_window():
    s, lines = _marked_session(), _call(STRONG)
    derived: dict = {}
    answers = assign_answers(
        s, lines, derive_unsaved=True, derived=derived, unmarked_min_confidence=0.85
    )
    assert [ln.t_start for ln in answers["q3"]] == [265.0, 290.0]
    assert derived["q3"] == (260.0, lines[-1].t_end)
    # q2's window still ends before q3's line; nothing is written back to the session
    assert [ln.t_start for ln in answers["q2"]] == [205.0]
    assert s.question("q3").asked_at is None and s.question("q3").state is QuestionState.PENDING


def test_weak_unmarked_line_opens_none():
    s = _marked_session()
    for text in (WEAK, MID):
        answers = assign_answers(s, _call(text), derive_unsaved=True, unmarked_min_confidence=0.85)
        assert "q3" not in answers
        assert [ln.t_start for ln in answers["q2"]] == [205.0]  # it still ENDS q2's window


def test_threshold_is_inclusive_and_monotone():
    s, lines = _marked_session(), _call(MID)
    score = line_matches([lines[2]], s.questions)[0][1]
    assert "q3" in assign_answers(s, lines, derive_unsaved=True, unmarked_min_confidence=score)
    assert "q3" in assign_answers(s, lines, derive_unsaved=True, unmarked_min_confidence=0.7)
    assert "q3" not in assign_answers(
        s, lines, derive_unsaved=True, unmarked_min_confidence=score + 0.01
    )


def test_window_starts_at_the_earliest_matched_line_like_a_click():
    """A weaker ask 30 s before the strong one is the anchor, as it would be for a click there."""
    s = _marked_session()
    lines = [
        _ln(200.0, Q2, IV),
        _ln(205.0, "I compare outputs with dbt tests."),
        _ln(230.0, MID, IV),
        _ln(235.0, "Yes, one with payments."),
        _ln(260.0, STRONG, IV),
        _ln(265.0, "The payment queue stalled."),
    ]
    tl = build_timeline(s, lines, unmarked_min_confidence=0.85)
    assert tl.unmarked == frozenset({"q3"}) and tl.starts["q3"] == 230.0
    assert tl.clicks["q3"] == 260.0 and tl.anchors["q3"].t_start == 230.0
    assert derived_segments(s, "q3", lines, timeline=tl) == [(230.0, lines[-1].t_end)]


def test_unmarked_window_ends_at_the_next_questions_line():
    s = _session()
    _mark(s, "q1", 330.0)  # q1 said at 300, clicked at 330
    lines = [
        _ln(100.0, STRONG, IV),  # q3 asked, never marked
        _ln(105.0, "The payment queue stalled."),
        _ln(300.0, Q1, IV),
        _ln(305.0, "A nightly Airflow DAG."),
    ]
    answers = assign_answers(s, lines, derive_unsaved=True, unmarked_min_confidence=0.85)
    assert [ln.t_start for ln in answers["q3"]] == [105.0]
    assert [ln.t_start for ln in answers["q1"]] == [305.0]


def test_skipped_saved_and_transcript_only_are_untouched():
    lines = _call(STRONG)
    skipped = _marked_session()
    skipped.question("q3").state = QuestionState.SKIPPED
    assert "q3" not in assign_answers(
        skipped, lines, derive_unsaved=True, unmarked_min_confidence=0.85
    )
    # derivation off: the threshold alone changes nothing
    s = _marked_session()
    assert assign_answers(s, lines, unmarked_min_confidence=0.85) == assign_answers(s, lines)
    # a transcript-only session (no mark at all) keeps the matcher path, threshold or not
    bare = _session()
    assert assign_answers(
        bare, lines, derive_unsaved=True, unmarked_min_confidence=0.85
    ) == assign_answers(bare, lines, derive_unsaved=True)


def test_default_threshold_acts_only_with_derivation_and_marks():
    """User 12-09: the 0.85 default opens q3's window only with --derive-unsaved and a mark."""
    u = Settings().unmarked_span_min_confidence
    assert u == 0.85
    lines = _call(STRONG)
    s = _marked_session()
    assert "q3" in assign_answers(s, lines, derive_unsaved=True, unmarked_min_confidence=u)
    assert assign_answers(s, lines, unmarked_min_confidence=u) == assign_answers(s, lines)
    bare = _session()
    assert assign_answers(
        bare, lines, derive_unsaved=True, unmarked_min_confidence=u
    ) == assign_answers(bare, lines, derive_unsaved=True)


# ── the setting: env, CLI, validation ────────────────────────────────────────────────────────


def _load(tmp_path: Path, env: dict[str, str]) -> object:
    return load_settings(env_file=tmp_path / "none", environ=env, config_dir=tmp_path)


def test_setting_default_085_and_env(tmp_path: Path):
    assert _load(tmp_path, {}).unmarked_span_min_confidence == 0.85  # user 12-09: default on
    env = {"UNMARKED_SPAN_MIN_CONFIDENCE": "0.9"}
    assert _load(tmp_path, env).unmarked_span_min_confidence == 0.9
    for off in ("off", "OFF", "none"):
        env = {"UNMARKED_SPAN_MIN_CONFIDENCE": off}
        assert _load(tmp_path, env).unmarked_span_min_confidence is None
    for bad in ("0.3", "abc", "2"):  # below the matcher threshold / not a number / not a score
        with pytest.raises(SettingsError):
            _load(tmp_path, {"UNMARKED_SPAN_MIN_CONFIDENCE": bad})


def test_default_never_blocks_a_raised_matcher_threshold(tmp_path: Path):
    """G53 (user 12-10): MATCHER_MIN_CONFIDENCE above the 0.85 default still loads — the
    effective default is max(0.85, matcher); an explicit value below the matcher still errors."""
    s = _load(tmp_path, {"MATCHER_MIN_CONFIDENCE": "0.9"})
    assert s.unmarked_span_min_confidence == 0.9  # max(default, matcher)
    assert "unmarked_span_min_confidence" not in s.sources  # still the (derived) default
    s = _load(tmp_path, {"MATCHER_MIN_CONFIDENCE": "0.6"})
    assert s.unmarked_span_min_confidence == 0.85  # a lower matcher leaves the default alone
    with pytest.raises(SettingsError):
        _load(tmp_path, {"MATCHER_MIN_CONFIDENCE": "0.6", "UNMARKED_SPAN_MIN_CONFIDENCE": "0.5"})
    env = {"MATCHER_MIN_CONFIDENCE": "0.9", "UNMARKED_SPAN_MIN_CONFIDENCE": "off"}
    assert _load(tmp_path, env).unmarked_span_min_confidence is None
    env = {"MATCHER_MIN_CONFIDENCE": "0.9", "UNMARKED_SPAN_MIN_CONFIDENCE": "0.95"}
    assert _load(tmp_path, env).unmarked_span_min_confidence == 0.95
    with pytest.raises(SettingsError):  # explicit 0.85 below an explicit 0.9 matcher
        _load(tmp_path, {"MATCHER_MIN_CONFIDENCE": "0.9", "UNMARKED_SPAN_MIN_CONFIDENCE": "0.85"})


def test_default_follows_a_cli_matcher_threshold(tmp_path: Path):
    """G53: the same rule when the matcher threshold comes from the CLI layer."""
    s = load_settings(
        overrides={"matcher_min_confidence": 0.95},
        env_file=tmp_path / "none",
        environ={},
        config_dir=tmp_path,
    )
    assert s.unmarked_span_min_confidence == 0.95


def test_cli_flag_reaches_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SECOND_CHAIR_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("UNMARKED_SPAN_MIN_CONFIDENCE", raising=False)
    env_file = str(tmp_path / "none.env")
    base = ["analyse", str(tmp_path / "bundle"), "--env-file", env_file, "--derive-unsaved"]
    args = build_parser().parse_args([*base, "--unmarked-span-min-confidence", "0.9"])
    assert settings_from_args(args).unmarked_span_min_confidence == 0.9
    args = build_parser().parse_args(base)
    assert settings_from_args(args).unmarked_span_min_confidence == 0.85  # the default
    args = build_parser().parse_args([*base, "--unmarked-span-min-confidence", "off"])
    assert settings_from_args(args).unmarked_span_min_confidence is None
    monkeypatch.setenv("UNMARKED_SPAN_MIN_CONFIDENCE", "0.9")
    args = build_parser().parse_args([*base, "--unmarked-span-min-confidence", "off"])
    assert settings_from_args(args).unmarked_span_min_confidence is None  # CLI beats env

"""#2378 (W7, D25 amendment 12-08): the answer window is anchored on the interviewer line matched
to the question, not on the click; a re-ask extends the window, never restarts it.

Synthetic transcripts only — no real call, no model, no network (D18/SI1). Every match comes from
the existing lexical matcher (D16/D21); nothing here calls a model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from recruiter_copilot.analysis import assign_answers
from recruiter_copilot.config import SettingsError, load_settings
from recruiter_copilot.models import (
    AnswerSpan,
    Candidate,
    Consent,
    Job,
    Languages,
    Question,
    QuestionState,
    Session,
    Speaker,
    TranscriptLine,
    from_dict,
    to_dict,
)
from recruiter_copilot.server import Cockpit, answer_span_view, save_answer
from recruiter_copilot.spans import (
    DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    answer_window,
    derived_bounds,
    derived_segments,
    find_anchor,
    live_up_to,
    save_nudge,
    span_contains,
    unsaved_asked,
)

IV, CA = Speaker.INTERVIEWER, Speaker.CANDIDATE

Q1 = "Describe the ingestion pipeline you built with Airflow?"
Q2 = "How do you test SQL transformations in dbt?"
Q3 = "Tell me about a production incident with the payment queue?"


def _bank() -> list[Question]:
    return [
        Question("q1", {"en": Q1}),
        Question("q2", {"en": Q2}),
        Question("q3", {"en": Q3}),
    ]


def _session(questions: list[Question] | None = None) -> Session:
    return Session(
        id="synthetic-anchor",
        created_at="2026-12-08T09:00:00+00:00",
        job=Job("Data engineer"),
        candidate=Candidate("Synthetic Candidate"),
        questions=questions or _bank(),
        languages=Languages(primary="en"),
        consent=Consent(
            informed_by="i", informed_at="2026-12-08", method="verbal", candidate_agreed=True
        ),
    )


def _ln(t: float, text: str, who: Speaker = CA, dur: float = 4.0) -> TranscriptLine:
    return TranscriptLine(t, t + dur, text, who, "en")


# Two questions, both marked ~80 s late (the 12-01 pattern): q1 said at 100, clicked at 180; q2
# said at 200, clicked at 280; the call ends at 330.
LATE = [
    _ln(90.0, "Good, let us start.", IV),
    _ln(100.0, Q1, IV),
    _ln(105.0, "I built a nightly Airflow job that loaded orders into the warehouse."),
    _ln(130.0, "It ran on Kubernetes and we monitored it with alerts."),
    _ln(160.0, "We also backfilled two years of data."),
    _ln(200.0, Q2, IV),
    _ln(205.0, "I write fixture tables and compare outputs with dbt tests."),
    _ln(240.0, "Every model has schema tests in CI."),
    _ln(300.0, "Thanks, that is all from me.", IV),
    _ln(305.0, "Thank you."),
]


def _mark(s: Session, qid: str, at: float) -> None:
    q = s.question(qid)
    q.state, q.asked_at = QuestionState.ASKED, at


# ── the anchor function (pure) ────────────────────────────────────────────────────────────────


def test_anchor_found_on_the_matched_interviewer_line():
    a = find_anchor(LATE, _bank(), "q1", 180.0)
    assert a is not None and a.line_index == 1 and a.t_start == 100.0
    assert a.score >= 0.45
    assert 180.0 - a.t_start == 80.0  # the lag the report shows


def test_anchor_falls_back_when_no_line_matches():
    lines = [_ln(100.0, "Good, let us start.", IV), _ln(105.0, "Hello.")]
    assert find_anchor(lines, _bank(), "q1", 180.0) is None


def test_anchor_outside_the_lookback_is_not_used():
    assert DEFAULT_ANCHOR_LOOKBACK_SECONDS == 120.0
    # said at 100, clicked at 230: 130 s back is past the 120 s look-back
    assert find_anchor(LATE, _bank(), "q1", 230.0) is None
    assert find_anchor(LATE, _bank(), "q1", 230.0, lookback_s=150.0).t_start == 100.0
    # a line AFTER the click is not an anchor for that click
    assert find_anchor(LATE, _bank(), "q1", 90.0) is None


def test_anchor_ignores_candidate_and_unknown_lines():
    lines = [
        _ln(100.0, Q1, CA),  # the candidate repeating the question
        _ln(120.0, Q1, Speaker.UNKNOWN),
        _ln(150.0, "I built a nightly Airflow job."),
    ]
    assert find_anchor(lines, _bank(), "q1", 180.0) is None
    lines.append(_ln(160.0, Q1, IV))
    assert find_anchor(lines, _bank(), "q1", 180.0).t_start == 160.0


def test_anchor_ignores_a_line_matched_to_another_question():
    assert find_anchor(LATE, _bank(), "q2", 180.0) is None  # q1's line is in the window, not q2's


def test_anchor_is_the_earliest_matched_line_even_over_a_later_higher_score():
    same = [_ln(100.0, Q1, IV), _ln(140.0, Q1, IV)]
    assert find_anchor(same, _bank(), "q1", 180.0).t_start == 100.0
    weaker = [_ln(100.0, "And the Airflow pipeline, how was it built?", IV), _ln(140.0, Q1, IV)]
    later_score = find_anchor(weaker[1:], _bank(), "q1", 180.0).score
    a = find_anchor(weaker, _bank(), "q1", 180.0)
    assert a is not None and a.t_start == 100.0 and a.score < later_score  # first ask wins
    # the first ask opens the window; the stronger re-ask extends it (one piece, from 100)
    s = _session()
    _mark(s, "q1", 180.0)
    w = answer_window(s, "q1", [*weaker, _ln(145.0, "An Airflow DAG per source.")])
    assert w.segments == ((100.0, None),)


def test_unmarked_question_gets_no_span_but_still_ends_the_window(settings):
    """The 12-01 q3 case: a matched line of a never-marked question ends the previous window and
    opens none — live (no window, no nudge, not in Save all) or derived (no matcher span)."""
    lines = [
        _ln(200.0, Q2, IV),
        _ln(205.0, "I compare outputs with dbt tests."),
        _ln(260.0, Q3, IV),  # matched to q3, which is never marked
        _ln(265.0, "Goodbye and thanks."),
    ]
    cockpit = Cockpit(_session(), settings, transcript=list(lines))
    cockpit.transition("q2", "asked", at=210.0)
    span = cockpit.save_answer("q2")
    assert [ln.t_start for ln in span.lines] == [200.0, 205.0]  # q3's line ends q2's window
    s = cockpit.session
    assert answer_window(s, "q3", lines) is None and derived_segments(s, "q3", lines) is None
    assert [q.id for q in unsaved_asked(s)] == [] and save_nudge(s) is None
    s.question("q2").answers = []  # derived run: q2 unsaved
    answers = assign_answers(s, lines, derive_unsaved=True)
    assert "q3" not in answers  # no matcher span from the stray hit
    assert [ln.t_start for ln in answers["q2"]] == [205.0]
    # a transcript-only session (no asked-mark at all) keeps the matcher path
    bare = assign_answers(_session(), lines, derive_unsaved=True)
    assert [ln.t_start for ln in bare["q3"]] == [265.0]


# ── the look-back is a setting with an env override ───────────────────────────────────────────


def test_lookback_default_and_env_override(tmp_path: Path):
    s = load_settings(env_file=tmp_path / "none", environ={}, config_dir=tmp_path)
    assert s.answer_anchor_lookback_seconds == 120.0
    env = {"ANSWER_ANCHOR_LOOKBACK_SECONDS": "30"}
    s = load_settings(env_file=tmp_path / "none", environ=env, config_dir=tmp_path)
    assert s.answer_anchor_lookback_seconds == 30.0
    with pytest.raises(SettingsError):
        load_settings(
            env_file=tmp_path / "none",
            environ={"ANSWER_ANCHOR_LOOKBACK_SECONDS": "-1"},
            config_dir=tmp_path,
        )


def test_env_override_reaches_the_live_save(tmp_path: Path):
    """A 30 s look-back cannot reach a line said 80 s before the click → click fallback."""
    env = {"ANSWER_ANCHOR_LOOKBACK_SECONDS": "30"}
    s = load_settings(env_file=tmp_path / "none", environ=env, config_dir=tmp_path)
    cockpit = Cockpit(_session(), s, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)
    span = cockpit.save_answer("q1")
    # from the click (180) to q2's matched line (200): nothing was said in between
    assert span.anchor_at is None and span.t_start == 180.0 and span.lines == []
    assert cockpit.session.question("q1").asked_anchor_at is None


# ── every span path goes through the anchor ──────────────────────────────────────────────────


@pytest.fixture
def settings(tmp_path: Path):
    return load_settings(env_file=tmp_path / "none", environ={}, config_dir=tmp_path)


def test_late_mark_span_starts_at_the_anchor(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)  # 80 s after the question was said
    q1 = cockpit.session.question("q1")
    assert q1.asked_anchor_at == 100.0 and q1.asked_at == 180.0  # the mark records its anchor
    span = cockpit.save_answer("q1")
    assert span.t_start == 100.0 and span.anchor_at == 100.0
    assert [ln.t_start for ln in span.lines] == [100.0, 105.0, 130.0, 160.0]  # q2's line closes it


def test_two_late_marks_no_overlap_and_no_swap(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)
    cockpit.transition("q2", "asked", at=280.0)
    s1, s2 = cockpit.save_answer("q1"), cockpit.save_answer("q2")
    i1 = {ln.t_start for ln in s1.lines}
    i2 = {ln.t_start for ln in s2.lines}
    assert not (i1 & i2)  # no overlap (the click-hung window had q1 swallow q2's ask)
    assert 100.0 in i1 and 200.0 not in i1  # q1 holds its own ask, not q2's
    assert min(i2) == 200.0 and {205.0, 240.0} <= i2  # q2's answer is q2's, not q1's
    assert s2.anchor_at == 200.0


def test_save_all_and_live_up_to_use_the_anchor(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)
    cockpit.transition("q2", "asked", at=280.0)
    saved = dict(cockpit.save_unsaved())
    assert saved["q1"].t_start == 100.0 and saved["q2"].t_start == 200.0
    assert live_up_to(cockpit.session, "q1", LATE) == 160.0  # the auto-close bound
    assert live_up_to(cockpit.session, "q2", LATE) is None  # the last asked runs to now


def test_second_mark_extends_never_restarts(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)
    first = cockpit.save_answer("q1")
    cockpit.transition("q1", "asked", at=190.0)  # a second mark of the same question
    q1 = cockpit.session.question("q1")
    assert q1.asked_marks == [180.0, 190.0] and q1.asked_anchor_at == 100.0
    again = cockpit.save_answer("q1")
    assert again.t_start == first.t_start == 100.0  # not restarted at 190
    assert q1.answers == [again]  # extended in place: ONE span


# q1 asked (100), q2 asked (200), then q1 asked AGAIN (300) after q2 had closed it.
REASK = [
    _ln(100.0, Q1, IV),
    _ln(105.0, "I built a nightly Airflow job."),
    _ln(200.0, Q2, IV),
    _ln(205.0, "I compare outputs with dbt tests."),
    _ln(300.0, "Back to the Airflow ingestion pipeline you built, describe it again?", IV),
    _ln(305.0, "It loaded orders every night and retried failed tasks."),
]


def test_reask_after_another_question_reopens_the_same_span(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(REASK))
    cockpit.transition("q1", "asked", at=110.0)
    cockpit.transition("q2", "asked", at=210.0)
    span = cockpit.save_answer("q1")
    assert [ln.t_start for ln in span.lines] == [100.0, 105.0, 300.0, 305.0]
    assert span.segments == [[100.0, 109.0], [300.0, 309.0]]  # one span, two pieces
    assert cockpit.session.question("q1").answers == [span]
    q2 = cockpit.save_answer("q2")
    assert [ln.t_start for ln in q2.lines] == [200.0, 205.0]  # q1's re-ask closes q2
    # the analyser's saved-region rule honours the pieces: q2's lines are not q1's
    assert span_contains(span, 305.0) and not span_contains(span, 205.0)
    view = answer_span_view(span)
    assert view["pieces"] == 2 and view["anchor_at"] == 100.0


def test_reask_line_while_open_extends_the_one_window():
    s = _session()
    _mark(s, "q1", 110.0)
    lines = [*REASK[:2], _ln(150.0, Q1, IV), _ln(155.0, "More detail.")]
    w = answer_window(s, "q1", lines)
    assert w.segments == ((100.0, None),) and w.anchor.t_start == 100.0
    assert w.anchor_lag == 10.0


def test_unmarked_question_line_closes_the_previous_window():
    """The 12-01 q4 → cv3 pattern: q3 is asked but never marked; its matched line still ends
    q2's window, so q3's answer is not read as q2's."""
    s = _session()
    _mark(s, "q2", 200.0)
    lines = [
        _ln(200.0, Q2, IV),
        _ln(205.0, "I compare outputs with dbt tests."),
        _ln(260.0, Q3, IV),  # q3 asked, never marked
        _ln(265.0, "The payment queue stalled; I rolled back."),
    ]
    assert derived_bounds(s, "q2", lines) == (200.0, 205.0)


# ── derived spans (analyse --derive-unsaved) use the same anchor ─────────────────────────────


def test_derived_spans_use_the_same_anchor():
    s = _session()
    _mark(s, "q1", 180.0)
    _mark(s, "q2", 280.0)
    assert derived_bounds(s, "q1", LATE) == (100.0, 160.0)
    assert derived_bounds(s, "q2", LATE) == (200.0, LATE[-1].t_end)
    assert derived_segments(s, "q1", LATE, lookback_s=0.0) == [(180.0, 180.0)]  # click only
    derived: dict = {}
    answers = assign_answers(s, LATE, derive_unsaved=True, derived=derived)
    assert [ln.t_start for ln in answers["q1"]] == [105.0, 130.0, 160.0]
    assert [ln.t_start for ln in answers["q2"]] == [205.0, 240.0, 305.0]
    assert derived["q1"][0] == 100.0
    # a live save after the call pins exactly the derived window
    span = save_answer(s, "q1", LATE, saved_at="x")
    assert (span.t_start, span.lines[-1].t_start) == derived_bounds(s, "q1", LATE)


def test_derived_pieces_skip_the_other_questions_answer():
    s = _session()
    _mark(s, "q1", 110.0)
    _mark(s, "q2", 210.0)
    answers = assign_answers(s, REASK, derive_unsaved=True)
    assert [ln.t_start for ln in answers["q1"]] == [105.0, 305.0]
    assert [ln.t_start for ln in answers["q2"]] == [205.0]


# ── the mark records its anchor; old sessions load ───────────────────────────────────────────


def test_mark_fields_round_trip_and_old_files_load():
    q = Question("q1", {"en": Q1}, asked_at=180.0, asked_marks=[180.0, 190.0])
    q.asked_anchor_at = 100.0
    q.answers = [AnswerSpan(100.0, 110.0, [], "x", anchor_at=100.0, segments=[[1.0, 2.0]])]
    back = from_dict(Question, to_dict(q))
    assert back.asked_marks == [180.0, 190.0] and back.asked_anchor_at == 100.0
    assert back.answers[0].anchor_at == 100.0 and back.answers[0].segments == [[1.0, 2.0]]
    old = {
        "id": "q1",
        "text": {"en": Q1},
        "state": "asked",
        "asked_at": 180.0,
        "answers": [{"t_start": 180.0, "t_end": 190.0, "lines": [], "saved_at": "x"}],
    }
    loaded = from_dict(Question, old)
    assert loaded.asked_marks == [] and loaded.asked_anchor_at is None
    assert loaded.answers[0].anchor_at is None and loaded.answers[0].segments == []
    assert answer_span_view(loaded.answers[0])["anchor_at"] is None  # chip: "from your click"


def test_old_session_without_marks_still_saves_anchored():
    s = _session()
    _mark(s, "q1", 180.0)  # an older bundle: asked_at only, no asked_marks
    span = save_answer(s, "q1", LATE, saved_at="x")
    assert span.t_start == 100.0 and s.question("q1").asked_anchor_at == 100.0


def test_pending_to_asked_starts_a_new_mark_list(settings):
    cockpit = Cockpit(_session(), settings, transcript=list(LATE))
    cockpit.transition("q1", "asked", at=180.0)
    cockpit.transition("q1", "skipped")
    cockpit.transition("q1", "pending")
    cockpit.transition("q1", "asked", at=290.0)
    q1 = cockpit.session.question("q1")
    # a new ask: the old marks are dropped; q1's line (100) is 190 s back, past the 120 s look-back
    assert q1.asked_marks == [290.0] and q1.asked_anchor_at is None

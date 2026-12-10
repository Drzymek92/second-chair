"""Answer-span bounds (F4, D16, D25) — pure functions shared by the cockpit and the analyser.

The cockpit pins a span on a save click (``server.save_answer``); since #984 / D25 an open span
auto-closes at the next question's asked-mark. #2066 adds two users of the SAME bound rule:

- the live nudge: the cockpit offers a one-click "Save answer for <q>" for the previously asked
  question when it has no saved span (``save_nudge``), and "Save all unsaved (N)" at/after Stop
  (``unsaved_asked``). Both save through the cockpit's ordinary save path — nothing saves without
  a click (D16);
- derived spans (opt-in, ``DERIVE_UNSAVED_SPANS``): ``analyse`` gives an asked question that never
  got a saved span a span from its asked-mark to the line before the next asked-mark
  (``derived_bounds``) — labelled derived, never written back to ``session.json``.

#2378 (W7, D25 amendment 12-08) anchors that window on what was SAID, not on the click:

- ``find_anchor``: the interviewer line the lexical matcher (D16/D21, the W1 per-sentence gate)
  matches to the question, searched back from the first asked-mark click up to
  ``ANSWER_ANCHOR_LOOKBACK_SECONDS`` (120 s); none → the click;
- ``answer_window``: the window runs from that anchor until the next matched interviewer line of
  ANOTHER question (or another question's anchor/click when it has no matched line), else to now.
  A re-ask of the same question — a later matched line for it, or a later asked-mark — extends the
  open window; after another question closed it, a re-ask reopens it as a further piece of the
  SAME window (``AnswerWindow.segments``). It never restarts the window;
- every span path goes through it: the live Save answer, the save chip and "Save all unsaved"
  (``server``), the auto-close bound (``live_up_to``) and derived spans (``derived_segments`` /
  ``derived_bounds``).

No I/O, no FastAPI, no model call: the anchor is the cheap lexical matcher only (D16).
``server`` re-exports the original three helpers under their old names.
"""

from __future__ import annotations

from dataclasses import dataclass

from .matcher import QuestionIndex, propose_for_line
from .models import AnswerSpan, Question, QuestionState, Session, Speaker, TranscriptLine

#: States in which a question counts as asked for the nudge, Save all and derivation (#2066): a
#: skipped question or one put back to pending keeps a stale asked-mark but is not waiting for an
#: answer.
ASKED_STATES = frozenset({QuestionState.ASKED, QuestionState.ANSWERED})

#: #2378: how far back from the asked-mark click the anchor line is searched (seconds). The
#: runtime value is ``Settings.answer_anchor_lookback_seconds`` (env ANSWER_ANCHOR_LOOKBACK_SECONDS).
DEFAULT_ANCHOR_LOOKBACK_SECONDS = 120.0
#: The matcher's existing proposal threshold (``Settings.matcher_min_confidence``).
DEFAULT_MIN_CONFIDENCE = 0.45


def build_answer_span(
    transcript: list[TranscriptLine],
    asked_at: float | None,
    saved_at: str,
    up_to: float | None = None,
) -> AnswerSpan:
    """The transcript span from a question's asked-mark to the current point (D16 / F4).

    Selects every line whose start is at or after ``asked_at`` and no later than ``up_to`` (the
    current point; defaults to the last line's end). A question with no asked-mark yet (``None``)
    pins from the transcript start. The span keeps a snapshot of its lines so a later re-transcribe
    cannot rewrite an already-saved answer.
    """
    start = 0.0 if asked_at is None else asked_at
    end = up_to
    if end is None:
        end = transcript[-1].t_end if transcript else start
    lines = [ln for ln in transcript if ln.t_start >= start and ln.t_start <= end]
    t_start = lines[0].t_start if lines else start
    t_end = lines[-1].t_end if lines else end
    return AnswerSpan(t_start=t_start, t_end=t_end, lines=list(lines), saved_at=saved_at)


def next_asked_mark(session: Session, question_id: str) -> float | None:
    """The earliest asked-mark of ANOTHER question after this question's own (``None`` if none).

    Two questions marked at the same instant do not close each other (strict ``>``), and a
    question with no asked-mark has nothing to close. Click-only primitive: since #2378 the span
    paths close on ``answer_window``, which falls back to these clicks where no line matched.
    """
    q = session.question(question_id)  # KeyError on unknown id
    if q.asked_at is None:
        return None
    later = [
        o.asked_at
        for o in session.questions
        if o.id != question_id and o.asked_at is not None and o.asked_at > q.asked_at
    ]
    return min(later) if later else None


def close_before(
    transcript: list[TranscriptLine], asked_at: float | None, boundary: float
) -> float:
    """The ``up_to`` that pins a span to the last line STRICTLY before ``boundary``.

    ``build_answer_span`` is inclusive at ``up_to`` and the boundary is another question's own
    line (its asked-mark is that line's ``t_start``), so the bound returned is the start of the
    last line in ``[asked_at, boundary)``. With no line in that window the asked-mark itself is
    returned — a span holding at most the question's own line.
    """
    start = 0.0 if asked_at is None else asked_at
    starts = [ln.t_start for ln in transcript if start <= ln.t_start < boundary]
    return max(starts) if starts else start


# ── #2378: the anchor — the interviewer line matched to the question, not the click ──────────


@dataclass(frozen=True)
class Anchor:
    """The interviewer line an answer window starts from: its transcript index, its ``t_start``
    and the lexical matcher's score for it."""

    line_index: int
    t_start: float
    score: float


Match = tuple[str, float] | None


def line_matches(
    transcript: list[TranscriptLine],
    questions: list[Question],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> list[Match]:
    """Per transcript line: ``(question_id, score)`` the lexical matcher matches it to, else None.

    The EXISTING matcher, unchanged: ``propose_for_line`` on the lexical route (IDF cosine, the
    W1 per-sentence gate, D21) scored against the WHOLE bank whatever each question's state
    (``open_only=False``) — a question already marked asked must still be recognisable. Only
    interviewer-role lines can match (a candidate or unknown-role line is None). No model (D16).
    """
    index = QuestionIndex.build(questions)
    out: list[Match] = []
    for i, line in enumerate(transcript):
        if line.speaker is not Speaker.INTERVIEWER:
            out.append(None)
            continue
        proposal = propose_for_line(
            line, i, index, "lexical", min_confidence, chat=None, open_only=False
        )
        out.append(None if proposal is None else (proposal.question_id, proposal.confidence))
    return out


def find_anchor(
    transcript: list[TranscriptLine],
    questions: list[Question],
    question_id: str,
    click_at: float,
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    matches: list[Match] | None = None,
) -> Anchor | None:
    """The anchor of an asked-mark (#2378): the EARLIEST interviewer line matched to
    ``question_id`` whose start lies in ``[click_at - lookback_s, click_at]``; None = no such line
    (the window then starts at the click).

    "Matched" = the lexical matcher's top question for that line is ``question_id`` and its score
    is at or above ``min_confidence`` (``line_matches``). The earliest wins whatever the scores:
    the first ask opens the window, and a later matched line is a re-ask, which extends it (D25
    amendment 12-08; a best-score pick let a stronger re-ask cut off the first ask's answer).
    Pure; ``matches`` may be passed precomputed.
    """
    if matches is None:
        matches = line_matches(transcript, questions, min_confidence)
    best: Anchor | None = None
    for i, line in enumerate(transcript):
        if not (click_at - lookback_s <= line.t_start <= click_at):
            continue
        match = matches[i]
        if match is None or match[0] != question_id:
            continue
        if best is None or line.t_start < best.t_start:
            best = Anchor(line_index=i, t_start=line.t_start, score=match[1])
    return best


def question_marks(q: Question) -> list[float]:
    """The asked-mark clicks of the question's current ask, in time order ([] = never marked).

    An older file has only ``asked_at`` (one mark). ``asked_marks`` counts only while the question
    carries an ``asked_at`` (a question reset to fresh has none)."""
    if q.asked_at is None:
        return []
    return sorted({*q.asked_marks, q.asked_at})


@dataclass(frozen=True)
class AnswerWindow:
    """Where a question's answer lies (#2378): ``click_at`` is the first asked-mark, ``anchor``
    the matched line it was anchored on (None = click fallback). ``segments`` are the window's
    pieces ``(start, boundary)`` in time order: a line belongs when ``start <= t_start <
    boundary``; ``boundary`` None = open (runs to now). More than one piece only when the question
    was re-asked after another question's line had closed it."""

    question_id: str
    click_at: float
    anchor: Anchor | None
    segments: tuple[tuple[float, float | None], ...]

    @property
    def start(self) -> float:
        return self.segments[0][0]

    @property
    def anchor_lag(self) -> float | None:
        """Seconds from the anchor line's start to the click (None on click fallback)."""
        return None if self.anchor is None else self.click_at - self.anchor.t_start


@dataclass(frozen=True)
class Timeline:
    """Every ask event of a session, computed once (one lexical pass over the transcript).

    ``events`` are ``(t, question_id, opens)``: ``opens`` True = the question's window opens or
    is extended there (its anchor/click, a later matched line, a later asked-mark); False = a
    matched line that only CLOSES other questions' windows (a line matched to a question never
    marked, or one before that question's own anchor)."""

    starts: dict[str, float]
    clicks: dict[str, float]
    anchors: dict[str, Anchor | None]
    events: tuple[tuple[float, str, bool], ...]
    #: G45 (default 0.85; ``off`` = the W7 rule): never-marked questions given a window by a
    #: strong matched line.
    unmarked: frozenset[str] = frozenset()


def strong_unmarked_line(
    transcript: list[TranscriptLine],
    question_id: str,
    matches: list[Match],
    threshold: float,
) -> float | None:
    """G45 (default 0.85): the start of the FIRST interviewer line matched to ``question_id`` with a
    score at or above ``threshold`` — it stands in for the asked-mark click a never-marked
    question lacks. None = no such line (the question stays without a window)."""
    for i, match in enumerate(matches):
        if match is not None and match[0] == question_id and match[1] >= threshold:
            return transcript[i].t_start
    return None


def build_timeline(
    session: Session,
    transcript: list[TranscriptLine],
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    unmarked_min_confidence: float | None = None,
) -> Timeline:
    """The ask timeline of a session (#2378, D25 amendment 12-08). Pure.

    ``unmarked_min_confidence`` (G45; the setting defaults to 0.85, None = ``off`` restores the
    W7 rule and the timeline is exactly as before): a
    question with NO asked-mark whose matched interviewer line scores at or above it opens a
    window as if that line had been clicked — the same earliest-matched-line anchor within
    ``lookback_s`` before it (``find_anchor``) and the same closing rules. A weaker match still
    only closes other windows, and a SKIPPED question never opens one."""
    matches = line_matches(transcript, session.questions, min_confidence)
    starts: dict[str, float] = {}
    clicks: dict[str, float] = {}
    anchors: dict[str, Anchor | None] = {}
    events: list[tuple[float, str, bool]] = []
    unmarked: set[str] = set()
    for q in session.questions:
        marks = question_marks(q)
        if (
            not marks
            and unmarked_min_confidence is not None
            and q.state is not QuestionState.SKIPPED  # the interviewer said it was not asked
        ):
            strong = strong_unmarked_line(transcript, q.id, matches, unmarked_min_confidence)
            if strong is not None:
                marks = [strong]  # the strong line plays the click; it is never written back
                unmarked.add(q.id)
        if not marks:
            continue
        anchor = find_anchor(
            transcript,
            session.questions,
            q.id,
            marks[0],
            lookback_s=lookback_s,
            min_confidence=min_confidence,
            matches=matches,
        )
        start = anchor.t_start if anchor is not None else marks[0]
        starts[q.id], clicks[q.id], anchors[q.id] = start, marks[0], anchor
        events.append((start, q.id, True))
        events.extend((m, q.id, True) for m in marks[1:] if m > start)  # a second mark = re-ask
    for i, match in enumerate(matches):
        if match is None:
            continue
        qid, t = match[0], transcript[i].t_start
        start = starts.get(qid)
        # a matched line of a marked question after its start re-asks it (opens/extends); any
        # other matched line only closes the windows of the other questions
        events.append((t, qid, start is not None and t > start))
    return Timeline(
        starts=starts,
        clicks=clicks,
        anchors=anchors,
        events=tuple(events),
        unmarked=frozenset(unmarked),
    )


def window_from_timeline(timeline: Timeline, question_id: str) -> AnswerWindow | None:
    """The answer window of one question on a precomputed timeline (None = never marked).

    Walks the events in time order (at one instant, closing events before opening ones, so a
    re-ask at the very moment another question's line closes the window continues it). A
    window closes only at another question's event STRICTLY after the piece's start — two
    questions marked at the same instant do not close each other, as before."""
    if question_id not in timeline.starts:
        return None
    start = timeline.starts[question_id]
    ordered = sorted(timeline.events, key=lambda e: (e[0], e[1] == question_id))
    pieces: list[tuple[float, float | None]] = []
    open_at: float | None = None
    for t, qid, opens in ordered:
        if qid == question_id:
            if opens and open_at is None and t >= start:
                open_at = t
        elif open_at is not None and t > open_at:
            pieces.append((open_at, t))
            open_at = None
    if open_at is not None:
        pieces.append((open_at, None))
    if not pieces:  # unreachable (the start is an opening event); kept total
        pieces.append((start, None))
    # a closing event at the same instant as a reopening leaves two touching pieces: one piece
    merged: list[tuple[float, float | None]] = [pieces[0]]
    for s, b in pieces[1:]:
        prev_s, prev_b = merged[-1]
        if prev_b is not None and prev_b == s:
            merged[-1] = (prev_s, b)
        else:
            merged.append((s, b))
    return AnswerWindow(
        question_id=question_id,
        click_at=timeline.clicks[question_id],
        anchor=timeline.anchors[question_id],
        segments=tuple(merged),
    )


def answer_window(
    session: Session,
    question_id: str,
    transcript: list[TranscriptLine],
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> AnswerWindow | None:
    """The answer window of ``question_id`` (#2378); None when it carries no asked-mark."""
    session.question(question_id)  # KeyError on unknown id
    timeline = build_timeline(
        session, transcript, lookback_s=lookback_s, min_confidence=min_confidence
    )
    return window_from_timeline(timeline, question_id)


def window_pieces(
    transcript: list[TranscriptLine], window: AnswerWindow, up_to: float | None = None
) -> list[tuple[float, float]]:
    """The window's pieces as inclusive line-start bounds ``(start, up_to)`` — the form
    ``build_answer_span`` / ``derived_bounds`` use. A closed piece ends at the last line strictly
    before its boundary (``close_before``); the open piece at the transcript end. An explicit
    ``up_to`` caps every piece; a piece starting after it is dropped."""
    end = transcript[-1].t_end if transcript else window.start
    out: list[tuple[float, float]] = []
    for s, b in window.segments:
        u = end if b is None else close_before(transcript, s, b)
        if up_to is not None:
            if s > up_to:
                continue
            u = min(u, up_to)
        out.append((s, u))
    return out or [(window.start, window.start if up_to is None else up_to)]


def window_span(
    transcript: list[TranscriptLine],
    window: AnswerWindow,
    saved_at: str,
    up_to: float | None = None,
) -> AnswerSpan:
    """The span a save pins for a window (#2378): the lines of every piece, one ``AnswerSpan``.

    No ``up_to`` = the auto-closed window. An explicit ``up_to`` (the interviewer picked the last
    line, "Save up to…") wins as before: ONE piece from the window's start to that line."""
    if up_to is not None:
        pieces = [(window.start, up_to)]
    else:
        pieces = window_pieces(transcript, window)
    lines: list[TranscriptLine] = []
    bounds: list[list[float]] = []
    for s, u in pieces:
        piece = [ln for ln in transcript if s <= ln.t_start <= u]
        if piece:
            lines.extend(piece)
            bounds.append([piece[0].t_start, piece[-1].t_end])
    anchor_at = None if window.anchor is None else window.anchor.t_start
    if not lines:
        s, u = pieces[0]
        return AnswerSpan(t_start=s, t_end=u, saved_at=saved_at, anchor_at=anchor_at)
    return AnswerSpan(
        t_start=lines[0].t_start,
        t_end=lines[-1].t_end,
        lines=list(lines),
        saved_at=saved_at,
        anchor_at=anchor_at,
        segments=bounds if len(bounds) > 1 else [],
    )


def span_contains(span: AnswerSpan, t: float) -> bool:
    """Is a line starting at ``t`` inside the saved span? Honours ``segments`` (#2378)."""
    if span.segments:
        return any(s <= t <= e for s, e in span.segments)
    return span.t_start <= t <= span.t_end


def live_up_to(
    session: Session,
    question_id: str,
    transcript: list[TranscriptLine],
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> float | None:
    """The auto-close bound for a save with no explicit ``up_to`` (#984, D25; #2378 anchored).

    The inclusive end of the window's LAST piece: the last line before the next matched
    interviewer line of another question (falling back to another question's asked-mark where
    none matched). ``None`` = the window is open (the last-asked question runs to now)."""
    window = answer_window(
        session, question_id, transcript, lookback_s=lookback_s, min_confidence=min_confidence
    )
    if window is None:
        return None
    s, b = window.segments[-1]
    return None if b is None else close_before(transcript, s, b)


# ── #2066: what is asked but unsaved (the nudge, Save all, derivation) ──────────────────────


def asked_in_order(session: Session) -> list[Question]:
    """Questions currently asked or answered that carry an asked-mark, in asked-mark order (bank
    order breaks a tie)."""
    marked = [
        (q.asked_at, i, q)
        for i, q in enumerate(session.questions)
        if q.state in ASKED_STATES and q.asked_at is not None
    ]
    return [q for _, _, q in sorted(marked, key=lambda m: (m[0], m[1]))]


def unsaved_asked(session: Session) -> list[Question]:
    """Asked (or answered) questions with an asked-mark and NO saved span, in asked-mark order —
    what "Save all unsaved (N)" saves and what derivation may cover."""
    return [q for q in asked_in_order(session) if not q.answers]


def save_nudge(session: Session) -> Question | None:
    """#2066 live nudge: the question asked just BEFORE the most recent asked-mark, when it has no
    saved span — ``None`` otherwise.

    State-derived, so the chip appears the moment a new question is marked asked and disappears
    once that question is saved (by the chip, its own Save button, "Save up to…" or Save all), or
    when another question is marked asked (the chip then moves to the new previous one). Two
    questions marked at the same instant do not nudge: the D25 bound would not close between them.
    """
    order = asked_in_order(session)
    if len(order) < 2:
        return None
    prev, latest = order[-2], order[-1]
    if prev.answers or prev.asked_at is None or latest.asked_at is None:
        return None
    if not prev.asked_at < latest.asked_at:
        return None
    return prev


def derived_segments(
    session: Session,
    question_id: str,
    transcript: list[TranscriptLine],
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    timeline: Timeline | None = None,
) -> list[tuple[float, float]] | None:
    """#2066 (opt-in) derived span, #2378 anchored: the inclusive ``(start, up_to)`` pieces a save
    click after the call would pin — the SAME window as a live save. ``None`` without an
    asked-mark (or, on a G45 ``timeline``, without a strong matched line)."""
    session.question(question_id)  # KeyError on unknown id
    if timeline is None:
        timeline = build_timeline(
            session, transcript, lookback_s=lookback_s, min_confidence=min_confidence
        )
    window = window_from_timeline(timeline, question_id)
    if window is None:
        return None
    return window_pieces(transcript, window)


def derived_bounds(
    session: Session,
    question_id: str,
    transcript: list[TranscriptLine],
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[float, float] | None:
    """#2066 (opt-in): the outer ``(start, up_to)`` of a derived span (``derived_segments``) —
    from the anchor (else the asked-mark) to the end of its last piece. ``None`` without an
    asked-mark."""
    pieces = derived_segments(
        session, question_id, transcript, lookback_s=lookback_s, min_confidence=min_confidence
    )
    if pieces is None:
        return None
    return pieces[0][0], pieces[-1][1]

"""The cockpit server (D14): one loopback FastAPI page + websocket, consent-gated (D18).

M3 built the page, the consent gate, the D16 state machine and a replay driver that demonstrates
the cockpit WITHOUT a mic. M4 (#775) added ``ws:/audio``: the browser streams 16 kHz PCM16 per
role and the server segments (D22) + transcribes it into the same live transcript the replay
feeds, so proposals and save-answer behave identically on a live call (plumbing in ``live.py``).

MOD split — everything a test needs to check the consent gate and the D16 question state machine is
a **pure function** here (no FastAPI, no I/O): ``session_state``, ``apply_transition``,
``build_replay_events``, ``apply_replay_event``. ``create_app`` and ``serve`` wrap them in the HTTP
and websocket surface and the uvicorn launch.

Surface (00_concept §4):
    GET  /                       → the cockpit page (static HTML shell, always served)
    GET  /session                → the loaded bundle state (403 until consent is complete, D18)
    POST /question/{id}/state    → transition a question (D16 lifecycle); broadcasts to /events
    POST /pack/{key}/dismiss     → hide one candidate-question pack answer (D26; no state change)
    POST /replay                 → drive the prepared transcript into /events (demo, no mic)
    WS   /events                 → pushes the bundle+transcript snapshot on connect and on change
    WS   /audio?role=interviewer|candidate
                                 → one PCM16/16 kHz stream per role (M4, D13); 403 until consent
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import procs, ui_i18n
from .config import Settings, route_for, route_problem, settings_for
from .info_pack import InfoPackIndex, PackAnswer, answer_transcript, split_sections
from .live import (
    KEPT_AUDIO_DIR,
    LiveCapture,
    LiveProtocolError,
    capture_clock_base,
    frame_bytes,
    insert_line,
    merge_transcript_lines,
    parse_hello,
    parse_role,
)
from .matcher import Proposal, QuestionIndex, propose_for_line
from .models import (
    ALLOWED_TRANSITIONS,
    AnswerSpan,
    Languages,
    Question,
    QuestionState,
    Session,
    Speaker,
    TranscriptLine,
    can_transition,
    to_dict,
)
from .pipeline import (
    PipelineStats,
    load_transcript_payload,
    save_transcript,
    stats_from_payload,
)
from .report import disclosure_from_settings
from .spans import (  # noqa: F401 — build_answer_span/next_asked_mark/close_before: public here
    DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    DEFAULT_MIN_CONFIDENCE,
    Timeline,
    build_answer_span,
    build_timeline,
    close_before,
    find_anchor,
    live_up_to,
    next_asked_mark,
    question_marks,
    save_nudge,
    unsaved_asked,
    window_from_timeline,
    window_span,
)
from .store import BadSessionId, check_session_id, save_session
from .stt import SttProvider, build_stt_provider

logger = logging.getLogger("recruiter_copilot.server")

STATIC_DIR = Path(__file__).parent / "static"
COCKPIT_HTML = STATIC_DIR / "cockpit.html"
I18N_JS = STATIC_DIR / "i18n.js"  # #2062 interface-language runtime (catalogues: ui_i18n)
JS_TYPE = "text/javascript; charset=utf-8"
# #2023: bound on uvicorn's graceful drain (its default is unbounded). Under docker stop's 10 s.
GRACEFUL_SHUTDOWN_S = 5
# #2027: bound on decoding the live STT backlog at shutdown, before the transcript is persisted
# (kept below GRACEFUL_SHUTDOWN_S). Segments still undecoded then are dropped with one WARNING.
LIVE_DRAIN_TIMEOUT_S = 4.0


class ConsentRequired(PermissionError):
    """D18 / SI3: the cockpit shows no session data until the bundle's consent record is complete."""


class IllegalTransition(ValueError):
    """D16: a question-state change the lifecycle does not allow."""


# ── pure view / state logic (no FastAPI, no I/O) ────────────────────────────────────────────


def disclosure_payload(settings: Settings) -> dict[str, Any]:
    """SI1: what would process this session's data — announced on screen and over the socket."""
    d = disclosure_from_settings(settings)
    analysis = route_for(settings, "analysis")
    stt_live = route_for(settings, "stt_live")
    return {
        "profile": d.profile.value,
        "stt_provider": d.stt_provider,
        "stt_model": d.stt_model,
        "chat_provider": d.chat_provider,
        "chat_model": d.chat_model,
        "data_left_machine": d.data_left_machine,
        # W3b: the run mode and every route; the cockpit's persistent "audio leaves this
        # machine" banner reads ``stt_live_cloud`` (before and during capture)
        "mode": d.mode,
        "routes": d.routes,
        "stt_live_cloud": stt_live.backend == "cloud",
        "stt_live": stt_live.as_record(),
        # the analyse command's per-run tick: shown only when analysis runs in the cloud
        "analysis": analysis.as_record(),
        "lines": ui_i18n.si1_route_lines(settings),
    }


def answer_span_view(span: AnswerSpan) -> dict[str, Any]:
    """One saved answer span for the tracker (F4). ``text`` skips provisional lines (see model).

    #2378: ``anchor_at`` = where the window started — the matched question line's start (the
    chip says "from the question at mm:ss"), None = from the click (fallback, or an older span);
    ``pieces`` > 1 = a re-ask reopened the window after another question."""
    return {
        "t_start": span.t_start,
        "t_end": span.t_end,
        "saved_at": span.saved_at,
        "text": span.text,
        "lines": len(span.lines),
        "anchor_at": span.anchor_at,
        "pieces": max(1, len(span.segments)),
    }


def question_view(q: Question, languages: Languages) -> dict[str, Any]:
    """One question row for the tracker, with the transitions the UI may offer next (D16).

    D15 note 11-25 (#2059): ``ask_language`` is the language the interviewer asks it in (the
    question's own, or the default rule); ``text`` is the wording in it and ``wordings`` lists
    every wording, that one first — the cockpit shows it first and toggles to the others."""
    ask = q.ask_in(languages)
    return {
        "id": q.id,
        "text": q.wording(ask),
        "ask_language": ask,
        "wordings": [
            {"lang": lang, "text": text} for lang, text in q.wordings_for_asking(languages)
        ],
        "intent": q.intent,
        "requirement_ids": list(q.requirement_ids),
        "assesses_language": q.assesses_language,
        "kind": q.kind_or_default(),  # #2373: the cockpit's type chip
        "state": q.state.value,
        "asked_at": q.asked_at,
        # #2378: the matched question line the asked-mark was anchored on (None = the click)
        "asked_anchor_at": q.asked_anchor_at,
        "answers": len(q.answers),
        "answer_spans": [answer_span_view(s) for s in q.answers],
        "notes": q.notes,
        "allowed": sorted(s.value for s in ALLOWED_TRANSITIONS[q.state]),
    }


def session_state(
    session: Session,
    transcript: list[TranscriptLine],
    settings: Settings,
    dismissed: set[str] | None = None,
    dismissed_pack: set[str] | None = None,
) -> dict[str, Any]:
    """The ``/session`` and ``/events`` payload: bundle state + transcript so far + disclosure.

    ``proposals`` are the matcher's pending suggestions over the transcript so far (D16 — shown,
    never applied). ``dismissed`` is the set of question ids the interviewer has waved off.
    ``pack`` (D26) is ``None`` when the bundle has no info pack — the cockpit then shows no panel —
    else the latest candidate questions with their verbatim section or "not in pack";
    ``dismissed_pack`` holds the answer keys the interviewer has waved off.
    """
    proposals = compute_proposals(session, transcript, settings, dismissed)
    nudge = save_nudge(session)
    return {
        "session_id": session.id,
        "candidate": session.candidate.display_name,
        "job": {
            "title": session.job.title,
            "requirements": [
                {"id": r.id, "text": r.text, "kind": r.kind.value, "weight": r.weight}
                for r in session.job.requirements
            ],
        },
        "languages": {
            "primary": session.languages.primary,
            "secondary": session.languages.secondary,
            "assess_language": session.languages.assess_language,
        },
        "questions": [question_view(q, session.languages) for q in session.questions],
        "counts": session.counts(),
        "transcript": [to_dict(line) for line in transcript],
        "proposals": [p.as_dict() for p in proposals],
        # #2066 live nudge (UI help only, D16): the previously asked question with no saved span
        # (the cockpit's "Save answer for <q>" chip), and every asked-but-unsaved question in
        # asked-mark order ("Save all unsaved (N)" at/after Stop). Neither saves anything.
        "save_nudge": None if nudge is None else {"question_id": nudge.id},
        "unsaved": [q.id for q in unsaved_asked(session)],
        "pack": pack_view(session, transcript, settings, dismissed_pack),
        "consent_complete": session.consent.is_complete,
        "disclosure": disclosure_payload(settings),
    }


def apply_transition(
    session: Session, question_id: str, target: str, at: float | None = None
) -> Question:
    """D16 state machine: only a legal transition is applied. ``at`` stamps an asked-mark.

    Raises ``KeyError`` for an unknown id, ``IllegalTransition`` for a move the lifecycle forbids.
    """
    q = session.question(question_id)  # KeyError on unknown id
    try:
        tgt = QuestionState(target)
    except ValueError as e:
        raise IllegalTransition(f"{target!r} is not a question state") from e
    if not can_transition(q.state, tgt):
        raise IllegalTransition(
            f"{question_id}: {q.state.value} → {tgt.value} is not an allowed transition (D16)"
        )
    before = q.state
    q.state = tgt
    if tgt is QuestionState.ASKED and at is not None:
        # #2378: a pending → asked mark starts a new ask (its anchor is recorded by the cockpit);
        # any later mark is a RE-ASK — kept in ``asked_marks`` so it extends the answer window
        # instead of restarting it. ``asked_at`` stays the last mark, as before.
        if before is QuestionState.PENDING or q.asked_at is None:
            q.asked_marks = [at]
            q.asked_anchor_at = None
        else:
            q.asked_marks = [*question_marks(q), at]
        q.asked_at = at
    return q


# ── F4 save-answer: pin a transcript span (asked-mark → now) onto a question (pure) ──────────


def now_iso() -> str:
    """UTC wall-clock stamp for a save click (the only clock read in the save path)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ``build_answer_span`` / ``next_asked_mark`` / ``close_before`` / ``live_up_to`` live in
# ``spans`` since #2066 (the analyser's derived spans reuse the D25 bound) — imported above.


def save_answer(
    session: Session,
    question_id: str,
    transcript: list[TranscriptLine],
    saved_at: str | None = None,
    up_to: float | None = None,
    *,
    lookback_s: float = DEFAULT_ANCHOR_LOOKBACK_SECONDS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    timeline: Timeline | None = None,
) -> AnswerSpan:
    """Pin the question's answer window as a saved span (F4; #2378 anchored, D25 amendment 12-08).

    Raises ``KeyError`` for an unknown id. The window (``spans.answer_window``) starts at the
    interviewer line matched to the question near its first asked-mark (else that click) and is
    auto-closed at the next matched line / asked-mark of another question; no explicit ``up_to``
    and nothing after it = to now. **One span per window:** a save replaces the question's spans
    that start inside the window (an earlier save of it, or one a re-ask once restarted), so a
    re-ask or a later save EXTENDS the saved answer and never adds a second span. A span from
    before the window (an earlier ask, an older bundle) is kept. A question never marked pins
    from the transcript start, as before. ``timeline`` may be passed precomputed (Save all).
    """
    q = session.question(question_id)  # KeyError on unknown id
    stamp = saved_at or now_iso()
    if not question_marks(q):
        span = build_answer_span(transcript, q.asked_at, stamp, up_to)
        q.answers.append(span)
        return span
    if timeline is None:
        timeline = build_timeline(
            session, transcript, lookback_s=lookback_s, min_confidence=min_confidence
        )
    window = window_from_timeline(timeline, question_id)
    if window is None:  # unreachable: the question carries a mark (kept total)
        raise KeyError(question_id)
    span = window_span(transcript, window, stamp, up_to)
    q.asked_anchor_at = span.anchor_at
    q.answers = [s for s in q.answers if s.t_start < window.start] + [span]
    return span


def set_notes(session: Session, question_id: str, notes: str) -> Question:
    """Set a question's per-question notes field (F4). Raises ``KeyError`` for an unknown id."""
    q = session.question(question_id)  # KeyError on unknown id
    q.notes = notes
    return q


# ── F3 / D16 proposals: what the matcher suggests over the transcript so far (pure) ──────────


def compute_proposals(
    session: Session,
    transcript: list[TranscriptLine],
    settings: Settings,
    dismissed: set[str] | None = None,
) -> list[Proposal]:
    """Matcher proposals over the transcript so far, one per still-open question (D16).

    Lexical route only (``chat=None``) — deterministic, no model, no GPU. Only PENDING/SKIPPED
    questions are candidates (``open_only`` inside the matcher), so a question already asked or
    answered never re-surfaces; a dismissed question id is filtered out here. The best-scoring line
    per question wins, and the result is sorted by confidence. Nothing here changes any state.
    """
    if settings.matcher_route == "off" or not transcript:
        return []
    dismissed = dismissed or set()
    index = QuestionIndex.build(session.questions)
    best: dict[str, Proposal] = {}
    for i, line in enumerate(transcript):
        proposal = propose_for_line(
            line, i, index, settings.matcher_route, settings.matcher_min_confidence, chat=None
        )
        if proposal is None or proposal.question_id in dismissed:
            continue
        current = best.get(proposal.question_id)
        if current is None or proposal.confidence > current.confidence:
            best[proposal.question_id] = proposal
    return sorted(best.values(), key=lambda p: p.confidence, reverse=True)


# ── D26 candidate questions: the recruiter's info pack, shown verbatim (pure) ──────────────────

# How many candidate questions the panel lists (newest first). Older ones stay in the transcript.
PACK_PANEL_MAX = 4


def compute_pack_answers(
    session: Session,
    transcript: list[TranscriptLine],
    settings: Settings,
    dismissed: set[str] | None = None,
) -> list[PackAnswer]:
    """Candidate questions over the transcript so far, each with its pack section or none (D26).

    Lexical only (D21 IDF cosine), deterministic, no model. Empty when the bundle has no pack.
    Reads the transcript and the pack; changes nothing — no click on this panel moves a question.
    """
    sections = split_sections(session.job.info_pack)
    if not sections or not transcript:
        return []
    index = InfoPackIndex.build(sections)
    return answer_transcript(transcript, index, settings.info_pack_min_confidence, dismissed)


def pack_view(
    session: Session,
    transcript: list[TranscriptLine],
    settings: Settings,
    dismissed: set[str] | None = None,
) -> dict[str, Any] | None:
    """The ``pack`` block of the snapshot: ``None`` = no pack in the bundle = feature off (D26)."""
    sections = split_sections(session.job.info_pack)
    if not sections:
        return None
    answers = compute_pack_answers(session, transcript, settings, dismissed)
    return {
        "sections": len(sections),
        "answers": [a.as_dict() for a in reversed(answers[-PACK_PANEL_MAX:])],
    }


# ── replay driver (M3 acceptance: demonstrable without a mic) ───────────────────────────────


def _line_from_turn(turn: dict[str, Any]) -> TranscriptLine:
    speaker = turn.get("speaker", "unknown")
    return TranscriptLine(
        t_start=float(turn.get("t_start", 0.0)),
        t_end=float(turn.get("t_end", 0.0)),
        text=str(turn.get("text", "")),
        speaker=Speaker(speaker) if speaker in {s.value for s in Speaker} else Speaker.UNKNOWN,
        lang=str(turn.get("lang", "")),
    )


def build_replay_events(
    turns: list[dict[str, Any]], questions: list[Question]
) -> list[dict[str, Any]]:
    """Prepared transcript turns → an ordered event list for the tracker demo (pure).

    An interviewer turn tagged with ``question_id`` marks that question **asked** (at its start);
    the candidate turn that follows marks it **answered**. Every turn also appends a transcript
    line. Only question ids present in the bundle drive state, so a stray tag is ignored.
    """
    known = {q.id for q in questions}
    events: list[dict[str, Any]] = []
    pending_answer: str | None = None
    for turn in turns:
        line = _line_from_turn(turn)
        events.append({"type": "transcript", "line": to_dict(line)})
        qid = turn.get("question_id")
        if turn.get("speaker") == "interviewer" and qid in known:
            events.append(
                {"type": "question_state", "question_id": qid, "state": "asked", "at": line.t_start}
            )
            pending_answer = qid
        elif turn.get("speaker") == "candidate" and pending_answer is not None:
            events.append(
                {"type": "question_state", "question_id": pending_answer, "state": "answered"}
            )
            pending_answer = None
    return events


def load_replay_turns(path: Path) -> list[dict[str, Any]]:
    """Read a prepared-transcript file: ``{"turns": [...]}`` or a bare list of turns."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("turns", []))
    return list(data)


def _payload_lines(payload: dict[str, Any] | None) -> list[TranscriptLine]:
    """The ``TranscriptLine``s in a persisted ``transcript.json`` payload (empty when absent)."""
    if not payload:
        return []
    from .models import from_dict  # noqa: PLC0415

    return [from_dict(TranscriptLine, row) for row in payload.get("lines", [])]


def _dropped_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row.get("speaker"), row.get("t_start"), row.get("t_end"), row.get("text"))


def merge_dropped(
    existing: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """G13: the ``dropped_silence`` record of every capture — prior file rows + this process's.

    Deduped by (speaker, start, end, text) and time-ordered, so the finish and shutdown writes of
    the same capture leave one copy of each row (idempotent like the lines, #994)."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in [*existing, *new]:
        key = _dropped_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    out.sort(key=lambda r: (float(r.get("t_start") or 0.0), float(r.get("t_end") or 0.0)))
    return out


def live_stats(
    transcript: list[TranscriptLine], live: LiveCapture, base: PipelineStats | None = None
) -> PipelineStats:
    """The ``stats`` block for a live call's ``transcript.json`` — same shape as the post-hoc run.

    ``transcript`` is the ACCUMULATED whole (prior captures merged with this one, #994), so the
    line count and the per-language / per-speaker tallies are recomputed over everything. Audio
    seconds and segment counts add this process's cumulative live totals to ``base`` — the stats of
    the captures already on disk — so a second capture's file reflects both, and re-persisting the
    same capture is idempotent (``base`` is frozen from the pre-existing file, the live totals do
    not change between the finish and shutdown writes). Decode time is not tracked per line on the
    live path, so those fields carry ``base`` forward unchanged.
    """
    base = base or PipelineStats()
    provider = getattr(live.provider, "name", "") if live.provider is not None else ""
    stats = PipelineStats(
        audio_seconds=round(base.audio_seconds + live.total_audio_seconds, 2),
        segments=base.segments + live.total_segments,
        lines=len(transcript),
        decode_seconds=base.decode_seconds,
        total_seconds=base.total_seconds,
        code_switch_segments=base.code_switch_segments,
        decode_passes=base.decode_passes,
        stt_provider=provider or base.stt_provider,
    )
    for line in transcript:
        stats.languages[line.lang or "?"] = stats.languages.get(line.lang or "?", 0) + 1
        key = line.speaker.value if isinstance(line.speaker, Speaker) else "unknown"
        stats.speakers[key] = stats.speakers.get(key, 0) + 1
    return stats


# ── in-memory live state for one served session ─────────────────────────────────────────────


@dataclass
class Cockpit:
    """The bundle + transcript-so-far + websocket subscribers for one served session."""

    session: Session
    settings: Settings
    replay_events: list[dict[str, Any]] = field(default_factory=list)
    transcript: list[TranscriptLine] = field(default_factory=list)
    session_dir: Path | None = None  # set → answer/notes changes persist to session.json (F4)
    dismissed: set[str] = field(default_factory=set)  # proposal question ids waved off (D16)
    dismissed_pack: set[str] = field(default_factory=set)  # D26 pack-answer keys waved off
    live: LiveCapture | None = None  # M4: the ws:/audio streams + STT worker (None = replay only)
    transcript_saved: dict[str, Any] | None = None  # #988: where/when the live transcript landed
    _persist_base: PipelineStats | None = None  # #994: stats of captures already on disk (frozen)
    _base_frozen: bool = False  # #994: has _persist_base been read from the pre-existing file yet
    prior_lines: int = 0  # #1141: lines seeded from a prior capture's transcript.json
    replay_running: bool = False  # #2043: the snapshot says when a replay ends (the UI pill)
    replay_error: str = ""  # #2043: why the last replay stopped early ("" = it did not)
    _subscribers: set[asyncio.Queue] = field(default_factory=set)
    _finish_task: asyncio.Task | None = None
    # #2048: the running /replay task — the event loop holds tasks weakly, so a task nobody
    # references could be garbage-collected mid-run
    replay_task: asyncio.Task | None = None

    @property
    def consent_ok(self) -> bool:
        return self.session.consent.is_complete

    def snapshot(self) -> dict[str, Any]:
        state = session_state(
            self.session, self.transcript, self.settings, self.dismissed, self.dismissed_pack
        )
        state["type"] = "snapshot"
        live = self.live.view() if self.live is not None else None
        if live is not None:
            live["saved"] = self.transcript_saved
            live["prior_lines"] = self.prior_lines
        state["live"] = live
        state["replay"] = {
            "running": self.replay_running,
            "error": self.replay_error,
            # #2062: a broadcast has no request language — the Polish form rides along
            "error_pl": ui_i18n.localize(self.replay_error, "pl"),
        }
        return state

    def seed_prior_lines(self, prior: list[TranscriptLine]) -> int:
        """#1141: make a prior capture's saved lines visible to this process's cockpit.

        Merged (deduped by line identity, time-ordered) into the in-memory transcript so #984
        auto-close (``next_asked_mark``/``close_before``/``live_up_to``), proposals and the
        snapshot/UI see the whole session, not just this process's lines. Persist stays
        idempotent: these lines are already in ``transcript.json``, so the #994 merge dedups them,
        and they never touch ``live.lines`` or the live audio/segment totals (stats unchanged).
        """
        before = len(self.transcript)
        self.transcript[:] = merge_transcript_lines(prior, self.transcript)
        self.prior_lines = len(self.transcript) - before
        return self.prior_lines

    async def add_live_line(self, line: TranscriptLine) -> None:
        """A decoded live line lands in the transcript (time-ordered) and every viewer sees it."""
        insert_line(self.transcript, line)
        await self.broadcast(self.snapshot())

    def persist(self) -> None:
        """Write the bundle back so saved spans + notes survive a reload (F4). No-op if unbound."""
        if self.session_dir is not None:
            save_session(self.session, self.session_dir)

    def persist_transcript(self) -> Path | None:
        """#988/#994: write the live transcript to ``<session_dir>/transcript.json`` (+ ``.txt``).

        Goes through the post-hoc ``pipeline.save_transcript`` — same file, same shape — so
        ``second-chair analyse <session_dir>`` consumes a live call exactly like a recording.
        No-op when the cockpit is unbound (tests, demo), when no line came from the live path (a
        replay-only demo never writes into the bundle), or when the transcript is empty. The files
        sit inside the session folder, so ``purge`` removes them with the rest (D18).

        #994 — a second (or later) live capture ACCUMULATES: the prior ``transcript.json`` is read
        back and this capture's lines are MERGED into it (time-ordered, deduped by line identity)
        rather than overwriting, so an earlier capture in the same session survives. The write stays
        one ``transcript.json`` (+ ``.txt``) inside the folder, so ``purge`` still removes
        everything (D18). Re-persisting the same capture — the ``schedule_finish`` write and then
        the shutdown write — is idempotent: identical lines dedup away, and the audio/segment stats
        add this process's live totals to a base frozen from the pre-existing file (so the second
        write does not double them).
        """
        if self.session_dir is None or self.live is None or not self.live.lines:
            return None
        if not self.transcript:
            return None
        existing = load_transcript_payload(self.session_dir)
        if not self._base_frozen:
            # Freeze the stats of whatever captures were on disk BEFORE this process first wrote,
            # so audio_seconds/segments accumulate without double-counting across re-persists.
            self._persist_base = stats_from_payload(existing)
            self._base_frozen = True
        existing_lines = _payload_lines(existing)
        merged = merge_transcript_lines(existing_lines, self.transcript)
        stats = live_stats(merged, self.live, self._persist_base)
        proposals = compute_proposals(self.session, merged, self.settings, self.dismissed)
        # G13: the live capture's dropped silence phrases join the file's record (D18: the record
        # sits in transcript.json, so purge removes it)
        dropped = merge_dropped(
            list((existing or {}).get("dropped_silence") or []), list(self.live.dropped)
        )
        paths = save_transcript(self.session_dir, merged, stats, proposals, dropped=dropped)
        self.transcript_saved = {
            "path": str(paths["json"]),
            "session_dir": str(self.session_dir),  # #995: the `analyse <session_dir>` target
            "at": now_iso(),
            "lines": len(merged),
        }
        return paths["json"]

    async def finish_live(self) -> Path | None:
        """Live Stop: wait for the decode backlog, persist the transcript, tell every viewer."""
        if self.live is not None:
            await self.live.drain()
        path = self.persist_transcript()
        await self.broadcast(self.snapshot())
        return path

    def schedule_finish(self) -> None:
        """Run ``finish_live`` once per stop, off the closing socket (both roles may close at once)."""
        if self._finish_task is None or self._finish_task.done():
            self._finish_task = asyncio.create_task(self.finish_live(), name="live-finish")

    def _anchor_kw(self) -> dict[str, float]:
        """#2378: the anchor's look-back (ANSWER_ANCHOR_LOOKBACK_SECONDS) + matcher threshold."""
        return {
            "lookback_s": self.settings.answer_anchor_lookback_seconds,
            "min_confidence": self.settings.matcher_min_confidence,
        }

    def transition(self, question_id: str, target: str, at: float | None = None) -> Question:
        """D16 transition; #2378: a NEW ask's mark records its anchor (the matched interviewer
        line near the click, from the transcript so far; None = click fallback / not heard yet —
        the save re-checks it). A re-ask keeps the first anchor."""
        q = apply_transition(self.session, question_id, target, at)
        marks = question_marks(q)
        if q.state is QuestionState.ASKED and at is not None and marks == [at]:
            anchor = find_anchor(
                self.transcript, self.session.questions, question_id, at, **self._anchor_kw()
            )
            q.asked_anchor_at = None if anchor is None else anchor.t_start
        return q

    def save_answer(self, question_id: str, up_to: float | None = None) -> AnswerSpan:
        """Pin a span (F4). With no explicit ``up_to`` the anchored window (#2378) auto-closes at
        the next matched line / asked-mark of another question (#984, D25), else runs to now."""
        span = save_answer(
            self.session, question_id, self.transcript, up_to=up_to, **self._anchor_kw()
        )
        self.persist()
        return span

    def save_unsaved(self) -> list[tuple[str, AnswerSpan]]:
        """#2066 "Save all unsaved": one ordinary save (``save_answer``, the anchored D25 window)
        per asked-but-unsaved question, in asked-mark order; persisted once. Raises
        ``LookupError`` when nothing is waiting — the click is then refused, nothing changes."""
        todo = unsaved_asked(self.session)
        if not todo:
            raise LookupError("no asked question is waiting for a saved answer")
        timeline = build_timeline(self.session, self.transcript, **self._anchor_kw())
        out: list[tuple[str, AnswerSpan]] = []
        for q in todo:
            span = save_answer(self.session, q.id, self.transcript, timeline=timeline)
            out.append((q.id, span))
        self.persist()
        return out

    def set_notes(self, question_id: str, notes: str) -> Question:
        q = set_notes(self.session, question_id, notes)
        self.persist()
        return q

    def confirm_proposal(self, question_id: str) -> Question:
        """Apply a shown proposal ON THE CLICK (D16): mark the matched question asked at its line.

        Recomputes the pending proposals and applies only one that is actually live — a proposal
        the interviewer can currently see. Raises ``KeyError`` when no live proposal matches.
        """
        proposals = compute_proposals(self.session, self.transcript, self.settings, self.dismissed)
        match = next((p for p in proposals if p.question_id == question_id), None)
        if match is None:
            raise KeyError(question_id)
        at = None
        if 0 <= match.line_index < len(self.transcript):
            at = self.transcript[match.line_index].t_start
        q = self.transition(question_id, "asked", at)
        self.persist()
        return q

    def dismiss_proposal(self, question_id: str) -> None:
        """Wave off a proposal so the matcher stops re-surfacing it (D16). Never changes state."""
        self.dismissed.add(question_id)

    def dismiss_pack_answer(self, key: str) -> None:
        """D26: hide one candidate-question pack answer. Never changes any question state."""
        self.dismissed_pack.add(key)

    def apply_replay_event(self, event: dict[str, Any]) -> None:
        if event["type"] == "transcript":
            from .models import from_dict  # noqa: PLC0415

            self.transcript.append(from_dict(TranscriptLine, event["line"]))
        elif event["type"] == "question_state":
            self.transition(event["question_id"], event["state"], event.get("at"))

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    async def broadcast(self, message: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            await q.put(message)


async def run_replay(cockpit: Cockpit, delay: float = 0.0) -> int:
    """Apply the prepared events in order, broadcasting the snapshot after each (demo, no mic).

    #2043: ``snapshot()["replay"]`` tells the page when it ends — the LAST event's snapshot already
    says ``running: False`` (no extra message), and a failure broadcasts one more snapshot with
    ``error`` set. Returns the number of events applied."""
    events = cockpit.replay_events
    cockpit.replay_running, cockpit.replay_error = True, ""
    applied = 0
    try:
        for i, event in enumerate(events):
            cockpit.apply_replay_event(event)
            applied += 1
            if i == len(events) - 1:
                cockpit.replay_running = False
            await cockpit.broadcast(cockpit.snapshot())
            if delay and cockpit.replay_running:
                await asyncio.sleep(delay)
    except Exception as e:  # noqa: BLE001 — a background task: report on the page, not a traceback
        logger.exception("replay stopped after %d of %d events", applied, len(events))
        cockpit.replay_running = False
        cockpit.replay_error = f"stopped after {applied} of {len(events)} events ({e})"
        await cockpit.broadcast(cockpit.snapshot())
    finally:
        cockpit.replay_running = False
    return applied


# ── FastAPI app ─────────────────────────────────────────────────────────────────────────────


async def _provider_or_close(ws: WebSocket, live: LiveCapture) -> bool:
    """#2050: wait for the STT provider WHILE reading the socket. ``True`` = the provider is
    ready; ``False`` = the socket closed first (the client left, or uvicorn's 1012 at shutdown).

    Before, the handler awaited only the load, so a close during a slow first load went unseen:
    it ended on the close if the load happened to finish inside uvicorn's 5 s graceful bound,
    or was cancelled at the bound otherwise — and for a client close it then opened a stream for
    a gone client and fed it audio queued before ``ready``. Now the close always wins, at once.
    Frames sent before ``ready`` break the protocol and are dropped (counted in one INFO line).
    The load itself is shared and shielded (#2032): leaving here never cancels it. A failed
    load raises here, as before."""
    load = asyncio.ensure_future(live.ensure_provider())
    dropped = 0
    recv: asyncio.Future | None = None
    try:
        while True:
            recv = asyncio.ensure_future(ws.receive())
            await asyncio.wait({load, recv}, return_when=asyncio.FIRST_COMPLETED)
            if recv.done():
                message = recv.result()
                recv = None
                if message.get("type") == "websocket.disconnect":
                    return False
                dropped += 1
                continue
            recv.cancel()  # the load is done: the loop after ``ready`` reads the socket from here
            recv = None
            load.result()  # a failed load raises (as before)
            return True
    finally:
        if recv is not None:
            recv.cancel()
        if not load.done():
            load.cancel()  # this waiter only — the shared load is shielded (#2032)
        if dropped:
            logger.info("dropped %d /audio message(s) sent before 'ready' (protocol)", dropped)


def home_links(home: str | None, session_dir: Path | None, job_title: str) -> dict[str, Any]:
    """W6a (#2371): the cockpit's way back — ``home`` is the workspace home that spawned this
    cockpit (``procs.HOME_URL_ENV``, already checked to be a loopback origin). The job link is
    given only when the bundle sits in a workspace job (``jobs/<job>/interviews/<name>/``, D28);
    it opens the job page at this interview. No home (``serve <folder>`` by hand) → no links."""
    out: dict[str, Any] = {"workspace": None, "job": None, "job_title": job_title}
    if not home:
        return out
    out["workspace"] = home + "/"
    if session_dir is not None and session_dir.parent.name == "interviews":
        job_dir = session_dir.parent.parent
        try:
            slug, name = check_session_id(job_dir.name), check_session_id(session_dir.name)
        except BadSessionId:
            return out
        if (job_dir / "job.json").is_file():
            out["job"] = f"{home}/job/{slug}?iv={name}"
    return out


def create_app(
    settings: Settings,
    session: Session,
    replay_events: list[dict[str, Any]] | None = None,
    session_dir: Path | None = None,
    stt_provider: SttProvider | None = None,
    vad: object | None = None,
    home_url: str | None = None,
) -> FastAPI:
    """Build the loopback cockpit app for one session bundle. No server is started here (MOD).

    ``session_dir`` (the bundle folder) makes saved answer spans + notes persist to
    ``session.json`` (F4); omit it and the cockpit keeps them in memory only (tests, replay demo).
    ``stt_provider`` / ``vad`` are injection points for the live path (M4): tests pass a stub
    provider and an always-on VAD so ``ws:/audio`` is exercised with no model and no GPU; the app
    defaults to ``build_stt_provider(settings, session)`` built lazily on the first audio socket.
    ``home_url`` (W6a): the workspace home this cockpit was opened from (``GET /nav``); None for
    a cockpit started standalone — the page then shows no link back.
    """

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        # #2053: a kept WAV whose /audio handler did not close it (cancelled at the graceful bound)
        # is finalized first — header + rename, no waiting, so the drain bound below is unchanged.
        if cockpit.live is not None:
            cockpit.live.finalize_audio()
        # #988: a live call the interviewer never stopped still lands on disk at shutdown.
        # #2027: decode what is still in the live backlog first (bounded) — the loop ends right
        # after this, cancelling the worker and any ``live-finish`` task mid-drain.
        if cockpit.live is not None:
            await cockpit.live.drain_for(LIVE_DRAIN_TIMEOUT_S)
        cockpit.persist_transcript()
        # #2028: a decode (or provider load) still running is on a daemon thread — nothing joins
        # it, so serve releases the lock and exits now; only after this persist is it abandoned.
        if cockpit.live is not None:
            cockpit.live.abandon_in_flight()

    app = FastAPI(
        title="Second Chair cockpit",  # D27 public name
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    cockpit = Cockpit(
        session=session,
        settings=settings,
        replay_events=list(replay_events or []),
        session_dir=session_dir,
    )

    def _provider_factory() -> SttProvider:
        if stt_provider is not None:
            return stt_provider
        # W3b: the live STT asks for ITS feature's route (stt_live); a cloud route without an
        # OpenAI-compatible key is refused here, never run locally instead
        problem = route_problem(settings, "stt_live")
        if problem:
            raise ValueError(problem)
        return build_stt_provider(settings_for(settings, "stt_live"), session)

    def _prior_clock_base() -> float:
        """#1003: start this process's live clock after any capture already saved in the bundle.

        Route (1), offset at capture start: every live line, asked-mark (stamped from a line's
        ``t_start``) and saved answer span of this process then shares ONE shifted timeline, so the
        spans persisted to session.json match the lines persisted to transcript.json. Shifting at
        persist/merge instead would leave the spans on the un-shifted clock (desync) — rejected.

        #1141: the SAME single read also seeds the cockpit with the prior lines (route 2 — lazy,
        on the first audio socket), so auto-close/proposals/the UI see the prior capture. It runs
        once per process (``LiveCapture`` calls the source once), before any live line exists, so
        it can never pick up this process's own writes; a replay-only serve never reaches it.
        """
        if session_dir is None:
            return 0.0
        prior = _payload_lines(load_transcript_payload(session_dir))
        cockpit.seed_prior_lines(prior)
        return capture_clock_base(prior)

    cockpit.live = LiveCapture(
        settings,
        session,
        _provider_factory,
        on_line=cockpit.add_live_line,
        vad=vad,
        clock_base=_prior_clock_base,
        # #2053 (SI3, D18, D28): KEEP_AUDIO=1 keeps each role's raw stream in <bundle>/audio/,
        # inside the bundle so purge removes it. Off (default) or unbound → nothing is written.
        audio_dir=(
            session_dir / KEPT_AUDIO_DIR
            if settings.keep_audio and session_dir is not None
            else None
        ),
    )
    app.state.cockpit = cockpit
    app.state.host = settings.host  # loopback floor, refused elsewhere at settings load (D14)
    app.state.port = settings.port

    def _consent_gate() -> JSONResponse | None:
        if cockpit.consent_ok:
            return None
        return JSONResponse(
            status_code=403,
            content={
                "error": "consent_required",
                "detail": "No session view until the bundle's consent record is complete (D18).",
                "disclosure": disclosure_payload(settings),
                "session_id": session.id,
                "candidate": session.candidate.display_name,
            },
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(COCKPIT_HTML.read_text(encoding="utf-8"))

    @app.get("/nav")
    async def nav() -> Any:
        # W6a (#2371): not consent-gated — URLs and the job title only, no candidate data
        return home_links(home_url, session_dir, session.job.title)

    @app.get("/session")
    async def get_session() -> Any:
        gate = _consent_gate()
        if gate is not None:
            return gate
        return cockpit.snapshot()

    def _refusal(request: Request, status: int, message: str) -> JSONResponse:
        """``error`` = the machine form, as before; ``message`` = it in the page's interface
        language (#2062, ``X-UI-Lang``)."""
        lang = ui_i18n.ui_lang(request.headers.get(ui_i18n.HEADER))
        return JSONResponse(
            status_code=status,
            content={"error": message, "message": ui_i18n.localize(message, lang)},
        )

    @app.get("/static/i18n.js")
    async def i18n_runtime() -> Response:
        # #2062: the pages' interface-language runtime + catalogues (no build step)
        return Response(I18N_JS.read_bytes(), media_type=JS_TYPE)

    @app.get("/static/i18n/catalogues.js")
    async def i18n_catalogues() -> Response:
        return Response(ui_i18n.catalogues_script(), media_type=JS_TYPE)

    @app.post("/question/{question_id}/state")
    async def set_state(question_id: str, payload: dict[str, Any], request: Request) -> Any:
        gate = _consent_gate()
        if gate is not None:
            return gate
        target = str(payload.get("state", ""))
        at = payload.get("at")
        try:
            q = cockpit.transition(question_id, target, float(at) if at is not None else None)
        except KeyError:
            return _refusal(request, 404, f"no question {question_id!r}")
        except IllegalTransition as e:
            return _refusal(request, 409, str(e))
        await cockpit.broadcast(cockpit.snapshot())
        return {"question": question_view(q, session.languages), "counts": session.counts()}

    @app.post("/question/{question_id}/answer")
    async def save_answer_route(
        question_id: str, request: Request, payload: dict[str, Any] | None = None
    ) -> Any:
        """F4: pin the transcript span onto the question — asked-mark → ``up_to`` when the
        client picked a line, else auto-closed at the next question's asked-mark or now (#984)."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        up_to = (payload or {}).get("up_to")
        try:
            span = cockpit.save_answer(question_id, float(up_to) if up_to is not None else None)
        except KeyError:
            return _refusal(request, 404, f"no question {question_id!r}")
        await cockpit.broadcast(cockpit.snapshot())
        q = session.question(question_id)
        # NB: whether the bound was auto-closed (#984) or explicitly picked is visible in the
        # saved span itself (its ``t_end``), not as a separate response flag. A prior
        # ``explicit_up_to`` flag was returned here but never consumed: the render pipeline is
        # broadcast-driven (this route broadcasts a fresh snapshot BEFORE returning, and every
        # re-render rebuilds spans from the persisted ``q.answers``, which retain no memory of how
        # ``up_to`` was chosen), so a distinction fed only by this ephemeral body would be wiped by
        # the snapshot broadcast. Surfacing it durably would mean persisting the flag on the
        # AnswerSpan (D15 schema) — disproportionate — so the unused field is dropped (#996).
        return {
            "question": question_view(q, session.languages),
            "saved": answer_span_view(span),
        }

    @app.post("/answers/save-unsaved")
    async def save_unsaved_route(request: Request) -> Any:
        """#2066 "Save all unsaved (N)": the click saves every asked-but-unsaved question through
        the ordinary save path (D25 auto-close per question). Refused (409) when none is waiting."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        try:
            saved = cockpit.save_unsaved()
        except LookupError as e:
            return _refusal(request, 409, str(e.args[0]))
        await cockpit.broadcast(cockpit.snapshot())
        return {
            "saved": [{"question_id": qid, **answer_span_view(span)} for qid, span in saved],
            "counts": session.counts(),
        }

    @app.post("/question/{question_id}/notes")
    async def set_notes_route(question_id: str, payload: dict[str, Any], request: Request) -> Any:
        """F4: set the per-question notes field."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        try:
            q = cockpit.set_notes(question_id, str(payload.get("notes", "")))
        except KeyError:
            return _refusal(request, 404, f"no question {question_id!r}")
        await cockpit.broadcast(cockpit.snapshot())
        return {"question": question_view(q, session.languages)}

    @app.post("/proposals/{question_id}/confirm")
    async def confirm_proposal_route(question_id: str, request: Request) -> Any:
        """D16: apply a shown proposal ONLY on this explicit click — mark the question asked."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        try:
            q = cockpit.confirm_proposal(question_id)
        except KeyError:
            return _refusal(request, 404, f"no live proposal for {question_id!r}")
        except IllegalTransition as e:
            return _refusal(request, 409, str(e))
        await cockpit.broadcast(cockpit.snapshot())
        return {"question": question_view(q, session.languages), "counts": session.counts()}

    @app.post("/proposals/{question_id}/dismiss")
    async def dismiss_proposal_route(question_id: str) -> Any:
        """D16: wave off a proposal (never changes state); the matcher stops re-surfacing it."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        cockpit.dismiss_proposal(question_id)
        await cockpit.broadcast(cockpit.snapshot())
        return {"dismissed": sorted(cockpit.dismissed)}

    @app.post("/pack/{key}/dismiss")
    async def dismiss_pack_route(key: str) -> Any:
        """D26: hide one candidate-question pack answer. Changes no question state."""
        gate = _consent_gate()
        if gate is not None:
            return gate
        cockpit.dismiss_pack_answer(key)
        await cockpit.broadcast(cockpit.snapshot())
        return {"dismissed": sorted(cockpit.dismissed_pack)}

    @app.post("/replay")
    async def replay(request: Request, delay: float = 0.0) -> Any:
        gate = _consent_gate()
        if gate is not None:
            return gate
        if not cockpit.replay_events:
            return _refusal(request, 404, "no replay prepared")
        if cockpit.replay_running:
            return _refusal(request, 409, "a replay is already running")
        cockpit.replay_running = True  # before the task starts: a second click is refused
        cockpit.replay_task = asyncio.create_task(run_replay(cockpit, delay), name="replay")
        return JSONResponse(status_code=202, content={"events": len(cockpit.replay_events)})

    @app.websocket("/events")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        if not cockpit.consent_ok:
            await ws.send_json(
                {"type": "consent_required", "disclosure": disclosure_payload(settings)}
            )
            await ws.close()
            return
        queue = cockpit.subscribe()

        async def push() -> None:
            await ws.send_json(cockpit.snapshot())
            while True:
                await ws.send_json(await queue.get())

        async def until_disconnect() -> None:
            # #2023: the cockpit sends nothing here, but the disconnect (a closed tab, or uvicorn's
            # close-1012 on shutdown) only reaches a handler that receives. Parked on queue.get()
            # alone, the handler outlived the socket and uvicorn's graceful drain waited on it.
            while (await ws.receive()).get("type") != "websocket.disconnect":
                pass

        tasks = [asyncio.create_task(push()), asyncio.create_task(until_disconnect())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                error = task.exception()
                if error is not None and not isinstance(error, (WebSocketDisconnect, RuntimeError)):
                    raise error
        finally:
            cockpit.unsubscribe(queue)  # first: even a cancel landing below must drop the queue
            for task in tasks:
                task.cancel()
            # #2033: wait, not gather. A cancel of THIS handler landing while gather waits on the
            # already-cancelled children surfaced as a child's bare CancelledError(), not the
            # canceller's — an anyio cancel scope (TestClient's) then did not recognise it as its
            # own and let it escape. ``asyncio.wait`` re-raises only this task's own cancel.
            await asyncio.wait(tasks)
            for task in tasks:
                if not task.cancelled():
                    task.exception()  # retrieved (decided above which ones matter): no log noise

    @app.websocket("/audio")
    async def audio(ws: WebSocket, role: str = "") -> None:
        """M4 (D13/D22/D24): one PCM16/16 kHz stream per role. Refused before consent (D18).

        Protocol: the handshake is refused (HTTP 403) when consent is incomplete or the role is
        unknown; the first message must be the JSON ``hello``; then binary frames of any size;
        ``{"type": "end"}`` (or a disconnect) flushes the last segment. The server answers
        ``ready`` after the hello and ``ended`` on close.
        """
        live = cockpit.live
        if not cockpit.consent_ok or live is None:
            await ws.close(code=1008)  # before accept → HTTP 403 (D18)
            return
        try:
            role_name = parse_role(role).value
        except LiveProtocolError:
            await ws.close(code=1008)  # unknown role → HTTP 403
            return
        await ws.accept()
        try:
            first = await ws.receive()
            if first.get("type") == "websocket.disconnect":
                return
            parse_hello(first.get("text") or "", settings)
        except LiveProtocolError as e:
            await ws.send_json({"type": "error", "error": str(e)})
            await ws.close(code=1003)
            return
        try:
            # may load a model — off the loop, before audio flows; #2050: the socket is read
            # meanwhile, so a close (the client's, or uvicorn's 1012 at shutdown) ends it now
            ready = await _provider_or_close(ws, live)
        except asyncio.CancelledError:
            # #2034: a cancel while parked (a backstop now: #2050 ends on the close first).
            # Re-raising would end the same way, but uvicorn's run_asgi logs ANY exception from
            # the app ("Exception in ASGI application" + traceback), so it is one WARNING and the
            # handler ends: no stream is open, so there is nothing to flush or persist.
            logger.warning(
                "shutdown: /audio handler for role %r cancelled while waiting for the STT "
                "provider load — no stream was open, no audio was consumed",
                role_name,
            )
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()  # the cancel is handled: the task ends now, by returning
            return
        if not ready:
            logger.warning(
                "/audio for role %r closed while waiting for the STT provider load — no stream "
                "was opened, no audio was consumed (the load goes on for the next socket)",
                role_name,
            )
            return
        stream = live.open_stream(role_name)
        await ws.send_json(
            {
                "type": "ready",
                "role": role_name,
                "sample_rate": settings.sample_rate,
                "frame_bytes": frame_bytes(settings),
                "offset": round(stream.offset, 3),
            }
        )
        await cockpit.broadcast(cockpit.snapshot())
        try:
            while True:
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is not None:
                    stopped = len(live.kept_stopped)
                    await live.feed(role_name, data)
                    if len(live.kept_stopped) != stopped:  # #2068: a kept WAV just failed
                        await cockpit.broadcast(cockpit.snapshot())
                    continue
                text = message.get("text")
                if text:
                    try:
                        control = json.loads(text)
                    except ValueError:
                        control = {}
                    if control.get("type") == "end":
                        break
        except (WebSocketDisconnect, LiveProtocolError, RuntimeError):
            pass
        finally:
            flushed = await live.close_stream(role_name)
            try:
                await ws.send_json(
                    {
                        "type": "ended",
                        "role": role_name,
                        "segments": stream.segments,
                        "flushed": flushed,
                    }
                )
                await ws.close()
            except (WebSocketDisconnect, RuntimeError):
                pass
            await cockpit.broadcast(cockpit.snapshot())
            if not live.active:
                cockpit.schedule_finish()  # #988: last role closed → drain, persist, broadcast

    return app


def serve(
    settings: Settings,
    session: Session,
    replay_events: list[dict[str, Any]] | None,
    session_dir: Path | None = None,
) -> None:
    """Launch uvicorn on the loopback host/port from Settings (D14). The only I/O in this module.

    #1142: a bound ``session_dir`` is locked for this process first (``session_lock``) — a second
    ``serve`` on the same folder (e.g. another ``--port``) raises ``SessionLocked`` before binding.
    Every serve locks, replay demo or not: any cockpit may start a live capture and writes
    ``session.json`` on save/notes. The lock is released when uvicorn returns (clean shutdown).

    #1563: SIGTERM (``docker stop``, ``kill``, systemd) is a clean stop too. uvicorn (0.52) traps
    SIGTERM, shuts down gracefully, restores the PREVIOUS handler and re-raises the signal — with
    the default disposition that killed the process before ``finally`` ran, leaking the lock.
    So on POSIX we install a handler first that raises ``_Terminated``: uvicorn restores it and
    re-raises into it, the exception unwinds through ``finally`` (lock released), and serve returns
    normally → exit 0, same as Ctrl-C (uvicorn swallows the re-raised KeyboardInterrupt). The same
    handler covers a SIGTERM during startup, before uvicorn's own handlers are in place.

    #2023: one signal must also stop serve while a cockpit tab is connected. uvicorn's graceful
    shutdown closes each websocket (1012) and then waits for the app's handlers to return; the
    ``/events`` handler now ends on that close, and ``GRACEFUL_SHUTDOWN_S`` bounds the wait for
    any handler that does not (before: unbounded — only a second signal forced the exit).

    #2027: with ``/audio`` open, the closing handler flushes the open segment; the lifespan
    shutdown then decodes the live backlog for at most ``LIVE_DRAIN_TIMEOUT_S`` before persisting
    the transcript (before: it persisted at once and the loop's end cancelled the decode, so the
    backlog never reached disk). What is still undecoded then is dropped with one WARNING.

    #2028: a decode (or provider load) still running then runs on a daemon thread, so neither
    ``asyncio.run``'s default-executor shutdown nor the interpreter-exit join waits for it: the
    lifespan persists, logs one WARNING, the lock is released and the process exits.
    """
    import uvicorn  # noqa: PLC0415 — heavy import stays out of the pure path

    from . import session_lock  # noqa: PLC0415

    previous = _trap_sigterm()
    try:
        if session_dir is not None:
            session_lock.acquire(session_dir)
        try:
            app = create_app(
                settings,
                session,
                replay_events,
                session_dir=session_dir,
                # W6a: set by the workspace that spawned this cockpit; absent when run by hand
                home_url=procs.parse_home_url(os.environ.get(procs.HOME_URL_ENV)),
            )
            uvicorn.run(
                app,
                host=settings.host,
                port=settings.port,
                log_level="warning",
                timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
            )
        finally:
            if session_dir is not None:
                session_lock.release(session_dir)
    except _Terminated:
        pass  # a requested stop: lock released above, exit like Ctrl-C (status 0)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


class _Terminated(BaseException):
    """Raised by serve's SIGTERM handler (#1563); BaseException so no ``except Exception`` eats it."""


def _raise_terminated(signum: int, frame: Any) -> None:
    raise _Terminated


def _trap_sigterm() -> Any:
    """POSIX main thread: route SIGTERM to ``_Terminated``; return the handler to restore, else None.

    Windows is left untouched (#1563): no deliverable SIGTERM there (``TerminateProcess`` cannot be
    caught), and a non-main thread (tests) cannot set signal handlers.
    """
    if os.name == "nt" or threading.current_thread() is not threading.main_thread():
        return None
    return signal.signal(signal.SIGTERM, _raise_terminated)

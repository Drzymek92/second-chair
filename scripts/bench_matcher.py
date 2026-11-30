"""Benchmark the question-matcher routes against a labelled transcript (G1 / P1).

The routes exist so they can be compared, not asserted about. This scores each one on the
synthetic mock interview, whose ground truth says which bank question each interviewer turn was
asking, and prints precision / recall / F1 plus wall-clock cost per line.

    python scripts/bench_matcher.py                      # lexical only (no model needed)
    python scripts/bench_matcher.py --routes lexical,llm,hybrid
    python scripts/bench_matcher.py --transcript <dir>   # score a real saved transcript instead

#2049 — the labelled per-line fixture (``tests/fixtures/matcher_hard/lines.json``: paraphrases,
near-misses, partial asks, follow-ups; PL + EN, synthetic). Every line is scored ON ITS OWN against
the whole bank (all questions open), each route runs ``--reps`` times from a cold model (D23), and
the model routes report per-call latency p50/p95 and parse failures (a reply that is neither a
bank id nor NONE). ``--live`` adds the cockpit path: the fixture lines are replayed in-process
into ``/events`` and each final line is timed to the websocket snapshot that carries it.

    python scripts/bench_matcher.py --fixture tests/fixtures/matcher_hard/lines.json \\
        --routes lexical,llm,hybrid --reps 2 --live --out <dir>

The cockpit itself asks no model (``server.compute_proposals`` passes ``chat=None`` → lexical
whatever MATCHER_ROUTE says). For llm/hybrid ``--live`` therefore measures a PROJECTED wiring that
exists only in this harness: one think-off model call per NEW final line, cached, inside the
snapshot — the cost a model-backed cockpit route would add.

A route is only allowed to win on numbers printed by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from recruiter_copilot.config import load_settings  # noqa: E402
from recruiter_copilot.matcher import (  # noqa: E402
    QuestionIndex,
    parse_llm_answer,
    propose_all,
    propose_for_line,
)
from recruiter_copilot.models import Question, Speaker, TranscriptLine  # noqa: E402
from recruiter_copilot.pipeline import load_transcript  # noqa: E402
from recruiter_copilot.store import load_session  # noqa: E402

FIXTURE_JSON = PROJECT / "tests" / "fixtures" / "mock_interview.json"
SAMPLE_SESSION = PROJECT / "examples" / "sample_session"
DEMO_SESSION = PROJECT / "examples" / "demo_session"  # consent complete → /events streams
POSITIVE = ("paraphrase", "reordered", "colloquial", "partial", "cross_language")
NEGATIVE = ("near_miss", "follow_up", "logistics", "statement")


# ── #2049: the labelled per-line fixture ─────────────────────────────────────────────────────


def load_fixture(path: Path) -> tuple[list[Question], list[TranscriptLine], list[dict[str, Any]]]:
    """``lines.json`` → (bank questions, one interviewer line per labelled turn, the labels)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bank = [
        Question(id=q["id"], text=dict(q["text"]), intent=q.get("intent", "")) for q in data["bank"]
    ]
    labels = list(data["lines"])
    lines = [
        TranscriptLine(10.0 * i, 10.0 * i + 4.0, row["text"], Speaker.INTERVIEWER, row["lang"])
        for i, row in enumerate(labels)
    ]
    return bank, lines, labels


def score_lines(got: list[str | None], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-line P/R/F1 (a wrong id is one FP and one FN) + failure counts per category."""
    tp = fp = fn = wrong = 0
    fails: Counter[str] = Counter()
    for pick, row in zip(got, labels, strict=True):
        want = row.get("expect")
        if want and pick == want:
            tp += 1
        elif want and pick:
            fp, fn, wrong = fp + 1, fn + 1, wrong + 1
            fails[f"wrong_id:{row['category']}"] += 1
        elif want:
            fn += 1
            fails[f"missed:{row['category']}"] += 1
        elif pick:
            fp += 1
            fails[f"false_alarm:{row['category']}"] += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "wrong_id": wrong,
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
        "failures": dict(sorted(fails.items())),
    }


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered) / 100) - 1))
    return round(ordered[k], 7)


@dataclass
class RecordingChat:
    """Wraps a provider; records every call's latency and reply text. ``without_thinking()``
    returns a recorder around the think-off copy that writes into the SAME call list."""

    inner: Any
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def without_thinking(self) -> RecordingChat:
        quick = getattr(self.inner, "without_thinking", None)
        return RecordingChat(quick() if callable(quick) else self.inner, self.calls)

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        t0 = time.perf_counter()
        reply = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.calls.append(
            {
                "s": time.perf_counter() - t0,
                "text": str(getattr(reply, "text", "")),
                "out_tok": int(getattr(reply, "output_tokens", 0) or 0),
                "effort": str(getattr(self.inner, "reasoning_effort", "") or ""),
            }
        )
        return reply


def parse_failures(calls: list[dict[str, Any]], valid_ids: set[str]) -> int:
    """Replies that name no bank id and are not NONE (the matcher treats them as no match)."""
    bad = 0
    for c in calls:
        if parse_llm_answer(c["text"], valid_ids) is None and "NONE" not in c["text"].upper():
            bad += 1
    return bad


def run_fixture_route(
    route: str,
    bank: list[Question],
    lines: list[TranscriptLine],
    labels: list[dict[str, Any]],
    min_conf: float,
    chat: RecordingChat | None,
) -> dict[str, Any]:
    """One rep of one route: every line on its own against the whole (open) bank."""
    index = QuestionIndex.build(bank)
    picks: list[str | None] = []
    per_line: list[float] = []
    if chat is not None:
        chat.calls.clear()
    for i, line in enumerate(lines):
        t0 = time.perf_counter()
        p = propose_for_line(line, i, index, route, min_conf, chat=chat)
        per_line.append(time.perf_counter() - t0)
        picks.append(p.question_id if p else None)
    out = score_lines(picks, labels)
    calls = list(chat.calls) if chat is not None else []
    call_s = [c["s"] for c in calls]
    out.update(
        picks=picks,
        model_calls=len(calls),
        parse_failures=parse_failures(calls, {q.id for q in bank}),
        efforts=sorted({c["effort"] for c in calls}),
        out_tok_mean=round(statistics.mean(c["out_tok"] for c in calls), 1) if calls else None,
        call_p50_s=pct(call_s, 50),
        call_p95_s=pct(call_s, 95),
        line_p50_ms=round(1000 * (pct(per_line, 50) or 0.0), 3),
        line_p95_ms=round(1000 * (pct(per_line, 95) or 0.0), 3),
    )
    return out


def live_latency(
    route: str,
    bank: list[Question],
    lines: list[TranscriptLine],
    settings: Any,
    chat: RecordingChat | None,
    delay: float,
) -> dict[str, Any]:
    """Replay the fixture lines into an in-process cockpit and time each final line to the
    ``/events`` snapshot that carries it (and to the proposal it raised, when it raised one).

    lexical/off run the cockpit unchanged. llm/hybrid swap ``server.compute_proposals`` for a
    harness-only incremental version (one model call per NEW line, cached) — see the docstring."""
    import dataclasses

    from fastapi.testclient import TestClient

    from recruiter_copilot import server
    from recruiter_copilot.models import to_dict

    session = load_session(DEMO_SESSION)
    session.questions = [dataclasses.replace(q) for q in bank]
    events = [{"type": "transcript", "line": to_dict(line)} for line in lines]
    live_settings = dataclasses.replace(settings, matcher_route=route)
    original = server.compute_proposals
    if route in ("llm", "hybrid"):
        cache: dict[int, Any] = {}

        def model_backed(sess, transcript, sett, dismissed=None):  # noqa: ANN001, ANN202
            index = QuestionIndex.build(sess.questions)
            best: dict[str, Any] = {}
            for i, line in enumerate(transcript):
                if i not in cache:
                    cache[i] = propose_for_line(
                        line, i, index, route, sett.matcher_min_confidence, chat=chat
                    )
                p = cache[i]
                if p is None or p.question_id in (dismissed or set()):
                    continue
                if p.question_id not in best or p.confidence > best[p.question_id].confidence:
                    best[p.question_id] = p
            return sorted(best.values(), key=lambda p: p.confidence, reverse=True)

        server.compute_proposals = model_backed
    stamps: dict[int, float] = {}
    line_ms: list[float] = []
    proposal_ms: list[float] = []
    try:
        app = server.create_app(live_settings, session, replay_events=events)
        cockpit = app.state.cockpit
        applied = cockpit.apply_replay_event

        def timed(event: dict[str, Any]) -> None:
            stamps[len(cockpit.transcript)] = time.perf_counter()
            applied(event)

        cockpit.apply_replay_event = timed
        with TestClient(app) as client, client.websocket_connect("/events") as ws:
            ws.receive_json()  # the connect snapshot
            assert client.post("/replay", params={"delay": delay}).status_code == 202
            seen = 0
            while seen < len(lines):
                snap = ws.receive_json()
                now = time.perf_counter()
                n = len(snap.get("transcript", []))
                if n <= seen:
                    continue
                seen = n
                k = n - 1
                ms = 1000 * (now - stamps[k])
                line_ms.append(ms)
                if any(p["line_index"] == k for p in snap.get("proposals", [])):
                    proposal_ms.append(ms)
    finally:
        server.compute_proposals = original
    return {
        "lines": len(line_ms),
        "proposals_raised": len(proposal_ms),
        "line_p50_ms": round(pct(line_ms, 50) or 0.0, 2),
        "line_p95_ms": round(pct(line_ms, 95) or 0.0, 2),
        "proposal_p50_ms": round(pct(proposal_ms, 50) or 0.0, 2) if proposal_ms else None,
        "proposal_p95_ms": round(pct(proposal_ms, 95) or 0.0, 2) if proposal_ms else None,
        "wiring": (
            "cockpit as shipped"
            if route in ("lexical", "off")
            else "projected: harness-only model call per new line"
        ),
    }


def fixture_main(args: argparse.Namespace) -> int:
    settings = load_settings(env_file=Path("/dev/null"))
    min_conf = (
        args.min_confidence if args.min_confidence is not None else settings.matcher_min_confidence
    )
    bank, lines, labels = load_fixture(Path(args.fixture))
    n_pos = sum(bool(r.get("expect")) for r in labels)
    routes = [r.strip() for r in args.routes.split(",") if r.strip()]
    chat: RecordingChat | None = None
    report: dict[str, Any] = {
        "fixture": str(args.fixture),
        "lines": len(lines),
        "positives": n_pos,
        "negatives": len(lines) - n_pos,
        "categories": dict(Counter(r["category"] for r in labels)),
        "min_confidence": min_conf,
        "reps": args.reps,
        "routes": {},
        "live": {},
    }
    if any(r in ("llm", "hybrid") for r in routes):
        from recruiter_copilot.llm import build_chat_provider  # noqa: PLC0415

        chat = RecordingChat(build_chat_provider(settings))
        report["model"] = getattr(chat.inner, "name", "")
    print(
        f"fixture {len(lines)} lines ({n_pos} positive) · routes {routes} · reps {args.reps} · "
        f"model {report.get('model', '-')}",
        flush=True,
    )
    try:
        for route in routes:
            model = route in ("llm", "hybrid")
            reps = []
            for rep in range(1, args.reps + 1):
                if model and chat is not None:
                    reset = getattr(chat.inner, "reset_prompt_cache", None)
                    cold = bool(reset()) if callable(reset) else None  # D23: cold per rep
                else:
                    cold = None
                r = run_fixture_route(route, bank, lines, labels, min_conf, chat if model else None)
                r.update(rep=rep, cold_reset=cold)
                reps.append(r)
                print(
                    f"{route:8} rep {rep} P {r['precision']:.3f} R {r['recall']:.3f} "
                    f"F1 {r['f1']:.3f} calls {r['model_calls']} parse_fail "
                    f"{r['parse_failures']} call p50/p95 {r['call_p50_s']}/{r['call_p95_s']} s "
                    f"fails {r['failures']}",
                    flush=True,
                )
            report["routes"][route] = reps
            if args.live:
                lv = live_latency(
                    route, bank, lines, settings, chat if model else None, args.live_delay
                )
                report["live"][route] = lv
                print(f"{route:8} live {json.dumps(lv)}", flush=True)
    finally:
        if chat is not None:
            reset = getattr(chat.inner, "reset_prompt_cache", None)
            if callable(reset):
                reset()  # leave the GPU idle
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "matcher_hard.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {out / 'matcher_hard.json'}")
    return 0


def truth_by_line(lines: list[TranscriptLine], turns: list[dict]) -> dict[int, str]:
    """Map each transcript line index to the question id its turn was asking.

    Matched on time overlap, not on order, so a segmenter that merges or splits a turn is
    scored honestly rather than silently shifting every label by one.
    """
    out: dict[int, str] = {}
    for i, line in enumerate(lines):
        if line.speaker is Speaker.CANDIDATE:
            continue
        best, best_overlap = None, 0.0
        for turn in turns:
            if turn.get("speaker") != "interviewer" or not turn.get("question_id"):
                continue
            overlap = min(line.t_end, turn["t_end"]) - max(line.t_start, turn["t_start"])
            if overlap > best_overlap:
                best, best_overlap = turn["question_id"], overlap
        if best and best_overlap > 0.5:
            out[i] = best
    return out


def score(proposals, truth: dict[int, str], n_lines: int) -> dict:
    """Per-line scoring: a proposal is correct only if it names the right question on that line."""
    by_line = {p.line_index: p for p in proposals}
    tp = fp = fn = 0
    wrong_id = 0
    for i in range(n_lines):
        expected = truth.get(i)
        got = by_line.get(i)
        if expected and got and got.question_id == expected:
            tp += 1
        elif expected and got:
            fp += 1
            wrong_id += 1
            fn += 1
        elif expected and not got:
            fn += 1
        elif got and not expected:
            fp += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "wrong_id": wrong_id,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="lexical")
    ap.add_argument("--transcript", default=None, help="folder holding transcript.json")
    ap.add_argument("--session", default=str(SAMPLE_SESSION))
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fixture", default=None, help="#2049: labelled per-line lines.json")
    ap.add_argument("--reps", type=int, default=1, help="--fixture: cold reps per route")
    ap.add_argument("--live", action="store_true", help="--fixture: + cockpit /events latency")
    ap.add_argument("--live-delay", type=float, default=0.3, help="seconds between replay lines")
    ap.add_argument("--out", default=None, help="--fixture: folder for matcher_hard.json")
    args = ap.parse_args()
    if args.fixture:
        return fixture_main(args)

    settings = load_settings(env_file=Path("/dev/null"))
    min_conf = (
        args.min_confidence if args.min_confidence is not None else settings.matcher_min_confidence
    )
    session = load_session(Path(args.session))

    if args.transcript:
        lines = load_transcript(Path(args.transcript))
    else:
        raise SystemExit(
            "--transcript <folder> is required (run `second-chair analyse` first)"  # D27
        )

    truth = truth_by_line(lines, json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))["turns"])
    results = {}
    chat = None
    for route in [r.strip() for r in args.routes.split(",") if r.strip()]:
        if route in ("llm", "hybrid") and chat is None:
            from recruiter_copilot.llm import build_chat_provider  # noqa: PLC0415

            chat = build_chat_provider(settings)
        t0 = time.perf_counter()
        proposals = propose_all(
            lines, session.questions, route=route, min_confidence=min_conf, chat=chat
        )
        elapsed = time.perf_counter() - t0
        r = score(proposals, truth, len(lines))
        r["seconds_total"] = round(elapsed, 3)
        r["ms_per_line"] = round(1000 * elapsed / max(1, len(lines)), 1)
        r["proposals"] = [p.as_dict() for p in proposals]
        results[route] = r

    if args.json:
        print(
            json.dumps(
                {"labelled_questions": len(truth), "routes": results}, indent=2, ensure_ascii=False
            )
        )
        return 0

    print(f"transcript: {len(lines)} lines, {len(truth)} labelled interviewer questions")
    print(f"threshold: min_confidence={min_conf}")
    print(f"{'route':10} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'ms/line':>8}")
    for route, r in results.items():
        print(
            f"{route:10} {r['precision']:6.2f} {r['recall']:6.2f} {r['f1']:6.2f} "
            f"{r['tp']:4d} {r['fp']:4d} {r['fn']:4d} {r['ms_per_line']:8.1f}"
        )
    print()
    for route, r in results.items():
        print(f"-- {route} proposals --")
        for p in r["proposals"]:
            expected = truth.get(p["line_index"], "-")
            mark = "OK " if p["question_id"] == expected else "XX "
            print(
                f"  {mark}line {p['line_index']:2d} → {p['question_id']} "
                f"(expected {expected}) conf {p['confidence']:.2f} margin {p['margin']:.2f}"
            )
        missed = [i for i in truth if i not in {p["line_index"] for p in r["proposals"]}]
        for i in missed:
            print(f'  MISS line {i:2d} → expected {truth[i]}: "{lines[i].text[:60]}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())

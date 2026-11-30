"""#2049 — the harder SYNTHETIC matcher fixture loads, its labels are coherent, and the bench's
pure scorers behave. No model, no GPU (the model routes run only from scripts/bench_matcher.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import bench_matcher as bm  # noqa: E402

from recruiter_copilot.models import Speaker  # noqa: E402
from recruiter_copilot.store import load_session  # noqa: E402

FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "matcher_hard" / "lines.json"


def test_fixture_loads_with_coherent_labels() -> None:
    bank, lines, labels = bm.load_fixture(FIXTURE)
    ids = {q.id for q in bank}
    assert len(lines) == len(labels) and all(ln.speaker is Speaker.INTERVIEWER for ln in lines)
    assert len({r["id"] for r in labels}) == len(labels)  # unique line ids
    pos = [r for r in labels if r["expect"]]
    neg = [r for r in labels if not r["expect"]]
    assert len(pos) >= 20 and len(neg) >= 30
    assert all(r["expect"] in ids and r["category"] in bm.POSITIVE for r in pos)
    assert all(r["expect"] is None and r["category"] in bm.NEGATIVE for r in neg)
    assert {r["lang"] for r in pos} == {"pl", "en"} == {r["lang"] for r in neg}
    assert {r["expect"] for r in pos} == ids  # every bank question has a positive line
    assert {r["category"] for r in labels} == set(bm.POSITIVE) | set(bm.NEGATIVE)
    assert all(r["text"].strip() for r in labels)
    assert [ln.t_start for ln in lines] == sorted(ln.t_start for ln in lines)


def test_fixture_bank_is_the_sample_session_bank() -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    sample = load_session(PROJECT_ROOT / "examples" / "sample_session")
    assert [(q["id"], q["text"]) for q in data["bank"]] == [
        (q.id, q.text) for q in sample.questions
    ]


def test_score_lines_counts_wrong_ids_and_categories() -> None:
    labels = [
        {"expect": "q1", "category": "paraphrase"},
        {"expect": "q2", "category": "partial"},
        {"expect": "q3", "category": "colloquial"},
        {"expect": None, "category": "near_miss"},
        {"expect": None, "category": "logistics"},
    ]
    s = bm.score_lines(["q1", "q1", None, "q4", None], labels)
    assert (s["tp"], s["fp"], s["fn"], s["wrong_id"]) == (1, 2, 2, 1)
    assert s["precision"] == 0.333 and s["recall"] == 0.333
    assert s["failures"] == {
        "false_alarm:near_miss": 1,
        "missed:colloquial": 1,
        "wrong_id:partial": 1,
    }


def test_percentile_is_nearest_rank() -> None:
    assert bm.pct([], 50) is None
    assert bm.pct([3.0, 1.0, 2.0], 50) == 2.0
    assert bm.pct([float(i) for i in range(1, 21)], 95) == 19.0
    assert bm.pct([5.0], 95) == 5.0


def test_lexical_route_on_the_fixture_is_deterministic() -> None:
    """The measured lexical baseline (2026-11-30, #2049): re-measure and update the results
    note if a matcher change moves it."""
    bank, lines, labels = bm.load_fixture(FIXTURE)
    r = bm.run_fixture_route("lexical", bank, lines, labels, 0.45, chat=None)
    assert (r["tp"], r["fp"], r["fn"]) == (15, 4, 6)
    assert r["model_calls"] == 0 and r["parse_failures"] == 0

"""#2066 save-answer friction: the live nudge, "Save all unsaved", and opt-in derived spans.

Offline only — TestClient + a stub chat that quotes the first candidate line it is shown; no model,
no mic, no network. Every session and line here is synthetic (D18/SI1).

- Nudge (UI help, D16): ``spans.save_nudge`` names the previously asked question with no saved
  span; a click saves it through the ordinary save path, so the D25 auto-close bounds it.
- Save all: ``POST /answers/save-unsaved`` = one ordinary save per asked-but-unsaved question;
  refused (409) when none is waiting.
- Derived spans (``DERIVE_UNSAVED_SPANS``, default off): the D25 bound, labelled ``derived`` with
  lower confidence; saved spans always win; off → the report is byte-identical (pinned below
  against the report the analyser wrote BEFORE #2066).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recruiter_copilot import ui_i18n
from recruiter_copilot.analysis import analyse, assign_answers
from recruiter_copilot.config import SettingsError, load_settings
from recruiter_copilot.models import (
    AnswerSpan,
    Candidate,
    Consent,
    Job,
    Languages,
    Profile,
    ProviderDisclosure,
    Question,
    QuestionState,
    Requirement,
    Session,
    Speaker,
    TranscriptLine,
)
from recruiter_copilot.report import build_report, render_html, render_markdown
from recruiter_copilot.server import Cockpit, create_app, session_state
from recruiter_copilot.spans import (
    derived_bounds,
    live_up_to,
    save_nudge,
    unsaved_asked,
)
from recruiter_copilot.store import load_session, save_session

IV, CA = Speaker.INTERVIEWER, Speaker.CANDIDATE
LINES = [
    TranscriptLine(10.0, 14.0, "Tell me about a data pipeline you built.", IV, "en"),
    TranscriptLine(
        15.0, 27.0, "I built a nightly ingestion job in Airflow that loaded orders.", CA, "en"
    ),
    TranscriptLine(30.0, 33.0, "Okay, the next topic.", IV, "en"),
    TranscriptLine(
        34.0, 47.0, "I write small fixture tables and compare outputs with dbt tests.", CA, "en"
    ),
    TranscriptLine(50.0, 53.0, "Thanks. And another one.", IV, "en"),
    TranscriptLine(
        54.0, 70.0, "Our payment queue stalled once; I rolled back and added an alert.", CA, "en"
    ),
    TranscriptLine(72.0, 75.0, "Great, that is all from me.", IV, "en"),
    TranscriptLine(76.0, 80.0, "Thank you for your time.", CA, "en"),
]

# sha256 of the md / html report for ``_session()`` analysed by ``EchoChat`` with the code as it
# was BEFORE #2066 (derivation did not exist). Derivation off must reproduce them byte for byte.
# Re-pinned for #2381: q4 is never asked, so the report now carries ONE extra line, the
# "⚠ Coverage incomplete" warning next to the fit score; with that line removed, both outputs
# hash to the pre-#2066 pins (dc605def… / 8596eee0…), checked when re-pinning.
PIN_MD = "dd8a54ebc6c4dcd7e06571be41ca8c66dcac6c957da5206fff7f3c4a43f41822"
PIN_HTML = "1f1a97b6c7bee5e9cef26cf4e0821c80b4f900244745964bcde27d6cd8f2116e"


def _session() -> Session:
    """q1 saved live; q2 + q3 asked, never saved (the 11-25 pattern); q4 never asked."""
    qs = [
        Question(
            "q1",
            {"en": "Tell me about a data pipeline you built."},
            requirement_ids=["r1"],
            state=QuestionState.ASKED,
            asked_at=10.0,
            answers=[AnswerSpan(10.0, 27.0, LINES[0:2], "2026-11-30T10:00:00+00:00")],
        ),
        Question(
            "q2",
            {"en": "How do you verify a SQL transformation?"},
            requirement_ids=["r2"],
            state=QuestionState.ASKED,
            asked_at=30.0,
        ),
        Question(
            "q3",
            {"en": "Describe a production incident you handled."},
            requirement_ids=["r3"],
            state=QuestionState.ANSWERED,
            asked_at=50.0,
        ),
        Question("q4", {"en": "What are your salary expectations?"}),
    ]
    return Session(
        id="synthetic-save-friction",
        created_at="2026-11-30T09:00:00+00:00",
        job=Job(
            "Data engineer",
            [
                Requirement("r1", "pipelines"),
                Requirement("r2", "testing"),
                Requirement("r3", "operations"),
            ],
        ),
        candidate=Candidate("Synthetic Candidate"),
        questions=qs,
        languages=Languages(primary="en"),
        consent=Consent(
            informed_by="i", informed_at="2026-11-30", method="verbal", candidate_agreed=True
        ),
    )


def _fresh(n: int = 4) -> Session:
    """``_session()`` with every question pending, unmarked and unsaved."""
    s = _session()
    for q in s.questions[:n]:
        q.state, q.asked_at, q.answers = QuestionState.PENDING, None, []
    return s


class _R:
    def __init__(self, text: str) -> None:
        self.text, self.truncated = text, False


class EchoChat:
    """Quotes the FIRST candidate line it is shown as evidence; nothing shown → nothing found."""

    name = model_name = "stub"
    RX = re.compile(r"^\[(\d+\.\d+)-(\d+\.\d+)\] candidate: (.+)$", re.M)

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, max_tokens=None):  # noqa: ARG002
        self.prompts.append(prompt)
        m = self.RX.search(prompt)
        if not m:
            return _R("{}")
        ev = {"quote": m.group(3), "t_start": float(m.group(1)), "t_end": float(m.group(2))}
        reply = {
            "summary": "s",
            "score": 4,
            "confidence": 0.8,
            "coverage": "met",
            "evidence": [ev],
            "contradictions": [],
        }
        return _R(json.dumps(reply))


@pytest.fixture
def settings(tmp_path: Path):
    return load_settings(env_file=tmp_path / "none", environ={})


def _render(session: Session, **kw) -> tuple[str, str]:
    result = analyse(session, LINES, EchoChat(), **kw)
    rep = build_report(
        session,
        result,
        load_settings(environ={}, env_file=Path("/nonexistent")),
        generated_at="2026-11-30T12:00:00+00:00",
    )
    rep.disclosure = ProviderDisclosure(Profile.LOCAL, "stub-stt", "stub-chat")
    return render_markdown(rep), render_html(rep)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ── the nudge: which question the chip names (pure, state-derived) ──────────────────────────


def _mark(s: Session, qid: str, at: float) -> None:
    q = s.question(qid)
    q.state, q.asked_at = QuestionState.ASKED, at


def test_nudge_appears_for_the_previous_unsaved_question_and_moves_on():
    s = _fresh()
    assert save_nudge(s) is None  # nothing asked
    _mark(s, "q1", 10.0)
    assert save_nudge(s) is None  # one asked question: nothing before it
    _mark(s, "q2", 30.0)
    assert save_nudge(s).id == "q1"  # q2 marked while q1 has no saved span
    _mark(s, "q3", 50.0)
    assert save_nudge(s).id == "q2"  # the chip moves to the new previous question
    assert [q.id for q in unsaved_asked(s)] == ["q1", "q2", "q3"]


def test_nudge_disappears_once_the_previous_question_is_saved_any_way():
    s = _fresh()
    _mark(s, "q1", 10.0)
    _mark(s, "q2", 30.0)
    s.question("q1").answers.append(AnswerSpan(10.0, 27.0, LINES[0:2], "x"))
    assert save_nudge(s) is None
    assert [q.id for q in unsaved_asked(s)] == ["q2"]


def test_nudge_ignores_same_instant_marks_and_skipped_questions():
    s = _fresh()
    _mark(s, "q1", 10.0)
    _mark(s, "q2", 10.0)
    assert save_nudge(s) is None  # D25 would not close between them
    s = _fresh()
    _mark(s, "q1", 10.0)
    _mark(s, "q2", 30.0)
    s.question("q1").state = QuestionState.SKIPPED  # skipped keeps a stale mark; not waiting
    assert save_nudge(s) is None
    assert [q.id for q in unsaved_asked(s)] == ["q2"]


def test_session_state_carries_the_nudge_and_the_unsaved_list(settings):
    s = _fresh()
    _mark(s, "q1", 10.0)
    _mark(s, "q2", 30.0)
    state = session_state(s, LINES, settings)
    assert state["save_nudge"] == {"question_id": "q1"}
    assert state["unsaved"] == ["q1", "q2"]
    assert session_state(_fresh(), LINES, settings)["save_nudge"] is None


def test_chip_click_saves_through_the_save_path_bounded_by_the_new_mark(settings):
    s = _fresh()
    app = create_app(settings, s)
    app.state.cockpit.transcript.extend(LINES)
    with TestClient(app) as client:
        client.post("/question/q1/state", json={"state": "asked", "at": 10.0})
        client.post("/question/q2/state", json={"state": "asked", "at": 30.0})
        assert client.get("/session").json()["save_nudge"] == {"question_id": "q1"}
        r = client.post("/question/q1/answer", json={})  # what the chip posts
        assert r.status_code == 200
        assert r.json()["saved"]["t_end"] == 27.0  # D25: closed before q2's asked-mark (30.0)
        assert client.get("/session").json()["save_nudge"] is None


# ── Save all unsaved ─────────────────────────────────────────────────────────────────────────


def test_save_all_saves_each_unsaved_question_with_the_d25_bound(settings, tmp_path: Path):
    s = _session()
    s.question("q4").state, s.question("q4").asked_at = QuestionState.SKIPPED, 72.0
    folder = tmp_path / "bundle"
    folder.mkdir()
    save_session(s, folder)
    app = create_app(settings, s, session_dir=folder)
    app.state.cockpit.transcript.extend(LINES)
    with TestClient(app) as client:
        with client.websocket_connect("/events") as ws:
            assert ws.receive_json()["type"] == "snapshot"
            r = client.post("/answers/save-unsaved")
            assert r.status_code == 200
            saved = {row["question_id"]: row for row in r.json()["saved"]}
            assert list(saved) == ["q2", "q3"]  # asked-mark order; q1 already saved; q4 skipped
            assert (saved["q2"]["t_start"], saved["q2"]["t_end"]) == (30.0, 47.0)
            # q3's next mark is the skipped q4's stale mark at 72.0 — the D25 rule is unchanged
            assert (saved["q3"]["t_start"], saved["q3"]["t_end"]) == (50.0, 70.0)
            snap = ws.receive_json()
            assert snap["unsaved"] == [] and snap["save_nudge"] is None
        again = client.post("/answers/save-unsaved", headers={ui_i18n.HEADER: "pl"})
        assert again.status_code == 409
        assert again.json()["error"] == "no asked question is waiting for a saved answer"
        assert again.json()["message"] == "żadne zadane pytanie nie czeka na zapisanie odpowiedzi"
    on_disk = load_session(folder)
    assert [len(on_disk.question(q).answers) for q in ("q1", "q2", "q3", "q4")] == [1, 1, 1, 0]


def test_save_all_is_refused_when_nothing_was_asked(settings):
    app = create_app(settings, _fresh())
    with TestClient(app) as client:
        r = client.post("/answers/save-unsaved")
        assert r.status_code == 409
        assert all(not q.answers for q in app.state.cockpit.session.questions)


def test_save_all_is_consent_gated(settings):
    s = _session()
    s.consent = Consent()
    assert TestClient(create_app(settings, s)).post("/answers/save-unsaved").status_code == 403


def test_save_all_matches_one_click_per_question(settings):
    a, b = Cockpit(_session(), settings), Cockpit(_session(), settings)
    a.transcript.extend(LINES)
    b.transcript.extend(LINES)
    batch = dict(a.save_unsaved())
    for qid in ("q2", "q3"):
        one = b.save_answer(qid)
        assert (batch[qid].t_start, batch[qid].t_end) == (one.t_start, one.t_end)
        assert batch[qid].lines == one.lines


def test_new_server_message_has_a_polish_form():
    assert ui_i18n.known("no asked question is waiting for a saved answer")


# ── derived spans: bounds = the D25 rule, saved spans win ───────────────────────────────────


def test_derived_bounds_are_what_a_save_click_after_the_call_would_pin(settings):
    s = _session()
    assert derived_bounds(s, "q2", LINES) == (30.0, live_up_to(s, "q2", LINES)) == (30.0, 34.0)
    assert derived_bounds(s, "q3", LINES) == (50.0, 80.0)  # no later mark → transcript end
    assert derived_bounds(s, "q4", LINES) is None  # never asked
    cockpit = Cockpit(_session(), settings)
    cockpit.transcript.extend(LINES)
    for qid in ("q2", "q3"):
        span = cockpit.save_answer(qid)
        derived: dict[str, tuple[float, float]] = {}
        assign_answers(_session(), LINES, derive_unsaved=True, derived=derived)
        assert derived[qid] == (span.t_start, span.t_end)


def test_saved_span_beats_derived(settings):
    s = _session()
    # q1 was saved with "Save up to…" past q2's mark: its lines are never given to q2
    s.question("q1").answers = [AnswerSpan(10.0, 47.0, LINES[0:4], "x")]
    derived: dict[str, tuple[float, float]] = {}
    answers = assign_answers(s, LINES, derive_unsaved=True, derived=derived)
    assert "q1" not in derived  # a saved question is never derived
    assert [ln.t_start for ln in answers["q1"]] == [15.0, 34.0]
    assert answers["q2"] == []  # its whole D25 window lies inside q1's saved span
    assert [ln.t_start for ln in answers["q3"]] == [54.0, 76.0]


def test_derivation_off_is_the_old_assignment():
    s = _session()
    derived: dict[str, tuple[float, float]] = {}
    assert assign_answers(s, LINES, derived=derived) == assign_answers(s, LINES)
    assert derived == {}
    assert set(assign_answers(s, LINES)) == {"q1"}  # q2/q3 not matched: no span at all


def test_derived_findings_are_labelled_with_lower_confidence():
    result = analyse(_session(), LINES, EchoChat(), derive_unsaved=True)
    by = {qa.question_id: qa for qa in result.analyses}
    assert not by["q1"].derived and by["q1"].confidence == 0.8  # saved: untouched
    assert by["q2"].derived and by["q2"].derived_span == [30.0, 47.0]
    assert by["q3"].derived and by["q3"].derived_span == [50.0, 80.0]
    assert by["q2"].confidence == by["q3"].confidence == 0.48  # 0.8 × 0.6 < saved
    assert not by["q4"].derived and by["q4"].not_evidenced
    lowered = analyse(
        _session(), LINES, EchoChat(), derive_unsaved=True, derived_confidence_factor=0.5
    )
    assert {qa.question_id: qa.confidence for qa in lowered.analyses}["q2"] == 0.4


def test_report_labels_derived_spans_md_and_html():
    md, html = _render(_session(), derive_unsaved=True)
    assert md.count("NOT EVIDENCED") == 1
    assert "### q2 — score 4/5 (confidence 0.48, derived span)" in md
    assert "_Answer span derived from the asked-mark, not saved live [30.00–47.00s]" in md
    assert "2 answer spans were derived from asked-marks, not saved live" in md
    assert "(confidence 0.80)" in md  # q1, saved: no label
    assert "Answer span derived from the asked-mark, not saved live [50.00–80.00s]" in html
    assert "(confidence 0.48, derived span)</h3>" in html


def test_derivation_off_report_is_byte_identical_to_before():
    md, html = _render(_session())
    assert (_sha(md), _sha(html)) == (PIN_MD, PIN_HTML)

    # #2381: the coverage line is the ONLY difference from the pre-#2066 output
    def strip(s: str) -> str:
        return "\n".join(ln for ln in s.split("\n") if "Coverage incomplete" not in ln)

    assert _sha(strip(md)) == "dc605def39b9d98cd36524bb83e629ac37b3eaf68f04092c1a85b8d421c5ee56"
    assert _sha(strip(html)) == "8596eee02e8a947f7e4f69d01b3afbfc943a0177d313bcdf807027e98ce3c38a"
    md2, html2 = _render(_session(), derive_unsaved=False)
    assert (md2, html2) == (md, html)
    assert "derived" not in md and "derived" not in html
    assert md.count("NOT EVIDENCED") == 3  # before: only the saved q1 is evidenced


# ── CFG: CLI > env > config > default (off) ─────────────────────────────────────────────────


def test_setting_defaults_off_and_follows_env_and_config(tmp_path: Path):
    assert load_settings(environ={}).derive_unsaved_spans is False
    assert load_settings(environ={"DERIVE_UNSAVED_SPANS": "on"}).derive_unsaved_spans is True
    env_file = tmp_path / ".env"
    env_file.write_text("DERIVE_UNSAVED_SPANS=1\n")
    assert load_settings(env_file=env_file, environ={}).derive_unsaved_spans is True
    s = load_settings(
        overrides={"derive_unsaved_spans": False},
        env_file=env_file,
        environ={"DERIVE_UNSAVED_SPANS": "1"},
    )
    assert s.derive_unsaved_spans is False  # the CLI wins
    assert load_settings(environ={}).derived_confidence_factor == 0.6
    for bad in ("0", "1", "1.5"):
        with pytest.raises(SettingsError):
            load_settings(environ={"DERIVED_CONFIDENCE_FACTOR": bad})


def test_cli_flag_reaches_analyse(tmp_path: Path, monkeypatch):
    from recruiter_copilot import analysis, llm
    from recruiter_copilot.cli import main
    from recruiter_copilot.pipeline import PipelineStats, save_transcript

    seen: list[tuple[bool, float]] = []
    real = analysis.analyse

    def spy(*a, **kw):
        seen.append((kw.get("derive_unsaved"), kw.get("derived_confidence_factor")))
        return real(*a, **kw)

    monkeypatch.setattr(analysis, "analyse", spy)
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: EchoChat())
    monkeypatch.delenv("DERIVE_UNSAVED_SPANS", raising=False)
    folder = tmp_path / "bundle"
    folder.mkdir()
    save_session(_session(), folder)
    save_transcript(folder, LINES, PipelineStats(lines=len(LINES)), [])
    env_file = str(tmp_path / "none")
    assert main(["analyse", str(folder), "--env-file", env_file], out=io.StringIO()) == 0
    out = io.StringIO()
    assert main(["analyse", str(folder), "--derive-unsaved", "--env-file", env_file], out=out) == 0
    assert "derive_unsaved=on" in out.getvalue()
    monkeypatch.setenv("DERIVE_UNSAVED_SPANS", "1")
    assert main(["analyse", str(folder), "--no-derive-unsaved", "--env-file", env_file]) == 0
    assert [d for d, _ in seen] == [False, True, False]
    assert {f for _, f in seen} == {0.6}
    reports = sorted(folder.glob("report_*.md"))
    assert reports  # written into the bundle (D18: purge reaches them)

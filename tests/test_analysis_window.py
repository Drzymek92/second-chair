"""#2381: the analyser default, the preflight refusal, the GPU-held warning, the coverage warning.

Synthetic only — no model, no GPU, no network: Ollama's ``/api/show`` and ``nvidia-smi`` are
replaced (the conftest stubs them for every test; these tests patch in what each case needs).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from recruiter_copilot import cli, llm
from recruiter_copilot.analysis import analyse
from recruiter_copilot.config import Settings
from recruiter_copilot.llm import (
    ANALYSIS_REFUSED_FILE,
    OLLAMA_UNBAKED_CONTEXT_TOKENS,
    PREFLIGHT_CHARS_PER_TOKEN,
    TRUNCATION_CONTEXT_MARGIN_TOKENS,
    PromptTooLong,
    analysis_context_window,
    estimate_prompt_tokens,
    fits_window,
)
from recruiter_copilot.llm import baked_context_tokens as real_baked_context_tokens
from recruiter_copilot.models import (
    Candidate,
    Consent,
    InterviewPlan,
    Job,
    PlanSection,
    Profile,
    Question,
    QuestionState,
    Session,
    Speaker,
    TranscriptLine,
)
from recruiter_copilot.report import build_report, coverage_gaps, coverage_warning, render_html

# ── estimate + fit line ─────────────────────────────────────────────────────────────────────


def test_estimate_over_counts_against_the_measured_ratio() -> None:
    """3.0 chars/token vs the measured ~3.4 (#2006): the estimate errs toward refusing."""
    assert PREFLIGHT_CHARS_PER_TOKEN < 3.4
    assert estimate_prompt_tokens(0) == 0
    assert estimate_prompt_tokens(3) == 1 and estimate_prompt_tokens(4) == 2
    assert estimate_prompt_tokens(22_000) == 7334  # a 12-01-sized prompt: fits 16k, not 4k


def test_fit_line_is_the_post_call_context_signal_line() -> None:
    line = 4096 - TRUNCATION_CONTEXT_MARGIN_TOKENS
    assert fits_window(line - 1, 4096) and not fits_window(line, 4096)
    assert fits_window(10**9, 0)  # 0 = no check


# ── the window the model really loads ───────────────────────────────────────────────────────


def test_baked_num_ctx_is_read_from_api_show(monkeypatch) -> None:
    sent: list[tuple[str, dict | None]] = []

    def fake(url, body=None, timeout=10.0):  # noqa: ARG001
        sent.append((url, body))
        return {"parameters": 'stop "<|im_end|>"\nnum_ctx                        16384\ntop_k 20'}

    monkeypatch.setattr(llm, "_ollama_json", fake)
    assert real_baked_context_tokens(Settings()) == (True, 16384)
    assert sent == [("http://localhost:11434/api/show", {"model": "qwen3-16k:14b"})]
    monkeypatch.setattr(
        llm, "_ollama_json", lambda url, body=None, timeout=10.0: {"parameters": ""}
    )
    assert real_baked_context_tokens(Settings()) == (True, None)

    def down(url, body=None, timeout=10.0):  # noqa: ARG001
        raise OSError("connection refused")

    monkeypatch.setattr(llm, "_ollama_json", down)
    assert real_baked_context_tokens(Settings()) == (False, None)


@pytest.mark.parametrize(
    ("setting", "probe", "window"),
    [
        (16384, (True, 16384), 16384),  # the default model as shipped
        (16384, (True, 8192), 8192),  # a smaller baked window caps the setting
        (8192, (True, 16384), 8192),  # a smaller setting stays the line
        (16384, (True, None), OLLAMA_UNBAKED_CONTEXT_TOKENS),  # stock qwen3:14b: loads at 4096
        (16384, (False, None), 16384),  # Ollama silent: the setting (the call will fail anyway)
        (0, (True, 16384), 0),  # check off
    ],
)
def test_analysis_window_never_exceeds_what_the_model_loads(
    monkeypatch, setting: int, probe: tuple, window: int
) -> None:
    monkeypatch.setattr(llm, "baked_context_tokens", lambda settings, timeout=5.0: probe)
    got, source = analysis_context_window(Settings(ollama_context_tokens=setting))
    assert got == window and source


def test_api_profile_has_no_preflight_window(monkeypatch) -> None:
    monkeypatch.setattr(llm, "baked_context_tokens", lambda *a, **k: pytest.fail("no probe"))
    assert analysis_context_window(Settings(profile=Profile.API, openai_api_key="k"))[0] == 0


# ── the preflight refusal (analysis) ────────────────────────────────────────────────────────


class CountingChat:
    model_name = "stub"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt, system=None, max_tokens=None):  # noqa: ARG002
        self.calls += 1
        return type("R", (), {"text": "{}", "truncated": False})()


def _session(cv_chars: int = 200) -> Session:
    qs = [
        Question("q1", {"en": "Tell me about your last project."}, state=QuestionState.ASKED),
        Question("q2", {"en": "How do you test a data pipeline?"}, state=QuestionState.ASKED),
        Question("q3", {"en": "Which ticketing tool did you use?"}),
    ]
    qs[0].asked_at, qs[1].asked_at = 0.0, 20.0
    return Session(
        id="synthetic",
        created_at="2026-12-01T00:00:00Z",
        job=Job(title="Analyst"),
        candidate=Candidate(display_name="Synthetic", cv="Synthetic CV line. " * (cv_chars // 19)),
        questions=qs,
        consent=Consent("Interviewer", "2026-12-01T00:00:00Z", "verbal", True),
    )


LINES = [
    TranscriptLine(0.0, 4.0, "Tell me about your last project.", Speaker.INTERVIEWER, "en"),
    TranscriptLine(5.0, 15.0, "I built a reporting pipeline.", Speaker.CANDIDATE, "en"),
    TranscriptLine(20.0, 24.0, "How do you test a data pipeline?", Speaker.INTERVIEWER, "en"),
    TranscriptLine(25.0, 35.0, "With fixtures and row counts.", Speaker.CANDIDATE, "en"),
]


def test_an_oversized_prompt_is_refused_before_any_model_call() -> None:
    chat = CountingChat()
    with pytest.raises(PromptTooLong) as err:
        analyse(_session(cv_chars=20_000), LINES, chat, context_window=4096, model_name="m:4k")
    assert chat.calls == 0
    e = err.value
    assert e.window == 4096 and e.model == "m:4k" and set(e.oversized) == {"q1", "q2", "q3"}
    assert all(n > 4096 for n in e.oversized.values())
    assert "refused before any model call" in str(e) and "OLLAMA_CONTEXT_TOKENS" in str(e)
    record = e.as_record()
    assert record["window"] == 4096 and record["questions"] == ["q1", "q2", "q3"]
    assert "Synthetic CV" not in json.dumps(record)  # ids and sizes only


def test_the_same_bundle_runs_in_a_16k_window_and_without_a_window() -> None:
    for window in (16384, 0):
        chat = CountingChat()
        result = analyse(_session(cv_chars=20_000), LINES, chat, context_window=window)
        assert chat.calls == 3 and len(result.analyses) == 3


# ── the CLI: exit code, message, the record the workspace UI reads ─────────────────────────


def _bundle(tmp_path: Path, cv_chars: int) -> Path:
    from recruiter_copilot.models import save_json
    from recruiter_copilot.pipeline import PipelineStats, save_transcript

    folder = tmp_path / "bundle"
    folder.mkdir()
    save_json(_session(cv_chars), folder / "session.json")
    save_transcript(folder, LINES, PipelineStats(lines=len(LINES)), [])
    return folder


def test_cli_refusal_exits_non_zero_and_leaves_a_record(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    chat = CountingChat()
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: chat)
    monkeypatch.setattr(llm, "baked_context_tokens", lambda settings, timeout=5.0: (True, None))
    folder = _bundle(tmp_path, cv_chars=20_000)
    out = io.StringIO()
    rc = cli.main(["analyse", str(folder), "--env-file", str(tmp_path / "none")], out=out)
    assert rc == 1 and chat.calls == 0
    assert "error: analysis refused before any model call" in capsys.readouterr().err
    assert "tokens (qwen3-16k:14b has no num_ctx baked in" in out.getvalue()
    record = json.loads((folder / ANALYSIS_REFUSED_FILE).read_text(encoding="utf-8"))
    assert record["window"] == OLLAMA_UNBAKED_CONTEXT_TOKENS and record["need"] > 4096
    assert record["questions"] == ["q1", "q2", "q3"] and record["at"]
    assert not list(folder.glob("report_*"))
    # the same bundle at the default 16k window: a report, and the stale refusal is gone
    monkeypatch.setattr(llm, "baked_context_tokens", lambda settings, timeout=5.0: (True, 16384))
    assert cli.main(["analyse", str(folder), "--env-file", str(tmp_path / "none")]) == 0
    assert not (folder / ANALYSIS_REFUSED_FILE).exists()
    assert len(list(folder.glob("report_*.md"))) == 1


# ── the analysis fallback matcher scores against the whole bank (12-01: q5 re-ask → q7) ─────


def test_a_polite_reask_of_a_saved_question_is_not_given_to_another_question() -> None:
    from recruiter_copilot.analysis import assign_answers
    from recruiter_copilot.matcher import propose_all
    from recruiter_copilot.models import AnswerSpan

    q1 = Question("q1", {"pl": "Opisz projekt migracji danych do chmury."})
    q2 = Question("q2", {"pl": "Jak testujesz projekt?"})
    lines = [
        TranscriptLine(0.0, 3.0, "Opisz projekt migracji danych do chmury.", Speaker.INTERVIEWER),
        TranscriptLine(4.0, 9.0, "Przenieśliśmy hurtownię w pół roku.", Speaker.CANDIDATE),
        TranscriptLine(
            10.0, 13.0, "Proszę opisać projekt migracji danych do chmury", Speaker.INTERVIEWER
        ),
        TranscriptLine(14.0, 19.0, "Najpierw inwentaryzacja tabel.", Speaker.CANDIDATE),
    ]
    q1.state = q2.state = QuestionState.ASKED
    q1.answers = [AnswerSpan(t_start=0.0, t_end=9.0, lines=[])]
    session = _session()
    session.questions = [q1, q2]
    # the trap: an index of the unsaved question ALONE proposes q2 for the q1 re-ask
    alone = Question("q2", dict(q2.text))
    assert [p.question_id for p in propose_all(lines[2:], [alone])] == ["q2"]
    answers = assign_answers(session, lines)
    assert "q2" not in answers  # against the whole bank the re-ask is q1's, which is closed
    assert [ln.t_start for ln in answers["q1"]] == [4.0]


# ── the GPU-held warning ────────────────────────────────────────────────────────────────────


def test_a_live_cockpit_holding_gpu_memory_is_warned_about(tmp_path: Path) -> None:
    import os

    from recruiter_copilot import session_lock

    folder = _bundle(tmp_path, cv_chars=200)
    settings = Settings(workspace_dir=tmp_path / "ws", sessions_dir=tmp_path / "sessions")
    session_lock.acquire(folder)
    try:
        held = cli.gpu_holding_cockpits(settings, folder, gpu={os.getpid(): 2250})
        assert held == [{"pid": os.getpid(), "folder": str(folder), "gpu_mib": 2250}]
        line = cli.gpu_holder_warning(held[0])
        assert line.startswith("!! warning: a cockpit") and "2250 MiB" in line
        assert cli.gpu_holding_cockpits(settings, folder, gpu={}) == []  # Whisper never loaded
        unknown = cli.gpu_holding_cockpits(settings, folder, gpu=None)
        assert unknown[0]["gpu_mib"] is None and "unknown" in cli.gpu_holder_warning(unknown[0])
    finally:
        session_lock.release(folder)
    assert cli.gpu_holding_cockpits(settings, folder, gpu={os.getpid(): 2250}) == []


def test_analyse_prints_the_gpu_warning(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(llm, "build_chat_provider", lambda settings: CountingChat())
    holder = {"pid": 4242, "folder": "/x", "gpu_mib": 2250}
    monkeypatch.setattr(cli, "gpu_holding_cockpits", lambda settings, folder: [holder])
    folder = _bundle(tmp_path, cv_chars=200)
    out = io.StringIO()
    assert cli.main(["analyse", str(folder), "--env-file", str(tmp_path / "none")], out=out) == 0
    assert "!! warning: a cockpit (serve PID 4242" in out.getvalue()


# ── the coverage warning next to the fit score ──────────────────────────────────────────────


def test_coverage_gaps_follow_the_plan_when_it_names_questions() -> None:
    s = _session()
    assert coverage_gaps(s) == ["q3"]
    s.plan = InterviewPlan([PlanSection("experience", 10, ["q1", "q2"])], 10)
    assert coverage_gaps(s) == [] and coverage_warning(s) == ""
    s.plan = InterviewPlan([PlanSection("intro", 2, []), PlanSection("x", 8, ["q2", "q3"])], 10)
    s.questions[2].state = QuestionState.SKIPPED
    assert coverage_gaps(s) == ["q3"]
    assert coverage_warning(s).startswith("⚠ Coverage incomplete: 1 of 2 planned questions")


def test_report_shows_the_coverage_warning_next_to_the_score() -> None:
    from recruiter_copilot.report import render_markdown

    s = _session()
    result = analyse(s, LINES, CountingChat())
    rep = build_report(s, result, Settings(), generated_at="2026-12-01T00:00:00+00:00")
    md = render_markdown(rep)
    score_at = md.index("Weighted requirement score")
    warn_at = md.index("⚠ Coverage incomplete: 1 of 3 planned questions")
    assert 0 < warn_at - score_at < 80  # the very next line
    assert '<p class="warn">⚠ Coverage incomplete' in render_html(rep)
    assert result.fit.summary == ""  # the analysis result itself is not mutated
    for q in s.questions:
        q.state = QuestionState.ASKED
    clean = render_markdown(build_report(s, result, Settings(), generated_at="x"))
    assert "Coverage incomplete" not in clean

"""#2063 short-segment fixes — every one opt-in, default OFF, decode unchanged when off.

Covers: settings precedence + validation, default-off identity, per-role context prompt (never the
other role's text), short-segment merge (latency bound), sticky / rescore language decisions on
synthetic votes, and per-role model selection. No model, no GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recruiter_copilot.audio import Segment, ShortSegmentMerger
from recruiter_copilot.config import Settings, SettingsError, load_settings
from recruiter_copilot.live import RoleStream
from recruiter_copilot.models import Languages, Speaker
from recruiter_copilot.stt import (
    DecodedSegment,
    LanguagePolicy,
    LocalWhisperProvider,
    context_tail,
    merge_prompts,
    transcribe_segments,
    unsure_language_plan,
)

SR = 16000
BILINGUAL = LanguagePolicy.from_languages(Languages("pl", "en"))

NEW_DEFAULTS = {
    "stt_context_prompt": False,
    "stt_context_max_chars": 100,
    "stt_context_max_seconds": 10.0,
    "stt_model_interviewer": "",
    "stt_model_candidate": "",
    "stt_language_unsure_mode": "off",
    "stt_language_unsure_seconds": 6.0,
    "stt_language_unsure_prob": 0.9,
    "stt_language_sticky_override_prob": 0.98,
    "segment_merge_short_seconds": 0.0,
    "segment_merge_max_gap_seconds": 1.5,
    "segment_merge_max_wait_seconds": 8.0,
}


class ScriptedWhisper:
    """WhisperModel stand-in: records every transcribe kwargs; text from a queue (or a label)."""

    def __init__(
        self,
        label: str = "m",
        texts: list[str] | None = None,
        detect: tuple[str, float] = ("pl", 0.99),
        logprob: dict[str, float] | None = None,
    ) -> None:
        self.label = label
        self.texts = list(texts or [])
        self.detect = detect
        self.logprob = logprob or {}
        self.kwargs: list[dict] = []

    def transcribe(self, audio, **kwargs):  # noqa: ARG002
        self.kwargs.append(kwargs)
        lang = kwargs["language"]
        text = self.texts.pop(0) if self.texts else f"{self.label} {lang} words"
        piece = type(
            "S",
            (),
            {"start": 0.0, "end": 1.0, "text": text, "avg_logprob": self.logprob.get(lang, -0.3)},
        )
        return iter([piece()]), None

    def detect_language(self, audio):  # noqa: ARG002
        return (*self.detect, None)


def _audio(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), np.float32)


def _segment(speaker: Speaker, start: float, seconds: float, index: int = 1) -> Segment:
    n = int(SR * seconds)
    return Segment(index, start, start + seconds, b"\x01\x00" * n, seconds, speaker=speaker)


# ── settings ───────────────────────────────────────────────────────────────────────────────


def test_every_new_setting_defaults_off(tmp_path: Path) -> None:
    s = load_settings(environ={}, env_file=tmp_path / "none")
    for name, value in NEW_DEFAULTS.items():
        assert getattr(s, name) == value, name
    assert not LocalWhisperProvider(s, model=ScriptedWhisper()).uses_role_state()
    assert ShortSegmentMerger.from_settings(s) is None


def test_precedence_cli_over_env_over_config_over_default(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "STT_LANGUAGE_UNSURE_MODE=sticky\nSEGMENT_MERGE_SHORT_SECONDS=4\n"
        "STT_CONTEXT_PROMPT=1\nSTT_MODEL_CANDIDATE=large-v3\n",
        encoding="utf-8",
    )
    s = load_settings(environ={}, env_file=env_file)  # config
    assert s.stt_language_unsure_mode == "sticky" and s.segment_merge_short_seconds == 4.0
    assert s.stt_context_prompt is True and s.stt_model_candidate == "large-v3"
    env = {"STT_LANGUAGE_UNSURE_MODE": "rescore", "SEGMENT_MERGE_SHORT_SECONDS": "5"}
    s = load_settings(environ=env, env_file=env_file)  # env beats config
    assert s.stt_language_unsure_mode == "rescore" and s.segment_merge_short_seconds == 5.0
    s = load_settings(
        overrides={"stt_language_unsure_mode": "off", "segment_merge_short_seconds": 0},
        environ=env,
        env_file=env_file,
    )  # CLI beats env
    assert s.stt_language_unsure_mode == "off" and s.segment_merge_short_seconds == 0.0


@pytest.mark.parametrize(
    "env",
    [
        {"STT_LANGUAGE_UNSURE_MODE": "maybe"},
        {"STT_LANGUAGE_UNSURE_PROB": "1.5"},
        {"STT_LANGUAGE_STICKY_OVERRIDE_PROB": "-0.1"},
        {"SEGMENT_MERGE_SHORT_SECONDS": "-1"},
        {"STT_CONTEXT_MAX_CHARS": "-5"},
    ],
)
def test_bad_values_are_refused(env: dict[str, str], tmp_path: Path) -> None:
    with pytest.raises(SettingsError):
        load_settings(environ=env, env_file=tmp_path / "none")


# ── default off: the decode path is untouched ─────────────────────────────────────────────


def test_default_off_never_calls_decode_role_and_sends_no_prompt() -> None:
    model = ScriptedWhisper()
    provider = LocalWhisperProvider(Settings(), model=model)

    def boom(*_a, **_k):
        raise AssertionError("decode_role must not run with every #2063 setting off")

    provider.decode_role = boom  # type: ignore[method-assign]
    segs = [_segment(Speaker.INTERVIEWER, 0.0, 3.0), _segment(Speaker.CANDIDATE, 4.0, 3.0, 2)]
    lines, _ = transcribe_segments(segs, provider, BILINGUAL)
    assert len(lines) == 2
    assert all("initial_prompt" not in kw for kw in model.kwargs)
    assert "=" not in provider.name, "no per-role model suffix by default"


def test_decode_role_with_everything_off_is_decode() -> None:
    a, b = ScriptedWhisper(), ScriptedWhisper()
    pa, pb = LocalWhisperProvider(Settings(), model=a), LocalWhisperProvider(Settings(), model=b)
    for _ in range(2):
        ra = pa.decode(_audio(3.0), BILINGUAL)
        rb = pb.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
        assert (ra.text, ra.language, ra.decode_passes) == (rb.text, rb.language, rb.decode_passes)
    assert a.kwargs == b.kwargs and pb.turns == {}


def test_role_stream_without_merge_has_no_merger() -> None:
    stream = RoleStream(Speaker.INTERVIEWER, Settings(), vad=AlwaysVad())
    assert stream.merger is None


# ── context prompt (1a) ────────────────────────────────────────────────────────────────────


def test_context_tail_cuts_at_a_word_boundary_and_caps() -> None:
    assert context_tail("one two three", 100) == "one two three"
    assert context_tail("alpha beta gamma", 9) == "gamma"  # "eta gamma" would split a word
    assert context_tail("alpha beta gamma", 10) == "beta gamma"
    assert len(context_tail("word " * 80, 60)) <= 60
    assert context_tail("", 50) == "" and context_tail("abc", 0) == ""
    assert context_tail("supercalifragilistic", 5) == ""


def test_merge_prompts_puts_the_bias_seeds_first() -> None:
    assert merge_prompts("seed.", "previous words") == "seed. previous words"
    assert merge_prompts(None, "previous") == "previous"
    assert merge_prompts("seed.", "") == "seed." and merge_prompts(None, None) is None


def test_context_prompt_never_contains_the_other_roles_text() -> None:
    model = ScriptedWhisper(
        texts=["INTERVIEWER-ONLY question", "CANDIDATE-ONLY answer", "x", "y", "z"]
    )
    provider = LocalWhisperProvider(Settings(stt_context_prompt=True), model=model)
    segs = [
        _segment(Speaker.INTERVIEWER, 0.0, 3.0, 1),
        _segment(Speaker.CANDIDATE, 4.0, 3.0, 2),
        _segment(Speaker.CANDIDATE, 8.0, 3.0, 3),
        _segment(Speaker.INTERVIEWER, 12.0, 3.0, 4),
        _segment(Speaker.UNKNOWN, 16.0, 3.0, 5),
    ]
    transcribe_segments(segs, provider, BILINGUAL)
    prompts = [kw.get("initial_prompt") for kw in model.kwargs]
    assert prompts[0] is None, "a role's first segment has no previous line"
    assert prompts[1] is None, "the candidate's first segment must not see the interviewer"
    assert prompts[2] == "CANDIDATE-ONLY answer"
    assert prompts[3] == "INTERVIEWER-ONLY question"
    assert prompts[4] is None, "an unattributed segment gets no context"
    for p in prompts[1:3]:
        assert p is None or "INTERVIEWER" not in p
    assert "CANDIDATE" not in (prompts[3] or "")


def test_context_follows_the_bias_seeds_and_only_same_language_and_short() -> None:
    model = ScriptedWhisper(texts=["poprzednie zdanie", "a", "b"])
    s = Settings(stt_context_prompt=True, stt_context_max_seconds=5.0)
    provider = LocalWhisperProvider(s, model=model, bias_prompts={"pl": "SEED.", "en": "EN-SEED."})
    provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
    provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
    assert model.kwargs[1]["initial_prompt"] == "SEED. poprzednie zdanie"
    provider.decode_role(_audio(6.0), BILINGUAL, Speaker.CANDIDATE)  # >= max_seconds: no context
    assert model.kwargs[2]["initial_prompt"] == "SEED."
    provider.turns["candidate"].language = "en"  # previous line in the other language
    provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
    assert model.kwargs[3]["initial_prompt"] == "SEED."


# ── short-segment merge (1b) ──────────────────────────────────────────────────────────────


class AlwaysVad:
    def is_speech(self, frame: bytes, rate: int) -> bool:  # noqa: ARG002
        return True


def _pcm(pattern: list[tuple[str, float]]) -> bytes:
    out = []
    for kind, seconds in pattern:
        n = int(SR * seconds)
        if kind == "tone":
            t = np.arange(n) / SR
            out.append((0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16))
        else:
            out.append(np.zeros(n, np.int16))
    return np.concatenate(out).tobytes()


def _run(settings: Settings, pattern: list[tuple[str, float]]) -> tuple[list[Segment], RoleStream]:
    stream = RoleStream(Speaker.CANDIDATE, settings, vad=AlwaysVad())
    raw, chunk = _pcm(pattern), 3200
    segs: list[Segment] = []
    for i in range(0, len(raw), chunk):
        segs.extend(stream.push(raw[i : i + chunk]))
    segs.extend(stream.flush())
    return segs, stream


SHORT_THEN_LONG = [
    ("silence", 2.0),
    ("tone", 1.5),
    ("silence", 2.8),
    ("tone", 4.0),
    ("silence", 2.0),
]


def test_merge_joins_a_short_segment_to_the_same_roles_next() -> None:
    off, _ = _run(Settings(), SHORT_THEN_LONG)
    on, stream = _run(Settings(segment_merge_short_seconds=6.0), SHORT_THEN_LONG)
    assert len(off) == 2 and off[0].duration < 6.0
    assert len(on) == 1
    merged = on[0]
    assert merged.start == off[0].start and merged.end == off[1].end
    assert len(merged.pcm) // 2 == pytest.approx((merged.end - merged.start) * SR, abs=SR * 0.05)
    assert merged.speaker is Speaker.CANDIDATE
    assert merged.speech_seconds == pytest.approx(off[0].speech_seconds + off[1].speech_seconds)
    assert stream.merger is not None and len(stream.merger.waits) == 1


def test_merge_latency_is_bounded_by_max_wait() -> None:
    pattern = [("silence", 2.0), ("tone", 1.5), ("silence", 2.8), ("tone", 25.0), ("silence", 2)]
    s = Settings(segment_merge_short_seconds=6.0, segment_merge_max_wait_seconds=3.0)
    on, stream = _run(s, pattern)
    assert len(on) == 2, "the held segment is released alone once the wait bound is reached"
    assert stream.merger is not None
    assert max(w for _, w in stream.merger.waits) <= 3.0 + 1e-9


def test_merge_releases_at_once_when_no_speech_resumes() -> None:
    pattern = [("silence", 2.0), ("tone", 1.5), ("silence", 8.0)]
    on, stream = _run(Settings(segment_merge_short_seconds=6.0), pattern)
    assert len(on) == 1 and stream.merger is not None
    assert stream.merger.waits[0][1] == pytest.approx(1.5, abs=0.05)  # = the max gap


def test_merger_unit_gap_length_and_wait_rules() -> None:
    m = ShortSegmentMerger(5.0, 1.5, 8.0, 30.0, SR)
    a = _segment(Speaker.CANDIDATE, 0.0, 3.0)
    assert m.offer(a, 3.0) == [] and m.held is a
    far = _segment(Speaker.CANDIDATE, 6.0, 6.0, 2)  # gap 3.0 > 1.5, and not short itself
    out = m.offer(far, 12.0)
    assert [s.start for s in out] == [0.0, 6.0]
    m2 = ShortSegmentMerger(5.0, 1.5, 8.0, 10.0, SR)
    m2.offer(a, 3.0)
    long_next = _segment(Speaker.CANDIDATE, 3.5, 9.0, 2)  # joined span 12.5 s > max 10 s
    assert [s.start for s in m2.offer(long_next, 12.5)] == [0.0, 3.5]
    m3 = ShortSegmentMerger(5.0, 1.5, 2.0, 30.0, SR)
    m3.offer(a, 3.0)
    assert m3.tick(4.0, in_speech=True) == []
    assert [s.start for s in m3.tick(5.0, in_speech=True)] == [0.0]  # waited 2.0 = bound
    assert m3.waits == [(0.0, 2.0)]


# ── sticky / rescore language (2) ─────────────────────────────────────────────────────────


def _plan(mode: str, vote: tuple[str, float], seconds: float, last: str = "") -> tuple[str, str]:
    decided = vote[0] if vote[0] in BILINGUAL.candidates and vote[1] >= 0.7 else "pl"
    return unsure_language_plan(
        mode=mode,
        vote_language=vote[0],
        vote_probability=vote[1],
        decided_language=decided,
        seconds=seconds,
        last_language=last,
        policy=BILINGUAL,
        unsure_seconds=6.0,
        unsure_prob=0.9,
        override_prob=0.98,
    )


@pytest.mark.parametrize(
    ("mode", "vote", "seconds", "last", "expected"),
    [
        ("off", ("en", 0.95), 3.0, "pl", ("off", "en")),  # off: today's decision
        ("sticky", ("en", 0.95), 3.0, "pl", ("off", "pl")),  # short + below override → keep pl
        ("sticky", ("en", 0.99), 3.0, "pl", ("off", "en")),  # override vote wins
        ("sticky", ("pl", 0.50), 15.0, "en", ("off", "en")),  # unsure vote → role's last (en)
        ("sticky", ("pl", 0.50), 15.0, "", ("off", "pl")),  # no history → primary
        ("sticky", ("en", 0.95), 12.0, "pl", ("off", "en")),  # sure (long + >= 0.9) → untouched
        ("sticky", ("de", 0.99), 3.0, "en", ("off", "en")),  # non-session vote → role's last
        ("rescore", ("en", 0.95), 3.0, "pl", ("rescore", "en")),  # short → decode both
        ("rescore", ("pl", 0.95), 12.0, "pl", ("off", "pl")),  # sure → single decode
    ],
)
def test_unsure_language_decisions_on_synthetic_votes(mode, vote, seconds, last, expected) -> None:
    assert _plan(mode, vote, seconds, last) == expected


def test_unsure_mode_is_inert_for_a_monolingual_session() -> None:
    mono = LanguagePolicy.from_languages(Languages("pl"))
    out = unsure_language_plan(
        mode="rescore",
        vote_language="en",
        vote_probability=0.3,
        decided_language="pl",
        seconds=2.0,
        last_language="",
        policy=mono,
        unsure_seconds=6.0,
        unsure_prob=0.9,
        override_prob=0.98,
    )
    assert out == ("off", "pl")


def test_rescore_decodes_both_languages_and_keeps_the_better_score() -> None:
    model = ScriptedWhisper(detect=("pl", 0.8), logprob={"pl": -0.9, "en": -0.2})
    provider = LocalWhisperProvider(Settings(stt_language_unsure_mode="rescore"), model=model)
    out = provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
    assert [kw["language"] for kw in model.kwargs] == ["pl", "en"]
    assert out.language == "en" and out.decode_passes == 2


def test_sticky_keeps_the_roles_previous_language_per_role() -> None:
    model = ScriptedWhisper(detect=("en", 0.99))
    provider = LocalWhisperProvider(Settings(stt_language_unsure_mode="sticky"), model=model)
    assert provider.decode_role(_audio(3.0), BILINGUAL, Speaker.INTERVIEWER).language == "en"
    model.detect = ("pl", 0.93)  # short + below the 0.98 override
    assert provider.decode_role(_audio(3.0), BILINGUAL, Speaker.INTERVIEWER).language == "en"
    # the candidate has no history of its own: it does not inherit the interviewer's en
    assert provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE).language == "pl"


# ── model per role (3) ────────────────────────────────────────────────────────────────────


def test_per_role_model_selection() -> None:
    main, big = ScriptedWhisper("main"), ScriptedWhisper("big")
    s = Settings(stt_model_candidate="large-v3")
    provider = LocalWhisperProvider(s, model=main, models={"large-v3": big})
    assert provider.role_models() == {"candidate": "large-v3"}
    assert provider.name.endswith(" candidate=large-v3")
    cand = provider.decode_role(_audio(3.0), BILINGUAL, Speaker.CANDIDATE)
    intv = provider.decode_role(_audio(3.0), BILINGUAL, Speaker.INTERVIEWER)
    assert cand.text.startswith("big") and intv.text.startswith("main")
    assert len(big.kwargs) == 1 and len(main.kwargs) == 1
    assert provider.model is main, "outside a role decode the main model is active"


def test_a_role_model_equal_to_stt_model_is_no_override() -> None:
    s = Settings(stt_model_candidate=Settings().stt_model)
    provider = LocalWhisperProvider(s, model=ScriptedWhisper())
    assert provider.role_models() == {} and not provider.uses_role_state()


def test_eval_replay_config_parsing_and_identity_check() -> None:
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_live_stt as ev  # noqa: PLC0415

    assert ev.parse_replay_config("off:") == ("off", {})
    assert ev.parse_replay_config("ctx:stt_context_prompt=1, stt_context_max_seconds=0") == (
        "ctx",
        {"stt_context_prompt": "1", "stt_context_max_seconds": "0"},
    )
    with pytest.raises(SystemExit):
        ev.parse_replay_config(":x=1")
    with pytest.raises(SystemExit):
        ev.parse_replay_config("bad:novalue")
    row = {"start": 0.0, "end": 4.0, "text": "a", "passes": 1}
    same = [{"B": [row], "B_var": {"off": [dict(row, decode_s=0.5, added_latency_s=0.0)]}}]
    stats = ev.variant_stats(same, "off")
    assert stats["identical_to_B"] and stats["decode_seconds"] == 0.5
    changed = [{"B": [row], "B_var": {"v": [dict(row, text="b", added_latency_s=1.2)]}}]
    stats = ev.variant_stats(changed, "v")
    assert not stats["identical_to_B"] and stats["segments_held"] == 1


def test_eval_seeds_by_default_and_no_seed_opts_out() -> None:
    """#2048 F7: the replay variants are seeded (7) unless --no-seed; the help says so."""
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_live_stt as ev  # noqa: PLC0415

    base = ["--stereo-wav", "x.wav", "--transcript", "t.json", "--out-dir", "o"]
    assert ev.build_parser().parse_args(base).seed == 7 == ev.DEFAULT_SEED
    assert ev.build_parser().parse_args([*base, "--no-seed"]).seed is None
    assert ev.build_parser().parse_args([*base, "--seed", "3"]).seed == 3
    with pytest.raises(SystemExit):
        ev.build_parser().parse_args([*base, "--seed", "3", "--no-seed"])
    text = "".join(ev.build_parser().format_help().split())  # argparse wraps at hyphens
    assert "--no-seed" in text and "default7:seededunless--no-seed" in text


def test_api_provider_path_ignores_role_state() -> None:
    class Plain:
        name = "plain"

        def decode(self, audio, policy):
            return DecodedSegment("t", policy.primary, 1.0, 0.0, len(audio) / SR)

    lines, _ = transcribe_segments([_segment(Speaker.CANDIDATE, 0.0, 2.0)], Plain(), BILINGUAL)
    assert [ln.text for ln in lines] == ["t"]

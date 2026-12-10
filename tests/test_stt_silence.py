"""#2379: Whisper silence hallucinations on the candidate channel — all synthetic segments.

A candidate piece is dropped from the transcript only when its text is a listed silence phrase
AND its audio looks silent (no-speech head, RMS under the floor, or little Silero speech). What is
dropped stays in the raw record (``DecodedSegment.dropped``, ``transcript.json`` →
``dropped_silence``, one INFO log record).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from recruiter_copilot.audio import Segment
from recruiter_copilot.config import Settings
from recruiter_copilot.models import Languages, Speaker
from recruiter_copilot.pipeline import PipelineStats, dropped_records, save_transcript
from recruiter_copilot.stt import (
    SILENCE_MAX_RMS,
    SILENCE_MAX_SPEECH_FRACTION,
    SILENCE_NO_SPEECH_PROB,
    SILENCE_PHRASES,
    DecodedPiece,
    DecodedSegment,
    LanguagePolicy,
    LocalWhisperProvider,
    drop_silence_hallucinations,
    is_silence_hallucination,
    looks_silent,
    silence_phrase,
    transcribe_segments,
)

SR = 16000
POLICY = LanguagePolicy.from_languages(Languages("pl"))


def _piece(text: str, **kw) -> DecodedPiece:
    base = {"start": 0.0, "end": 2.0, "language": "pl", "rms": 0.05, "no_speech_prob": 0.0}
    base.update(kw)
    return DecodedPiece(text=text, **base)  # type: ignore[arg-type]


def _result(*pieces: DecodedPiece) -> DecodedSegment:
    text = " ".join(p.text for p in pieces)
    return DecodedSegment(text, "pl", 0.99, 0.01, 2.0, pieces=tuple(pieces))


# ── the phrase list ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "Dzięki za oglądanie!",
        "dzięki za oglądanie",
        "KONIEC",
        "Koniec.",
        "Wszystkie prawa zastrzeżone.",
        "Dziękuję za uwagę.",
        "Thanks for watching!",
        "Dzięki za oglądanie! Dzięki za oglądanie!",
    ],
)
def test_listed_phrases_match_case_and_punctuation_blind(text: str) -> None:
    assert silence_phrase(text)


@pytest.mark.parametrize(
    "text",
    [
        "Dziękuję.",  # a real courtesy word — deliberately NOT on the list
        "Thank you.",
        "Dzięki za oglądanie mojego portfolio na GitHubie",
        "To był koniec projektu",
        "",
    ],
)
def test_real_speech_and_partial_phrases_do_not_match(text: str) -> None:
    assert not silence_phrase(text)


def test_the_list_holds_pl_and_en_phrases() -> None:
    assert any("oglądanie" in p for p in SILENCE_PHRASES)
    assert any("watching" in p for p in SILENCE_PHRASES)


# ── the audio side of the gate ──────────────────────────────────────────────────────────────


def test_each_silence_signal_fires_on_its_own() -> None:
    assert looks_silent(_piece("x", no_speech_prob=SILENCE_NO_SPEECH_PROB))
    assert looks_silent(_piece("x", rms=SILENCE_MAX_RMS / 2))
    assert looks_silent(_piece("x", speech_fraction=SILENCE_MAX_SPEECH_FRACTION - 0.01))


def test_speech_level_audio_with_vad_speech_is_not_silent() -> None:
    assert not looks_silent(_piece("x", rms=0.05, speech_fraction=0.9))
    assert not looks_silent(_piece("x", rms=0.05))  # speech share not measured → no signal


def test_both_halves_of_the_gate_are_required() -> None:
    assert is_silence_hallucination(_piece("KONIEC", rms=0.0))
    assert not is_silence_hallucination(_piece("KONIEC", rms=0.05, speech_fraction=0.9))
    assert not is_silence_hallucination(_piece("Pracowałem z S3.", rms=0.0))


# ── dropping from a decoded segment ─────────────────────────────────────────────────────────


def test_drop_removes_only_the_hallucinated_piece_and_records_it() -> None:
    real = _piece("Pracowałem przy tym projekcie dwa lata.", end=3.0, rms=0.06)
    fake = _piece("Dzięki za oglądanie!", start=3.0, end=5.0, rms=0.001)
    out = drop_silence_hallucinations(_result(real, fake))
    assert out.text == "Pracowałem przy tym projekcie dwa lata."
    assert out.pieces == (real,)
    assert out.dropped == (fake,)


def test_a_listed_phrase_over_speech_is_kept() -> None:
    spoken = _piece("Dziękuję za uwagę.", rms=0.06, speech_fraction=0.95)
    out = drop_silence_hallucinations(_result(spoken))
    assert out.text == "Dziękuję za uwagę." and out.dropped == ()


def test_a_result_without_pieces_is_unchanged() -> None:
    api = DecodedSegment("KONIEC", "pl", 0.0, 0.01, 2.0)
    assert drop_silence_hallucinations(api) is api


# ── transcribe_segments: candidate channel only, raw record on the call clock ──────────────


class _ScriptedProvider:
    """Returns pre-built results in order (what a decode of each segment produced)."""

    name = "scripted"

    def __init__(self, results: list[DecodedSegment]) -> None:
        self.results = list(results)

    def decode(self, audio, policy):  # noqa: ARG002
        return self.results.pop(0)


def _seg(i: int, start: float, speaker: Speaker) -> Segment:
    pcm = np.zeros(int(2 * SR), dtype=np.int16).tobytes()
    return Segment(i, start, start + 2.0, pcm, 2.0, speaker)


def test_candidate_hallucination_is_dropped_interviewer_line_is_not(caplog) -> None:
    fake = _piece("KONIEC", rms=0.0005)
    provider = _ScriptedProvider([_result(fake), _result(fake)])
    segments = [_seg(0, 100.0, Speaker.CANDIDATE), _seg(1, 200.0, Speaker.INTERVIEWER)]
    with caplog.at_level(logging.INFO, logger="recruiter_copilot.stt"):
        lines, decoded = transcribe_segments(segments, provider, POLICY)
    assert [ln.speaker for ln in lines] == [Speaker.INTERVIEWER]
    assert decoded[0].text == "" and len(decoded[0].dropped) == 1
    rec = decoded[0].dropped[0].as_record()
    assert rec["t_start"] == 100.0 and rec["t_end"] == 102.0 and rec["text"] == "KONIEC"
    assert decoded[1].dropped == ()
    assert any("dropped a candidate silence phrase" in r.message for r in caplog.records)


def test_unknown_speaker_mono_is_not_filtered() -> None:
    provider = _ScriptedProvider([_result(_piece("KONIEC", rms=0.0))])
    lines, _ = transcribe_segments([_seg(0, 0.0, Speaker.UNKNOWN)], provider, POLICY)
    assert len(lines) == 1


# ── the local provider carries the scores and measures the audio ───────────────────────────


class _PieceWhisper:
    def __init__(self, pieces: list[dict]) -> None:
        self.pieces = pieces

    def transcribe(self, audio, **kwargs):  # noqa: ARG002
        return iter([type("S", (), p)() for p in self.pieces]), None

    def detect_language(self, audio):  # noqa: ARG002
        return "pl", 0.99, None


def test_decode_carries_no_speech_prob_and_piece_rms() -> None:
    audio = np.concatenate([np.full(SR, 0.1, np.float32), np.zeros(SR, np.float32)])
    model = _PieceWhisper(
        [
            {"start": 0.0, "end": 1.0, "text": "Tak.", "avg_logprob": -0.2, "no_speech_prob": 0.1},
            {
                "start": 1.0,
                "end": 2.0,
                "text": "KONIEC",
                "avg_logprob": -0.9,
                "no_speech_prob": 0.7,
            },
        ]
    )
    provider = LocalWhisperProvider(Settings(), model=model)
    out = provider.decode(audio, POLICY)
    loud, quiet = out.pieces
    assert loud.no_speech_prob == pytest.approx(0.1) and loud.rms == pytest.approx(0.1, abs=1e-3)
    assert quiet.no_speech_prob == pytest.approx(0.7) and quiet.rms == 0.0
    # already silent by the cheap checks → the VAD share is never measured
    assert quiet.speech_fraction is None


def test_vad_share_is_measured_only_for_a_listed_phrase_over_loud_audio(monkeypatch) -> None:
    audio = np.full(2 * SR, 0.05, np.float32)
    model = _PieceWhisper(
        [
            {"start": 0.0, "end": 1.0, "text": "Pracowałem z S3.", "avg_logprob": -0.2},
            {"start": 1.0, "end": 2.0, "text": "Dzięki za oglądanie!", "avg_logprob": -0.9},
        ]
    )
    provider = LocalWhisperProvider(Settings(), model=model)
    calls: list[int] = []

    def fake_share(chunk: np.ndarray) -> float:
        calls.append(chunk.size)
        return 0.1

    monkeypatch.setattr(provider, "speech_fraction", fake_share)
    out = provider.decode(audio, POLICY)
    assert calls == [SR]
    assert out.pieces[0].speech_fraction is None and out.pieces[1].speech_fraction == 0.1
    pcm = (audio * 32767).astype(np.int16).tobytes()
    lines, decoded = transcribe_segments(
        [Segment(0, 10.0, 12.0, pcm, 2.0, Speaker.CANDIDATE)],
        type("P", (), {"name": "p", "decode": lambda self, a, p: out})(),
        POLICY,
    )
    assert [ln.text for ln in lines] == ["Pracowałem z S3."]
    assert decoded[0].dropped[0].start == pytest.approx(11.0)


def test_speech_fraction_of_digital_silence_is_zero() -> None:
    pytest.importorskip("faster_whisper")
    provider = LocalWhisperProvider(Settings(), model=_PieceWhisper([]))
    assert provider.speech_fraction(np.zeros(SR, np.float32)) == 0.0
    assert provider.speech_fraction(np.zeros(0, np.float32)) == 0.0


# ── the raw record in transcript.json ───────────────────────────────────────────────────────


def test_save_transcript_keeps_the_dropped_record_and_carries_it_forward(tmp_path: Path) -> None:
    decoded = [
        DecodedSegment(
            "", "pl", 0.9, 0.01, 2.0, dropped=(_piece("KONIEC", start=5.0, end=7.0, rms=0.0),)
        )
    ]
    rows = dropped_records(decoded)
    assert rows == [
        {
            "speaker": "candidate",
            "t_start": 5.0,
            "t_end": 7.0,
            "text": "KONIEC",
            "lang": "pl",
            "no_speech_prob": 0.0,
            "rms": 0.0,
            "speech_fraction": None,
        }
    ]
    save_transcript(tmp_path, [], PipelineStats(silence_dropped=1), [], dropped=rows)
    payload = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert payload["dropped_silence"] == rows and payload["stats"]["silence_dropped"] == 1
    # a later write without a record (the live re-persist) never erases it
    save_transcript(tmp_path, [], PipelineStats(), [])
    again = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert again["dropped_silence"] == rows
    assert "KONIEC" not in (tmp_path / "transcript.txt").read_text(encoding="utf-8")


def test_nothing_dropped_writes_no_key(tmp_path: Path) -> None:
    save_transcript(tmp_path, [], PipelineStats(), [], dropped=[])
    payload = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert "dropped_silence" not in payload

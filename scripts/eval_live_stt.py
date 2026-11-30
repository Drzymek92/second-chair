"""Measure live STT quality against the audio it was made from (#2000) — numbers only.

Three transcripts of the same audio, to separate causes:

  A  live      the saved ``transcript.json`` lines, as the cockpit produced them.
  B  replayed  the kept audio pushed through TODAY's live path in-process: the same ``RoleStream``
               (``FrameAccumulator`` + ``ChannelGate`` + ``VadSegmenter``) fed 100 ms chunks the
               way the browser sends them, then ``transcribe_segments`` → ``LocalWhisperProvider``
               (language vote, code-switch split, beam) — the code ``ws:/audio`` runs, minus the
               socket and the asyncio queue. Settings come from ``load_settings`` (env honoured,
               like ``serve``). Shows whether A is reproducible and what segmentation does.
  C  offline   each role's whole file with the strongest local setting (default ``large-v3``,
               beam 5, word timestamps, ``condition_on_previous_text`` off): Silero VAD regions
               merged into <= 25 s chunks, each decoded independently, once in the session
               language the model rates best for that chunk ("C", the reference) and once forced
               to the primary language ("C_forced"). Better-but-not-ground-truth: the reference
               for WER/CER, coverage and crosstalk; each C segment >= 1 s gets its own language
               vote. (A plain whole-file decode was measured on the synthetic fixture to skip
               whole turns — 35 of 127 candidate words — and to translate the English turn, so
               it is not used.)

Paths come from arguments; nothing about any recording lives in this file.

    # a bundle kept with KEEP_AUDIO=1 (mono ``<role>_<UTC stamp>.wav`` per role per capture)
    python -m commons.coordination.gpu run --vram 6000 --label "stt eval" -- \\
        python scripts/eval_live_stt.py --audio-dir <bundle>/audio \\
            --transcript <bundle>/transcript.json --session <bundle>/session.json --out-dir <dir>

    # the synthetic fixture (stereo: left interviewer, right candidate)
    python scripts/eval_live_stt.py --stereo-wav tests/fixtures/mock_interview.wav \\
        --transcript tests/fixtures/stt/transcript.json --languages pl,en --out-dir <dir>

#2063 settings variants: ``--replay-config NAME:field=value,...`` (repeatable) replays B again with
those ``Settings`` fields overridden (``NAME:`` = all defaults — the default-off check: its
``variants.<NAME>.identical_to_B`` must be true against a cache whose B came from the old code).
Each variant row also records decode seconds and the latency a short-segment merge added; a
per-role model it names is loaded beside the main one (process VRAM in ``_meta``).

Writes ``<out-dir>/decode_cache.json`` (B + C decodes WITH text — private, delete it when done) and
``<out-dir>/metrics.json`` (counts, rates, seconds, language codes, rule names — no text), and
prints the metrics summary (no text). ``--reuse-cache`` recomputes metrics without a GPU.

Rules (all per transcript line / segment; a segment is "garbled" when ANY rule fires):

  numeric      >= 60 % of its tokens are digits or number words (pl/en), at least 1 token
  repeated     a token run >= 3, an n-gram (n = 2..4) repeated >= 3 times in a row, or zlib
               compression ratio > 2.4 on >= 40 chars (Whisper's own loop heuristic)
  very_short   < 0.6 words per second on a line >= 3 s (normal speech is ~2-3 words/s)
  low_logprob  duration-weighted avg_logprob < -1.0                    (B and C only)
  no_speech    max no_speech_prob of its decoded pieces > 0.6           (B and C only; the live
               path decodes with vad_filter on, where faster-whisper may report 0.0 throughout)

Diagnostics beside the rules: a scored line is "under-transcribed" when it has < 50 % of C's words
(C >= 4) and "over-transcribed" when > 2x (and >= 4); WER is also split by line length.

Alignment: A lives on the session's live clock, B and C on each capture's own sample clock. The
capture offset per role is the one (nominal from the file stamps, searched +-3 s at 10 ms) that
puts the most C word midpoints inside A lines; when B's segment starts match A's exactly the
offset is refined from those (the live clock IS offset + sample position).

WER/CER: tokens = lowercase NFC letter/digit runs (diacritics kept, so "2" vs "dwa" counts as an
error); CER on the space-joined tokens. "aligned" = each line vs the C words whose midpoint falls
in that line (reference words in overlapping lines count twice); "global" = all of a role's text
vs all of its C words (so dropped speech and crosstalk count too).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import sys
import time
import unicodedata
import wave
import zlib
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

ROLES = ("interviewer", "candidate")
SAMPLE_RATE = 16000
CHUNK_MS = 100  # browser-like websocket message size
STAMP_RE = re.compile(r"^(interviewer|candidate)_(\d{8}T\d{6}Z)(?:-\d+)?\.wav$")

# rule thresholds (documented in the module docstring)
NUMERIC_SHARE = 0.6
REPEAT_RUN = 3
COMPRESSION_MAX = 2.4
COMPRESSION_MIN_CHARS = 40
SHORT_WPS = 0.6
SHORT_MIN_SECONDS = 3.0
LOW_LOGPROB = -1.0
NO_SPEECH = 0.6
# coverage / crosstalk
DROP_STRETCH_GAP = 1.0  # dropped words closer than this merge into one stretch
DROP_STRETCH_MIN = 2.0  # a stretch this long is listed (seconds only)
WORD_CUT_MARGIN = 0.15  # a C word straddling a line edge by more than this on both sides
ECHO_SHARE = 0.6  # share of a segment's tokens also said by the other role in the same window
ECHO_MIN_TOKENS = 4
ECHO_WINDOW = 1.0
REF_CHUNK_MAX = 25.0  # C: an independent decode chunk is at most this long (one Whisper window)
REF_CHUNK_GAP = 1.5  # C: speech regions closer than this share a chunk
ENVELOPE_FRAME = 0.02
ENVELOPE_MAX_LAG = 0.5

_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_DIGITS = re.compile(r"^\d+(?:[.,]\d+)?$")
NUMBER_WORDS = frozenset("""
    zero jeden jedna jedno jednego dwa dwie dwóch dwoma trzy trzech cztery czterech pięć pięciu
    sześć sześciu siedem siedmiu osiem ośmiu dziewięć dziewięciu dziesięć dziesięciu jedenaście
    dwanaście trzynaście czternaście piętnaście szesnaście siedemnaście osiemnaście dziewiętnaście
    dwadzieścia dwudziestu trzydzieści czterdzieści pięćdziesiąt sześćdziesiąt siedemdziesiąt
    osiemdziesiąt dziewięćdziesiąt sto stu dwieście trzysta czterysta pięćset sześćset siedemset
    osiemset dziewięćset tysiąc tysiące tysięcy milion miliony milionów procent
    one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
    sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety
    hundred thousand million percent
    """.split())


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ── text primitives (pure) ────────────────────────────────────────────────────────────────


def tokens(text: str) -> list[str]:
    """Lowercase NFC letter/digit runs — the unit WER is counted in."""
    return [t.lower() for t in _TOKEN.findall(unicodedata.normalize("NFC", text or ""))]


def char_seq(toks: Sequence[str]) -> list[str]:
    return list(" ".join(toks))


def edit_distance(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> int:
    """Levenshtein distance; rows vectorised (insertions via a running minimum)."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    vocab: dict[Hashable, int] = {}
    r = [vocab.setdefault(t, len(vocab)) for t in ref]
    h = np.array([vocab.setdefault(t, len(vocab)) for t in hyp], dtype=np.int64)
    n = len(h)
    idx = np.arange(n + 1, dtype=np.int64)
    prev = idx.copy()
    cur = np.empty(n + 1, dtype=np.int64)
    for i, tok in enumerate(r, start=1):
        cur[0] = i
        np.minimum(prev[:-1] + (h != tok), prev[1:] + 1, out=cur[1:])
        prev = np.minimum.accumulate(cur - idx) + idx
    return int(prev[-1])


def rate(errors: int, ref_len: int) -> float | None:
    return round(errors / ref_len, 4) if ref_len else None


def is_numeric(tok: str) -> bool:
    return bool(_DIGITS.match(tok)) or tok in NUMBER_WORDS


def max_repeat_run(toks: Sequence[str]) -> int:
    """Longest run of one n-gram (n = 1..4) repeated back to back, in repetitions."""
    best = 1 if toks else 0
    for n in range(1, 5):
        for start in range(n):
            run, prev = 1, None
            for i in range(start, len(toks) - n + 1, n):
                gram = tuple(toks[i : i + n])
                run = run + 1 if gram == prev else 1
                prev = gram
                best = max(best, run)
    return best


def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def garbled_rules(
    text: str,
    duration: float,
    avg_logprob: float | None = None,
    no_speech: float | None = None,
) -> list[str]:
    """Which garbled-segment rules fire for one line (names only)."""
    toks = tokens(text)
    hits: list[str] = []
    if toks and sum(is_numeric(t) for t in toks) / len(toks) >= NUMERIC_SHARE:
        hits.append("numeric")
    if max_repeat_run(toks) >= REPEAT_RUN or (
        len(text) >= COMPRESSION_MIN_CHARS and compression_ratio(text) > COMPRESSION_MAX
    ):
        hits.append("repeated")
    if duration >= SHORT_MIN_SECONDS and len(toks) / duration < SHORT_WPS:
        hits.append("very_short")
    if avg_logprob is not None and avg_logprob < LOW_LOGPROB:
        hits.append("low_logprob")
    if no_speech is not None and no_speech > NO_SPEECH:
        hits.append("no_speech")
    return hits


def distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0}

    def q(p: float) -> float:
        return round(vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))], 2)

    return {
        "n": len(vals),
        "min": round(vals[0], 2),
        "p10": q(0.10),
        "median": q(0.50),
        "p90": q(0.90),
        "max": round(vals[-1], 2),
        "mean": round(statistics.fmean(vals), 2),
    }


# ── inputs ────────────────────────────────────────────────────────────────────────────────


def read_wav_int16(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise SystemExit(f"{path}: need 16-bit PCM")
        rate_, ch = wf.getframerate(), wf.getnchannels()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, ch)
    return rate_, data


def load_captures(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Each capture: ``{name, nominal_offset, pcm: {role: int16 mono}}``."""
    if args.stereo_wav:
        rate_, data = read_wav_int16(args.stereo_wav)
        if rate_ != SAMPLE_RATE or data.shape[1] != 2:
            raise SystemExit(f"{args.stereo_wav}: need 16 kHz stereo")
        left, right = data[:, 0].copy(), data[:, 1].copy()
        return [{"name": "stereo", "nominal_offset": 0.0, "pcm": {ROLES[0]: left, ROLES[1]: right}}]
    groups: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(args.audio_dir.iterdir()):
        m = STAMP_RE.match(path.name)
        if not m:
            continue
        rate_, data = read_wav_int16(path)
        if rate_ != SAMPLE_RATE or data.shape[1] != 1:
            raise SystemExit(f"{path.name}: need 16 kHz mono")
        groups.setdefault(m.group(2), {})[m.group(1)] = data[:, 0].copy()
    if not groups:
        raise SystemExit(f"no <role>_<stamp>.wav files in {args.audio_dir}")
    stamps = sorted(groups)

    def parse(s: str) -> datetime:
        return datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)

    t0 = parse(stamps[0])
    return [
        {
            "name": f"capture{i + 1}",
            "nominal_offset": (parse(s) - t0).total_seconds(),
            "pcm": groups[s],
        }
        for i, s in enumerate(stamps)
    ]


def load_live_lines(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = data["lines"] if isinstance(data, dict) else data
    stats = data.get("stats", {}) if isinstance(data, dict) else {}
    out = [
        {
            "role": ln.get("speaker", "unknown"),
            "start": float(ln["t_start"]),
            "end": float(ln["t_end"]),
            "lang": ln.get("lang", ""),
            "text": ln.get("text", ""),
        }
        for ln in lines
    ]
    return out, stats


def load_session_meta(path: Path | None, languages: str | None) -> dict[str, Any]:
    primary, secondary, spans = "pl", None, []
    if path is not None:
        sess = json.loads(path.read_text(encoding="utf-8"))
        langs = sess.get("languages") or {}
        primary, secondary = langs.get("primary", primary), langs.get("secondary")
        for q in sess.get("questions", []):
            for ans in q.get("answers", []):
                spans.append(
                    {"id": q.get("id"), "start": float(ans["t_start"]), "end": float(ans["t_end"])}
                )
    if languages:
        parts = [p.strip() for p in languages.split(",") if p.strip()]
        primary, secondary = parts[0], (parts[1] if len(parts) > 1 else None)
    candidates = tuple(dict.fromkeys([primary, *([secondary] if secondary else [])]))
    return {"primary": primary, "candidates": candidates, "answer_spans": spans}


# ── decoding (GPU) ────────────────────────────────────────────────────────────────────────


class RecordingModel:
    """Wraps a WhisperModel: same calls, but keeps each transcribe's per-piece scores."""

    def __init__(self, model: object) -> None:
        self._model = model
        self.calls: list[list[dict[str, float]]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        segs, info = self._model.transcribe(audio, **kwargs)  # type: ignore[attr-defined]
        segs = list(segs)
        self.calls.append(
            [
                {
                    "start": float(s.start),
                    "end": float(s.end),
                    "avg_logprob": float(s.avg_logprob),
                    "no_speech_prob": float(s.no_speech_prob),
                    "compression_ratio": float(s.compression_ratio),
                }
                for s in segs
            ]
        )
        return iter(segs), info

    def detect_language(self, *args: Any, **kwargs: Any) -> Any:
        return self._model.detect_language(*args, **kwargs)  # type: ignore[attr-defined]


def to_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0


def parse_replay_config(spec: str) -> tuple[str, dict[str, str]]:
    """``NAME:field=value,field=value`` → ``(NAME, {field: value})`` (``NAME:`` = all defaults).

    Fields are ``Settings`` field names; values are coerced by ``load_settings`` like env values."""
    name, _, rest = spec.partition(":")
    name = name.strip()
    if not name:
        raise SystemExit(f"--replay-config {spec!r}: needs NAME:field=value,...")
    overrides: dict[str, str] = {}
    for item in filter(None, (p.strip() for p in rest.split(","))):
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--replay-config {spec!r}: {item!r} is not field=value")
        overrides[key.strip()] = value.strip()
    return name, overrides


def process_vram_mib() -> int | None:
    """This process's GPU memory per nvidia-smi (None when unavailable) — resident models + cache."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    total = 0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == str(os.getpid()) and parts[1].isdigit():
            total += int(parts[1])
    return total or None


def replay_live(
    captures: list[dict[str, Any]],
    meta: dict[str, Any],
    device: str,
    model_name: str | None,
    settings_overrides: dict[str, str] | None = None,
    seed: int | None = None,
) -> dict:
    """B: today's live path, in-process, per capture and role (capture-relative seconds).

    ``model_name`` swaps ONLY the STT model (segmentation, gate and decode policy unchanged) —
    the control that separates "the model" from "the segmenter". ``settings_overrides`` (field →
    value, #2063) replays the live path with those settings instead (``--replay-config``); a
    per-role model it names is loaded beside the main one and recorded the same way."""
    from faster_whisper import WhisperModel  # noqa: PLC0415

    from recruiter_copilot.config import load_settings  # noqa: PLC0415
    from recruiter_copilot.live import RoleStream  # noqa: PLC0415
    from recruiter_copilot.models import Speaker  # noqa: PLC0415
    from recruiter_copilot.stt import (  # noqa: PLC0415
        LanguagePolicy,
        LocalWhisperProvider,
        transcribe_segments,
    )

    overrides: dict[str, Any] = {}
    if device != "auto":
        overrides["stt_device"] = device
    if model_name:
        overrides["stt_model"] = model_name
    overrides.update(settings_overrides or {})
    settings = load_settings(overrides or None)
    policy = LanguagePolicy(primary=meta["primary"], candidates=meta["candidates"])
    t0 = time.perf_counter()

    def load(name: str) -> RecordingModel:
        return RecordingModel(
            WhisperModel(
                name,
                device=settings.resolved_stt_device(),
                compute_type=settings.resolved_stt_compute_type(),
            )
        )

    model = load(settings.stt_model)
    probe = LocalWhisperProvider(settings)
    extra = {name: load(name) for name in sorted(set(probe.role_models().values()))}
    provider = LocalWhisperProvider(settings, model=model, models=dict(extra))
    recorders = [model, *extra.values()]
    vram_loaded = process_vram_mib()
    log(f"B: {provider.name} loaded in {time.perf_counter() - t0:.1f}s")
    if seed is not None:  # temperature-fallback sampling is the only run-to-run variance
        import ctranslate2  # noqa: PLC0415

        ctranslate2.set_random_seed(seed)
    chunk = int(settings.sample_rate * CHUNK_MS / 1000) * 2
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cap in captures:
        out[cap["name"]] = {}
        for role, pcm in cap["pcm"].items():
            stream = RoleStream(Speaker(role), settings, offset=0.0)
            raw = pcm.tobytes()
            segments = []
            for i in range(0, len(raw), chunk):
                segments.extend(stream.push(raw[i : i + chunk]))
            segments.extend(stream.flush())
            waits = dict(stream.merger.waits) if stream.merger is not None else {}
            rows = []
            t1 = time.perf_counter()
            for seg in segments:
                for rec in recorders:
                    rec.calls.clear()
                _lines, decoded = transcribe_segments([seg], provider, policy)
                d = decoded[0]
                pieces = [p for rec in recorders for call in rec.calls for p in call]
                row = {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "continued": seg.continued,
                    "speech_seconds": round(seg.speech_seconds, 2),
                    "lang": d.language,
                    "lang_prob": round(float(d.language_probability), 3),
                    "code_switch": bool(d.code_switch),
                    "passes": d.decode_passes,
                    "avg_logprob": round(float(d.avg_logprob), 3),
                    "no_speech_max": round(
                        max((p["no_speech_prob"] for p in pieces), default=0.0), 3
                    ),
                    "compression_max": round(
                        max((p["compression_ratio"] for p in pieces), default=0.0), 3
                    ),
                    "text": d.text,
                }
                if settings_overrides is not None:  # #2063 variants: cost + added latency
                    row["decode_s"] = round(float(d.latency_seconds), 3)
                    row["added_latency_s"] = waits.get(seg.start, 0.0)
                rows.append(row)
            out[cap["name"]][role] = rows
            log(
                f"B: {cap['name']}/{role}: {len(segments)} segment(s), "
                f"{sum(1 for r in rows if not r['text'])} empty, {time.perf_counter() - t1:.1f}s"
            )
    keys = [
        "stt_model",
        "stt_beam_size",
        "stt_detect_language",
        "stt_language_min_prob",
        "stt_codeswitch_mode",
        "stt_codeswitch_scan",
        "stt_bias_prompt",
        "vad_aggressiveness",
        "vad_speech_rms_mult",
        "vad_speech_min_rms",
        "segment_silence_seconds",
        "segment_min_seconds",
        "segment_max_seconds",
        "segment_max_silence_seconds",
        "segment_preroll_seconds",
        "segment_carryover_seconds",
        "segment_min_speech_seconds",
    ]
    if settings_overrides is not None:
        keys += [k for k in sorted(settings_overrides) if k not in keys]
    out["_meta"] = {  # type: ignore[assignment]
        "provider": provider.name,
        "settings": {k: getattr(settings, k) for k in keys},
    }
    if settings_overrides is not None:
        out["_meta"]["vram_mib_loaded"] = vram_loaded  # type: ignore[index]
        out["_meta"]["vram_mib_after"] = process_vram_mib()  # type: ignore[index]
    del provider, model, extra, recorders
    gc.collect()
    return out


def decode_reference(
    captures: list[dict[str, Any]],
    meta: dict[str, Any],
    model_name: str,
    device: str,
    beam: int,
    condition: bool,
    forced: bool = True,
) -> dict:
    """C: each role's file in independent VAD chunks — session-language auto, + forced primary."""
    from faster_whisper import WhisperModel  # noqa: PLC0415

    dev = device if device != "auto" else "cuda"
    t0 = time.perf_counter()
    model = WhisperModel(
        model_name, device=dev, compute_type="float16" if dev == "cuda" else "int8"
    )
    log(f"C: {model_name} [{dev}] loaded in {time.perf_counter() - t0:.1f}s")
    modes = ("auto", "primary") if forced else ("auto",)
    out: dict[str, Any] = {
        "_meta": {
            "model": model_name,
            "beam_size": beam,
            "device": dev,
            "chunking": f"Silero VAD (faster-whisper), regions merged to <= {REF_CHUNK_MAX:.0f} s "
            f"across gaps <= {REF_CHUNK_GAP} s, each chunk decoded independently",
            "word_timestamps": True,
            "condition_on_previous_text": condition,
            "modes": ["auto (best session language per chunk)", f"forced {meta['primary']}"][
                : len(modes)
            ],
        }
    }
    for mode in modes:
        out[mode] = {}
    for cap in captures:
        for mode in modes:
            out[mode][cap["name"]] = {}
        for role, pcm in cap["pcm"].items():
            audio = to_float(pcm)
            chunks = reference_chunks(audio)
            for mode in modes:
                t1 = time.perf_counter()
                rows = []
                for c0, c1 in chunks:
                    clip = audio[int(c0 * SAMPLE_RATE) : int(c1 * SAMPLE_RATE)]
                    language = meta["primary"]
                    if mode == "auto":
                        language = segment_language(model, audio, c0, c1, meta["candidates"])[0]
                        language = language or meta["primary"]
                    segs, _info = model.transcribe(
                        clip,
                        language=language,
                        beam_size=beam,
                        vad_filter=False,
                        word_timestamps=True,
                        condition_on_previous_text=condition,
                    )
                    for s in segs:
                        row = {
                            "start": round(float(s.start) + c0, 3),
                            "end": round(float(s.end) + c0, 3),
                            "avg_logprob": round(float(s.avg_logprob), 3),
                            "no_speech_prob": round(float(s.no_speech_prob), 3),
                            "compression_ratio": round(float(s.compression_ratio), 3),
                            "chunk_lang": language,
                            "text": s.text.strip(),
                            "words": [
                                [round(float(w.start) + c0, 3), round(float(w.end) + c0, 3), w.word]
                                for w in (s.words or [])
                            ],
                        }
                        if mode == "auto":
                            row["lang"], row["lang_prob"] = segment_language(
                                model, audio, row["start"], row["end"], meta["candidates"]
                            )
                        rows.append(row)
                out[mode][cap["name"]][role] = rows
                log(
                    f"C/{mode}: {cap['name']}/{role}: {len(chunks)} chunk(s), {len(rows)} "
                    f"segment(s), {time.perf_counter() - t1:.1f}s"
                )
    del model
    gc.collect()
    return out


def reference_chunks(audio: np.ndarray) -> list[tuple[float, float]]:
    """Silero speech regions merged into independent decode chunks (seconds)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

    opts = VadOptions(
        min_silence_duration_ms=500, speech_pad_ms=200, max_speech_duration_s=REF_CHUNK_MAX
    )
    chunks: list[list[float]] = []
    for ts in get_speech_timestamps(audio, opts):
        s, e = ts["start"] / SAMPLE_RATE, ts["end"] / SAMPLE_RATE
        if chunks and s - chunks[-1][1] <= REF_CHUNK_GAP and e - chunks[-1][0] <= REF_CHUNK_MAX:
            chunks[-1][1] = e
        else:
            if chunks:
                s = max(s, chunks[-1][1])
            chunks.append([s, e])
    return [(round(a, 3), round(b, 3)) for a, b in chunks if b - a > 0.2]


def segment_language(
    model: Any, audio: np.ndarray, start: float, end: float, candidates: Sequence[str]
) -> tuple[str | None, float]:
    """The session candidate the model rates highest for one C segment (None when < 1 s)."""
    if end - start < 1.0:
        return None, 0.0
    clip = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
    try:
        _lang, _prob, probs = model.detect_language(clip)
    except Exception:  # noqa: BLE001 — a probe failure only loses one tag
        return None, 0.0
    best = max(((lg, p) for lg, p in probs if lg in candidates), key=lambda x: x[1], default=None)
    return (best[0], round(float(best[1]), 3)) if best else (None, 0.0)


# ── alignment ─────────────────────────────────────────────────────────────────────────────


def words_of(segments: list[dict[str, Any]]) -> list[tuple[float, float, list[str]]]:
    """C words as ``(start, end, tokens)`` — a word can normalise to 0 or 2 tokens."""
    return [(w[0], w[1], tokens(w[2])) for s in segments for w in s["words"]]


def coverage_mask(intervals: Iterable[tuple[float, float]], horizon: float) -> np.ndarray:
    mask = np.zeros(int(horizon * 100) + 2, dtype=bool)
    for a, b in intervals:
        mask[max(0, int(a * 100)) : max(0, int(b * 100)) + 1] = True
    return mask


def estimate_offset(
    a_lines: list[dict[str, Any]],
    words: list[tuple[float, float, list[str]]],
    nominal: float,
    search: float = 3.0,
) -> tuple[float, float]:
    """Capture offset on the live clock maximising C word midpoints inside A lines."""
    if not a_lines or not words:
        return nominal, 0.0
    horizon = max(ln["end"] for ln in a_lines) + search + 5
    mask = coverage_mask(((ln["start"], ln["end"]) for ln in a_lines), horizon)
    mids = np.array([(w[0] + w[1]) / 2 for w in words])
    best, best_hits = nominal, -1
    for off in np.arange(nominal - search, nominal + search + 1e-9, 0.01):
        idx = ((mids + off) * 100).astype(int)
        idx = idx[(idx >= 0) & (idx < len(mask))]
        hits = int(mask[idx].sum())
        if hits > best_hits:
            best, best_hits = float(off), hits
    return round(best, 3), round(best_hits / len(mids), 4)


def refine_offset_from_b(
    a_lines: list[dict[str, Any]], b_rows: list[dict[str, Any]], offset: float
) -> tuple[float, float]:
    """If B's segment starts reproduce A's, the exact offset is their common difference."""
    if not a_lines or not b_rows:
        return offset, 0.0
    a_starts = np.array(sorted(ln["start"] for ln in a_lines))
    diffs = []
    for row in b_rows:
        target = row["start"] + offset
        j = int(np.argmin(np.abs(a_starts - target)))
        if abs(a_starts[j] - target) <= 0.5:
            diffs.append(a_starts[j] - target)
    if not diffs:
        return offset, 0.0
    med = float(statistics.median(diffs))
    share = sum(abs(d - med) <= 0.05 for d in diffs) / len(b_rows)
    return round(offset + med, 3), round(share, 4)


# ── metrics ───────────────────────────────────────────────────────────────────────────────


def in_span(t: float, a: float, b: float) -> bool:
    return a <= t <= b


def words_in(
    words: list[tuple[float, float, list[str]]], a: float, b: float
) -> list[tuple[float, float, list[str]]]:
    return [w for w in words if in_span((w[0] + w[1]) / 2, a, b)]


def flat(words: list[tuple[float, float, list[str]]]) -> list[str]:
    return [t for w in words for t in w[2]]


def wer_cer(ref: list[str], hyp: list[str]) -> dict[str, Any]:
    return {
        "ref_words": len(ref),
        "hyp_words": len(hyp),
        "wer": rate(edit_distance(ref, hyp), len(ref)),
        "cer": rate(edit_distance(char_seq(ref), char_seq(hyp)), len(char_seq(ref))),
    }


def aligned_wer(
    pairs: Iterable[tuple[list[dict[str, Any]], list[tuple[float, float, list[str]]]]],
) -> dict[str, Any]:
    """Each line vs the C words inside it, over ``(lines, words)`` pairs (one per capture, each
    on its own clock); lines with no C words are reported separately, not scored."""
    w_err = w_ref = c_err = c_ref = n_lines = under = over = 0
    per_line, empty_ref, empty_ref_s = [], 0, 0.0
    buckets: dict[str, list[int]] = {b: [0, 0, 0] for b in DURATION_BUCKETS}  # lines, err, ref
    for lines, words in pairs:
        for ln in lines:
            if not ln["text"]:
                continue  # an empty decode is not a line (the live path drops it too)
            n_lines += 1
            ref = flat(words_in(words, ln["start"], ln["end"]))
            hyp = tokens(ln["text"])
            if not ref:
                empty_ref += 1
                empty_ref_s += ln["end"] - ln["start"]
                continue
            e = edit_distance(ref, hyp)
            ce = edit_distance(char_seq(ref), char_seq(hyp))
            w_err, w_ref = w_err + e, w_ref + len(ref)
            c_err, c_ref = c_err + ce, c_ref + len(char_seq(ref))
            per_line.append(e / len(ref))
            under += len(ref) >= 4 and len(hyp) < 0.5 * len(ref)
            over += len(hyp) >= 4 and len(hyp) > 2 * len(ref)
            bucket = duration_bucket(ln["end"] - ln["start"])
            buckets[bucket][0] += 1
            buckets[bucket][1] += e
            buckets[bucket][2] += len(ref)
    return {
        "lines": n_lines,
        "lines_scored": len(per_line),
        "wer": rate(w_err, w_ref),
        "cer": rate(c_err, c_ref),
        "line_wer": distribution(per_line),
        "lines_wer_ge_0_5": sum(1 for v in per_line if v >= 0.5),
        "lines_under_transcribed": under,
        "lines_over_transcribed": over,
        "wer_by_line_seconds": {
            b: {"lines": v[0], "wer": rate(v[1], v[2])} for b, v in buckets.items() if v[0]
        },
        "lines_without_reference_words": empty_ref,
        "seconds_without_reference_words": round(empty_ref_s, 1),
    }


DURATION_BUCKETS = ("<5s", "5-10s", ">=10s")


def duration_bucket(seconds: float) -> str:
    return "<5s" if seconds < 5 else ("5-10s" if seconds < 10 else ">=10s")


def rule_counts(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    garbled_s = 0.0
    garbled = 0
    for r in rows:
        dur = r["end"] - r["start"]
        if kind == "A":
            hits = garbled_rules(r["text"], dur)
        elif kind == "B":
            hits = garbled_rules(r["text"], dur, r["avg_logprob"], r["no_speech_max"])
        else:
            hits = garbled_rules(r["text"], dur, r["avg_logprob"], r["no_speech_prob"])
        counts.update(hits)
        if hits:
            garbled += 1
            garbled_s += dur
    n = len(rows)
    return {
        "segments": n,
        "garbled": garbled,
        "garbled_rate": rate(garbled, n),
        "garbled_seconds": round(garbled_s, 1),
        "rules": dict(sorted(counts.items())),
    }


def language_agreement(lines: list[dict[str, Any]], c_auto: list[dict[str, Any]]) -> dict[str, Any]:
    """A (or B) language tag vs the C-auto segment votes it overlaps (duration-weighted)."""
    disagree, compared, no_vote = [], 0, 0
    for ln in lines:
        weights: Counter[str] = Counter()
        for s in c_auto:
            ov = min(ln["end"], s["end"]) - max(ln["start"], s["start"])
            lang = s.get("lang") or s.get("chunk_lang")  # < 1 s segment: its chunk's language
            if ov > 0 and lang:
                weights[lang] += ov
        if not weights:
            no_vote += 1
            continue
        compared += 1
        c_lang = weights.most_common(1)[0][0]
        if c_lang != ln["lang"]:
            disagree.append(
                {"t": round(float(ln["start"]), 1), "live": ln["lang"], "reference": c_lang}
            )
    return {
        "compared": compared,
        "no_reference_vote": no_vote,
        "disagreements": len(disagree),
        "at": disagree,
    }


def dropped_speech(
    words: list[tuple[float, float, list[str]]], lines: list[dict[str, Any]]
) -> dict[str, Any]:
    """C speech (word durations) whose midpoint is in no line of the same role."""
    total = sum(w[1] - w[0] for w in words)
    dropped = [
        w
        for w in words
        if not any(in_span((w[0] + w[1]) / 2, ln["start"], ln["end"]) for ln in lines)
    ]
    stretches: list[list[float]] = []
    for w in dropped:
        if stretches and w[0] - stretches[-1][1] <= DROP_STRETCH_GAP:
            stretches[-1][1] = w[1]
        else:
            stretches.append([w[0], w[1]])
    long_ = [s for s in stretches if s[1] - s[0] >= DROP_STRETCH_MIN]
    return {
        "reference_speech_seconds": round(total, 1),
        "reference_words": len(words),
        "dropped_words": len(dropped),
        "dropped_seconds": round(sum(w[1] - w[0] for w in dropped), 1),
        "dropped_share": rate(len(dropped), len(words)),
        "stretches_ge_2s": len(long_),
        "stretch_seconds_ge_2s": round(sum(s[1] - s[0] for s in long_), 1),
    }


def word_cuts(
    lines: list[dict[str, Any]], words: list[tuple[float, float, list[str]]], max_seconds: float
) -> dict[str, Any]:
    """How often a line edge falls inside a C word, and how many lines hit the max-length cut."""
    edges = cut = 0
    for ln in lines:
        for edge in (ln["start"], ln["end"]):
            edges += 1
            if any(w[0] < edge - WORD_CUT_MARGIN and w[1] > edge + WORD_CUT_MARGIN for w in words):
                cut += 1
    force = sum(1 for ln in lines if ln["end"] - ln["start"] >= max_seconds - 0.05)
    return {
        "edges": edges,
        "edges_inside_a_word": cut,
        "share": rate(cut, edges),
        "max_len_lines": force,
    }


def echo_segments(
    own: list[dict[str, Any]], other_words: list[tuple[float, float, list[str]]], key: str = "text"
) -> dict[str, Any]:
    """Segments of one role whose tokens the OTHER role's C also has in the same window."""
    hits, secs, n = 0, 0.0, 0
    for s in own:
        toks = tokens(s[key])
        if len(toks) < ECHO_MIN_TOKENS:
            continue
        n += 1
        other = Counter(
            flat(words_in(other_words, s["start"] - ECHO_WINDOW, s["end"] + ECHO_WINDOW))
        )
        shared = sum((Counter(toks) & other).values())
        if shared / len(toks) >= ECHO_SHARE:
            hits += 1
            secs += s["end"] - s["start"]
    return {"segments_checked": n, "echo_segments": hits, "echo_seconds": round(secs, 1)}


def envelope_db(pcm: np.ndarray) -> np.ndarray:
    hop = int(SAMPLE_RATE * ENVELOPE_FRAME)
    n = len(pcm) // hop
    x = pcm[: n * hop].astype(np.float32).reshape(n, hop) / 32768.0
    return 20 * np.log10(np.sqrt((x * x).mean(axis=1)) + 1e-6)


def crosstalk_energy(
    pcm: dict[str, np.ndarray], words: dict[str, list[tuple[float, float, list[str]]]]
) -> dict[str, Any]:
    """Envelope correlation between the two roles' files + leak level when only one talks."""
    if not all(r in pcm for r in ROLES):
        return {}
    env = {r: envelope_db(pcm[r]) for r in ROLES}
    n = min(len(env[r]) for r in ROLES)
    a, b = env[ROLES[0]][:n], env[ROLES[1]][:n]
    max_lag = int(ENVELOPE_MAX_LAG / ENVELOPE_FRAME)
    best_r, best_lag = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[: n - lag]) if lag >= 0 else (a[: n + lag], b[-lag:])
        if len(x) > 10 and x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
            if r > best_r:
                best_r, best_lag = r, lag
    active = {}
    for r in ROLES:
        m = np.zeros(n, dtype=bool)
        for w in words.get(r, []):
            m[int(w[0] / ENVELOPE_FRAME) : int(w[1] / ENVELOPE_FRAME) + 1] = True
        active[r] = m[:n]
    out: dict[str, Any] = {
        "envelope_corr_peak": round(best_r, 3),
        "envelope_corr_lag_s": round(best_lag * ENVELOPE_FRAME, 2),
    }
    for src, dst in (ROLES, ROLES[::-1]):
        only = active[src] & ~active[dst]
        if only.sum() < 50:
            continue
        leak = float(np.median(env[dst][:n][only] - env[src][:n][only]))
        out[f"{src}_only_frames"] = int(only.sum())
        out[f"{src}_only_level_db_in_{dst}_file_minus_own"] = round(leak, 1)
    return out


def audio_levels(pcm: np.ndarray, words: list[tuple[float, float, list[str]]]) -> dict[str, Any]:
    """One role's file: speech level, noise floor, SNR, clipping, high-band share, roll-off.

    Speech frames = frames under this role's C words. High band = energy >= 4 kHz (a narrowband
    / heavily compressed source has almost none); roll-off = frequency below which 95 % of a
    block's energy sits (median over speech blocks above the median block energy)."""
    env = envelope_db(pcm)
    n = len(env)
    mask = np.zeros(n, dtype=bool)
    for w in words:
        mask[int(w[0] / ENVELOPE_FRAME) : int(w[1] / ENVELOPE_FRAME) + 1] = True
    mask = mask[:n]
    if mask.sum() < 50:
        return {"speech_frames": int(mask.sum())}
    hop = int(SAMPLE_RATE * ENVELOPE_FRAME)
    frames = pcm[: n * hop].astype(np.float32).reshape(n, hop) / 32768.0
    speech = frames[mask].reshape(-1)
    block = 512
    x = speech[: (speech.size // block) * block].reshape(-1, block) * np.hanning(block)
    spec = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freqs = np.fft.rfftfreq(block, 1 / SAMPLE_RATE)
    energy = spec.sum(axis=1) + 1e-12
    loud = energy >= np.median(energy)
    cum = np.cumsum(spec[loud], axis=1) / energy[loud][:, None]
    rolloff = freqs[np.argmax(cum >= 0.95, axis=1)]
    speech_db = float(np.median(env[mask]))
    floor_db = float(np.percentile(env, 10))
    return {
        "speech_frames": int(mask.sum()),
        "speech_db_median": round(speech_db, 1),
        "floor_db_p10": round(floor_db, 1),
        "snr_db": round(speech_db - floor_db, 1),
        "clipped_sample_share": round(float((np.abs(pcm) >= 32700).mean()), 6),
        "hf_energy_share_ge_4khz": round(float(spec[:, freqs >= 4000].sum() / spec.sum()), 4),
        "rolloff95_hz_median": round(float(np.median(rolloff)), 0),
    }


def to_capture_frame(lines: list[dict[str, Any]], offset: float, dur: float) -> list[dict]:
    """A lines (live clock) that fall inside one capture, shifted to its sample clock."""
    out = []
    for ln in lines:
        s = ln["start"] - offset
        if -1.0 <= s <= dur + 1.0:
            out.append({**ln, "start": s, "end": ln["end"] - offset})
    return out


def compute_metrics(
    captures: list[dict[str, Any]],
    a_all: list[dict[str, Any]],
    a_stats: dict[str, Any],
    meta: dict[str, Any],
    cache: dict[str, Any],
) -> dict[str, Any]:
    b, c = cache.get("B"), cache["C"]
    max_seconds = (b or {}).get("_meta", {}).get("settings", {}).get("segment_max_seconds", 30.0)
    report: dict[str, Any] = {
        "setup": {
            "A": {
                "lines": len(a_all),
                "stats": {
                    k: a_stats.get(k)
                    for k in ("segments", "lines", "languages", "speakers", "stt_provider")
                },
            },
            "B": (b or {}).get("_meta"),
            "C": c["_meta"],
            "languages": list(meta["candidates"]),
            "captures": [
                {
                    "name": cap["name"],
                    "nominal_offset": cap["nominal_offset"],
                    "seconds": {r: round(len(p) / SAMPLE_RATE, 1) for r, p in cap["pcm"].items()},
                }
                for cap in captures
            ],
        },
        "offsets": {},
        "levels": {},
        "roles": {},
        "answer_spans": [],
        "crosstalk": {},
    }
    frames: dict[str, dict[str, dict[str, Any]]] = {r: {} for r in ROLES}
    for cap in captures:
        name, dur = cap["name"], max(len(p) for p in cap["pcm"].values()) / SAMPLE_RATE
        lo, hi = cap["nominal_offset"] - 5, cap["nominal_offset"] + dur + 5
        cap_words = {}
        for role in cap["pcm"]:
            a_role = [ln for ln in a_all if ln["role"] == role]
            words = words_of(c["auto"][name][role])
            cap_words[role] = words
            off, cov = estimate_offset(
                [ln for ln in a_role if lo <= ln["start"] <= hi], words, cap["nominal_offset"]
            )
            entry = {"from_reference_words": off, "word_coverage": cov}
            if b is not None:
                ref_off, share = refine_offset_from_b(a_role, b[name][role], off)
                entry.update({"from_replay_starts": ref_off, "replay_start_match_share": share})
                if share >= 0.5:
                    off = ref_off
            entry["used"] = off
            report["offsets"][f"{name}/{role}"] = entry
            report["levels"][f"{name}/{role}"] = audio_levels(cap["pcm"][role], words)
            frames[role][name] = {
                "A": to_capture_frame(a_role, off, dur),
                "B": (b[name][role] if b is not None else []),
                "C": c["auto"][name][role],
                "words": words,
                "words_forced": words_of(c["primary"][name][role]),
                "offset": off,
                "B_var": {m: v[name][role] for m, v in cache.get("B_variants", {}).items()},
                "C_var": {
                    m: words_of(v["auto"][name][role])
                    for m, v in cache.get("C_variants", {}).items()
                },
            }
        report["crosstalk"][name] = {"energy": crosstalk_energy(cap["pcm"], cap_words)}
        if all(r in cap["pcm"] for r in ROLES):
            for src, dst in (ROLES, ROLES[::-1]):
                fs, fd = frames[src][name], frames[dst][name]
                report["crosstalk"][name][f"{src}_C_segments_echoing_{dst}"] = echo_segments(
                    fs["C"], fd["words"]
                )
                report["crosstalk"][name][f"{src}_A_lines_echoing_{dst}"] = echo_segments(
                    fs["A"], fd["words"]
                )

    for role in ROLES:
        report["roles"][role] = role_metrics(
            list(frames[role].values()), b is not None, max_seconds
        )

    for span in meta["answer_spans"]:
        report["answer_spans"].append(span_metrics(span, list(frames["candidate"].values())))
    return report


def role_metrics(parts: list[dict[str, Any]], with_b: bool, max_seconds: float) -> dict[str, Any]:
    """Every per-role number; ``parts`` = one dict per capture, each on its own sample clock.

    C = the language-auto reference (``words``); C_forced = forced primary (``words_forced``)."""
    a_rows = [ln for p in parts for ln in p["A"]]
    b_rows = [r for p in parts for r in p["B"]]
    b_text_rows = [r for r in b_rows if r["text"]]
    c_rows = [s for p in parts for s in p["C"]]

    def text_tokens(key: str) -> list[str]:
        return [
            t
            for p in parts
            for row in sorted(p[key], key=lambda x: x["start"])
            for t in tokens(row["text"])
        ]

    a_text, b_text = text_tokens("A"), text_tokens("B")
    c_ref = [t for p in parts for t in flat(p["words"])]
    cf_ref = [t for p in parts for t in flat(p["words_forced"])]
    rep: dict[str, Any] = {
        "lines": {
            "A": len(a_rows),
            "B": len(b_text_rows),
            "B_empty": len(b_rows) - len(b_text_rows),
            "C_segments": len(c_rows),
        },
        "wer_global": {
            "A_vs_C": wer_cer(c_ref, a_text),
            "A_vs_C_forced": wer_cer(cf_ref, a_text),
            "C_forced_vs_C": wer_cer(c_ref, cf_ref),
        },
        "wer_aligned": {
            "A_vs_C": aligned_wer((p["A"], p["words"]) for p in parts),
            "A_vs_C_forced": aligned_wer((p["A"], p["words_forced"]) for p in parts),
        },
        "garbled": {"A": rule_counts(a_rows, "A"), "C": rule_counts(c_rows, "C")},
        "language": {
            "A_vs_C": merge_lang(
                [language_agreement(p["A"], p["C"]) for p in parts], [p["offset"] for p in parts]
            )
        },
        "segment_seconds": {
            "A": distribution(ln["end"] - ln["start"] for ln in a_rows),
            "C": distribution(s["end"] - s["start"] for s in c_rows),
        },
        "word_cuts": {"A": merge_sum([word_cuts(p["A"], p["words"], max_seconds) for p in parts])},
        "dropped": {"A": merge_sum([dropped_speech(p["words"], p["A"]) for p in parts])},
    }
    if with_b:
        rep["wer_global"]["B_vs_C"] = wer_cer(c_ref, b_text)
        rep["wer_global"]["A_vs_B"] = wer_cer(b_text, a_text)
        rep["wer_aligned"]["B_vs_C"] = aligned_wer((p["B"], p["words"]) for p in parts)
        rep["garbled"]["B"] = rule_counts(b_text_rows, "B")
        rep["segment_seconds"]["B"] = distribution(r["end"] - r["start"] for r in b_rows)
        rep["word_cuts"]["B"] = merge_sum(
            [word_cuts([r for r in p["B"] if r["text"]], p["words"], max_seconds) for p in parts]
        )
        rep["dropped"]["B"] = merge_sum(
            [dropped_speech(p["words"], [r for r in p["B"] if r["text"]]) for p in parts]
        )
        rep["dropped"]["B_all_segments_incl_empty"] = merge_sum(
            [dropped_speech(p["words"], p["B"]) for p in parts]
        )
        rep["language"]["B_vs_C"] = merge_lang(
            [language_agreement([r for r in p["B"] if r["text"]], p["C"]) for p in parts],
            [p["offset"] for p in parts],
        )
        rep["replay"] = replay_match(parts)
    # model swaps: live segmentation with another model (B@m); VAD chunks with another model (C@m)
    for m in parts[0]["B_var"] if parts else []:
        rows = [r for p in parts for r in p["B_var"][m]]
        text = [
            t
            for p in parts
            for r in sorted(p["B_var"][m], key=lambda x: x["start"])
            for t in tokens(r["text"])
        ]
        rep["wer_global"][f"B@{m}_vs_C"] = wer_cer(c_ref, text)
        rep["wer_aligned"][f"B@{m}_vs_C"] = aligned_wer((p["B_var"][m], p["words"]) for p in parts)
        rep["garbled"][f"B@{m}"] = rule_counts([r for r in rows if r["text"]], "B")
        rep["language"][f"B@{m}_vs_C"] = merge_lang(
            [language_agreement([r for r in p["B_var"][m] if r["text"]], p["C"]) for p in parts],
            [p["offset"] for p in parts],
        )
        rep.setdefault("variants", {})[m] = variant_stats(parts, m)
    for m in parts[0]["C_var"] if parts else []:
        var_ref = [t for p in parts for t in flat(p["C_var"][m])]
        rep["wer_global"][f"C@{m}_vs_C"] = wer_cer(c_ref, var_ref)
        rep["wer_global"][f"A_vs_C@{m}"] = wer_cer(var_ref, a_text)
        if with_b:
            rep["wer_global"][f"B_vs_C@{m}"] = wer_cer(var_ref, b_text)
        for v in parts[0]["B_var"]:
            v_text = [
                t
                for p in parts
                for r in sorted(p["B_var"][v], key=lambda x: x["start"])
                for t in tokens(r["text"])
            ]
            rep["wer_global"][f"B@{v}_vs_C@{m}"] = wer_cer(var_ref, v_text)
    return rep


def variant_stats(parts: list[dict[str, Any]], m: str) -> dict[str, Any]:
    """#2063: one replay variant's cost, added latency and identity with B (numbers only)."""
    rows = [r for p in parts for r in p["B_var"][m]]
    waits = [r.get("added_latency_s", 0.0) for r in rows if r.get("added_latency_s", 0.0) > 0]
    held = sum(1 for r in rows if r.get("added_latency_s", 0.0) > 0)
    decode = [r["decode_s"] for r in rows if "decode_s" in r]
    same = identical = 0
    for p in parts:
        b_rows = p["B"]
        for r in p["B_var"][m]:
            near = [
                b
                for b in b_rows
                if abs(b["start"] - r["start"]) <= 1e-6 and abs(b["end"] - r["end"]) <= 1e-6
            ]
            if near:
                same += 1
                identical += near[0]["text"] == r["text"]
    b_n = sum(len(p["B"]) for p in parts)
    return {
        "segments": len(rows),
        "B_segments": b_n,
        "same_boundaries_as_B": same,
        "identical_text_as_B": identical,
        "identical_to_B": same == identical == len(rows) == b_n,
        "decode_seconds": round(sum(decode), 1) if decode else None,
        "passes": sum(r.get("passes", 1) for r in rows),
        "segments_held": held,
        "added_latency_s": distribution(waits) if waits else {"n": 0},
        "segment_seconds": distribution(r["end"] - r["start"] for r in rows),
    }


def merge_sum(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items:
        for k, v in it.items():
            if isinstance(v, (int, float)) and k not in ("share", "dropped_share"):
                out[k] = round(out.get(k, 0) + v, 1)
    if "edges" in out:
        out["share"] = rate(int(out["edges_inside_a_word"]), int(out["edges"]))
    if "reference_words" in out:
        out["dropped_share"] = rate(int(out["dropped_words"]), int(out["reference_words"]))
    return out


def merge_lang(items: list[dict[str, Any]], offsets: list[float]) -> dict[str, Any]:
    """Language results from several captures; disagreement times back on the live clock."""
    at = [
        {**d, "t": round(float(d["t"] + off), 1)}
        for it, off in zip(items, offsets, strict=True)
        for d in it["at"]
    ]
    return {
        "compared": sum(it["compared"] for it in items),
        "no_reference_vote": sum(it["no_reference_vote"] for it in items),
        "disagreements": len(at),
        "at": at,
    }


def replay_match(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Does B reproduce A? Same segment edges (±0.05 s), and how close the text is there."""
    matched = identical = a_n = b_n = errs = refs = 0
    for p in parts:
        a_lines, b_rows = p["A"], [r for r in p["B"] if r["text"]]
        a_n, b_n = a_n + len(a_lines), b_n + len(b_rows)
        for ln in a_lines:
            near = [
                r
                for r in b_rows
                if abs(r["start"] - ln["start"]) <= 0.05 and abs(r["end"] - ln["end"]) <= 0.05
            ]
            if not near:
                continue
            matched += 1
            bt, at = tokens(near[0]["text"]), tokens(ln["text"])
            identical += bt == at
            errs += edit_distance(bt, at)
            refs += len(bt)
    return {
        "A_lines": a_n,
        "B_lines": b_n,
        "same_boundaries": matched,
        "identical_text": identical,
        "wer_A_vs_B_on_same_boundaries": rate(errs, refs),
    }


def span_metrics(span: dict[str, Any], parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One saved answer span (candidate): A/B vs C inside it, garbled lines, dropped speech."""
    out: dict[str, Any] = {"id": span["id"], "seconds": round(span["end"] - span["start"], 1)}
    for p in parts:
        a, b = span["start"] - p["offset"], span["end"] - p["offset"]
        ref_words = words_in(p["words"], a, b)
        a_lines = [ln for ln in p["A"] if in_span((ln["start"] + ln["end"]) / 2, a, b)]
        if not ref_words and not a_lines:
            continue
        ref = flat(ref_words)
        out["A_lines"] = len(a_lines)
        out["A_vs_C"] = wer_cer(ref, [t for ln in a_lines for t in tokens(ln["text"])])
        out["A_garbled"] = rule_counts(a_lines, "A")
        out["A_dropped"] = dropped_speech(ref_words, a_lines)
        out["A_language_vs_C"] = language_agreement(a_lines, p["C"])["disagreements"]
        if p["B"]:
            b_rows = [r for r in p["B"] if r["text"] and in_span((r["start"] + r["end"]) / 2, a, b)]
            out["B_lines"] = len(b_rows)
            out["B_vs_C"] = wer_cer(ref, [t for r in b_rows for t in tokens(r["text"])])
            out["B_garbled"] = rule_counts(b_rows, "B")
    return out


def truth_metrics(
    path: Path, captures: list[dict[str, Any]], a_lines: list[dict[str, Any]], cache: dict
) -> dict[str, Any]:
    """Synthetic only (one capture at offset 0): global WER/CER of A, B, C vs the script."""
    turns = json.loads(path.read_text(encoding="utf-8"))["turns"]
    name = captures[0]["name"]
    out: dict[str, Any] = {}
    for role in ROLES:
        truth = [t for turn in turns if turn["speaker"] == role for t in tokens(turn["text"])]

        def text_of(rows: list[dict[str, Any]]) -> list[str]:
            return [t for r in sorted(rows, key=lambda x: x["start"]) for t in tokens(r["text"])]

        res = {
            "A": wer_cer(truth, text_of([ln for ln in a_lines if ln["role"] == role])),
            "C": wer_cer(truth, text_of(cache["C"]["auto"][name][role])),
            "C_forced": wer_cer(truth, text_of(cache["C"]["primary"][name][role])),
        }
        if cache.get("B"):
            res["B"] = wer_cer(truth, text_of(cache["B"][name][role]))
        for m, var in cache.get("B_variants", {}).items():
            res[f"B@{m}"] = wer_cer(truth, text_of(var[name][role]))
        out[role] = res
    return out


# ── summary ───────────────────────────────────────────────────────────────────────────────


def print_summary(rep: dict[str, Any]) -> None:
    """Numbers only — no transcript text is ever printed."""
    print("offsets:", json.dumps(rep["offsets"]))
    print("levels:", json.dumps(rep["levels"]))
    for role, r in rep["roles"].items():
        print(f"== {role}: lines {r['lines']}")
        for k, v in r["wer_global"].items():
            print(
                f"   global  {k:<14} WER {v['wer']}  CER {v['cer']}  "
                f"ref {v['ref_words']} hyp {v['hyp_words']}"
            )
        for k, v in r["wer_aligned"].items():
            print(
                f"   aligned {k:<14} WER {v['wer']}  CER {v['cer']}  "
                f"scored {v['lines_scored']}/{v['lines']}  lines>=0.5 {v['lines_wer_ge_0_5']}  "
                f"no-ref lines {v['lines_without_reference_words']} "
                f"({v['seconds_without_reference_words']}s)  under {v['lines_under_transcribed']} "
                f"over {v['lines_over_transcribed']}  by-len {v['wer_by_line_seconds']}"
            )
        for k, v in r["garbled"].items():
            print(
                f"   garbled {k:<6} {v['garbled']}/{v['segments']} ({v['garbled_rate']}, "
                f"{v['garbled_seconds']}s)  {v['rules']}"
            )
        for k, v in r["language"].items():
            print(
                f"   language {k}: {v['disagreements']}/{v['compared']} disagree "
                f"(no vote {v['no_reference_vote']}) at {v['at']}"
            )
        for k, v in r["segment_seconds"].items():
            print(f"   seg-len {k:<10} {v}")
        print(f"   word cuts {r['word_cuts']}")
        print(f"   dropped   {r['dropped']}")
        if "replay" in r:
            print(f"   replay    {r['replay']}")
        for k, v in r.get("variants", {}).items():
            print(f"   variant {k}: {json.dumps(v)}")
    for span in rep["answer_spans"]:
        print(f"== span {json.dumps(span)}")
    print("crosstalk:", json.dumps(rep["crosstalk"]))
    for role, res in rep.get("ground_truth", {}).items():
        print(f"== vs ground truth, {role}: " + json.dumps(res))


# ── main ──────────────────────────────────────────────────────────────────────────────────


DEFAULT_SEED = 7  # #2048 F7: seeded by default; --no-seed opts out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio-dir", type=Path, help="kept-audio folder: <role>_<stamp>.wav mono")
    src.add_argument(
        "--stereo-wav", type=Path, help="one stereo WAV: left interviewer, right candidate"
    )
    ap.add_argument("--transcript", type=Path, required=True, help="the live transcript.json (A)")
    ap.add_argument("--session", type=Path, help="session.json: languages + saved answer spans")
    ap.add_argument("--languages", help="primary[,secondary] — overrides --session")
    ap.add_argument("--out-dir", type=Path, required=True, help="where the cache + metrics go")
    ap.add_argument("--reference-model", default="large-v3")
    ap.add_argument("--reference-beam", type=int, default=5)
    ap.add_argument(
        "--reference-condition",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="C: condition_on_previous_text (off by default: large-v3 skips/loops with it on)",
    )
    ap.add_argument(
        "--ground-truth",
        type=Path,
        help="SYNTHETIC only: a scripted turns JSON (tests/fixtures/mock_interview.json) — "
        "scores A, B and C against what was actually said",
    )
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--skip-replay", action="store_true", help="no B (live path replay)")
    ap.add_argument(
        "--replay-variants",
        help="comma list of STT models to ALSO replay through the live path (B@model): same "
        "segmentation, model swapped — added to an existing cache with --reuse-cache",
    )
    ap.add_argument(
        "--replay-config",
        action="append",
        default=[],
        metavar="NAME:field=value,...",
        help="#2063: ALSO replay the live path with these Settings fields overridden (B@NAME; "
        "'NAME:' = all defaults, the default-off check); repeatable; adds to a --reuse-cache",
    )
    seed = ap.add_mutually_exclusive_group()
    seed.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"#2063: seed CTranslate2's sampling RNG before each --replay-config replay "
        f"(default {DEFAULT_SEED}: seeded unless --no-seed). faster-whisper falls back to "
        "temperature sampling on a failed decode, the one source of run-to-run variance; "
        "seeded, every variant starts from the same RNG state",
    )
    seed.add_argument(
        "--no-seed",
        dest="seed",
        action="store_const",
        const=None,
        help="do not seed the RNG (each replay samples from whatever state it finds)",
    )
    ap.add_argument(
        "--reference-variants",
        help="comma list of models to ALSO decode on C's chunks (C@model, auto mode only)",
    )
    ap.add_argument("--reuse-cache", action="store_true", help="metrics from an existing cache")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    t0 = time.perf_counter()
    captures = load_captures(args)
    a_lines, a_stats = load_live_lines(args.transcript)
    meta = load_session_meta(args.session, args.languages)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "decode_cache.json"
    decoded = False
    if args.reuse_cache:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = {"B": None if args.skip_replay else replay_live(captures, meta, args.device, None)}
        cache["C"] = decode_reference(
            captures,
            meta,
            args.reference_model,
            args.device,
            args.reference_beam,
            args.reference_condition,
        )
        decoded = True
    for m in filter(None, (args.replay_variants or "").split(",")):
        if m not in cache.setdefault("B_variants", {}):
            cache["B_variants"][m] = replay_live(captures, meta, args.device, m)
            decoded = True
    for spec in args.replay_config:
        name, overrides = parse_replay_config(spec)
        if name not in cache.setdefault("B_variants", {}):
            cache["B_variants"][name] = replay_live(
                captures, meta, args.device, None, overrides, seed=args.seed
            )
            decoded = True
    for m in filter(None, (args.reference_variants or "").split(",")):
        if m not in cache.setdefault("C_variants", {}):
            cache["C_variants"][m] = decode_reference(
                captures,
                meta,
                m,
                args.device,
                args.reference_beam,
                args.reference_condition,
                forced=False,
            )
            decoded = True
    if decoded:
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_path)
    report = compute_metrics(captures, a_lines, a_stats, meta, cache)
    report["setup"]["B_variants"] = {
        m: v.get("_meta", {}).get("provider") for m, v in cache.get("B_variants", {}).items()
    }
    report["setup"]["C_variants"] = {
        m: v.get("_meta") for m, v in cache.get("C_variants", {}).items()
    }
    if args.ground_truth:
        report["ground_truth"] = truth_metrics(args.ground_truth, captures, a_lines, cache)
    report["setup"]["wall_seconds"] = round(time.perf_counter() - t0, 1)
    metrics_path = args.out_dir / "metrics.json"
    tmp = metrics_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(metrics_path)
    print_summary(report)
    wall = report["setup"]["wall_seconds"]
    log(f"wrote {cache_path.name} + {metrics_path.name} in {args.out_dir} ({wall}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

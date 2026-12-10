"""Runtime settings (D12 profile switch; house rule CFG: precedence CLI > env > settings file >
env file > default).

The **settings file** (#2372, the Settings page): ``<config dir>/settings.json`` holds the few
non-secret settings the workspace's Settings page edits (``SETTINGS_FILE_FIELDS``); it sits
between the environment and ``config/.env``. The config dir is ``~/.config/second-chair``, or
``SECOND_CHAIR_CONFIG_DIR`` from the process environment (tests point it at a temp folder).

**API keys** come from the environment (or ``config/.env``) — that always wins — or from the
Settings page: held in the workspace process's memory only (gone after a restart), or, when the
recruiter ticks "Remember on this machine", in ``<config dir>/keys.json`` (dir 0700, file 0600,
written atomically with those modes, ``KeyStore``). A key is never written anywhere else, never
logged, never in an API reply (``redacted()`` says ``set`` / ``unset``). Nothing here is
required for ``PROFILE=local`` (SI1). The bind host is loopback-only (D14): a deliberate
non-loopback host — set via ``RECRUITER_COPILOT_HOST`` — is refused at load time rather than
silently rebound. The one exception is the container image (D14 amendment 11-23, D27): with
``SECOND_CHAIR_IN_CONTAINER=1`` in the environment the wildcard ``0.0.0.0`` / ``::`` is allowed too,
because compose publishes the port on the host's loopback only. Bare ``HOST`` is a fallback consulted only when it parses as an address, so a
generic shell ``HOST`` (conda exports ``HOST=x86_64-conda-linux-gnu``) is ignored, not read as a
bind address.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import secrets as _secrets
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import languages
from .models import Profile

logger = logging.getLogger("recruiter_copilot.config")

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# D14 amendment 11-23 (#776, D27 packaging): inside the shipped container image the loopback
# boundary moves to the HOST edge (compose publishes 127.0.0.1:<port> only), so `serve` may bind the
# wildcard there — but only when this explicit flag is set to exactly "1" in the process
# environment (the Dockerfile sets it; never a default, never read from a .env file or a CLI flag).
# With the flag, only the wildcard is added: a LAN / any other address is still refused.
CONTAINER_FLAG_ENV = "SECOND_CHAIR_IN_CONTAINER"
CONTAINER_BIND_HOSTS = frozenset({"0.0.0.0", "::"})

# D28 workspace: cockpit children bind ports from the workspace port + 1 upward (first free in the
# span). Compose publishes exactly this range on host loopback, so it is a setting (CFG).
DEFAULT_COCKPIT_PORT_COUNT = 40

# W6b (#2380) housekeeping: the Interviews page marks an interview "abandoned" (offered for a
# user-confirmed Delete…, never deleted by code) under this many transcript lines, once its date is
# this many days past. 5 lines ≈ a greeting and a mic check; 1 day = never an interview prepared for
# today or later. Env: ABANDONED_MAX_LINES / ABANDONED_AFTER_DAYS (G42; CLI > env > config > default).
DEFAULT_ABANDONED_MAX_LINES = 5
DEFAULT_ABANDONED_AFTER_DAYS = 1

# Measured in interview_copilot on real bilingual audio (2026-08-31): large-v3-turbo decodes
# 2.6x faster than large-v3 with equal quality; distil-* models are ENGLISH-ONLY — never default
# to them for a bilingual session.
DEFAULT_STT_MODEL = "large-v3-turbo"

# Analyser models (contradiction eval, ground-truth transcript, shipping ANALYSIS_SYSTEM prompt,
# scripts/eval_contradictions.py --runs 3, measured 2026-09-13 #978):
#   qwen3:14b     recall 0.667  precision 0.889  FP 0/run    ~9.3 GB VRAM  ~115 s   (D23 default)
#   llama3.1:8b   recall 0.889  precision 0.381  FP ~2.7/run ~4.9 GB VRAM  ~27 s    (light fallback)
# Re-baseline 2026-11-20 (#2011, cold, post-#2005): every eval run now starts from an empty Ollama
# prompt cache (#2006), so N runs are comparable. The 09-13 row above mixed cold + warm runs.
#   qwen3:14b     recall 0.667  precision 1.000  FP 0/run    ~9.6 GB VRAM  ~146 s   (ground_truth x5,
#                 all 5 runs identical; catches cv_two_years + cover_letter, misses sole_ownership)
#   qwen3:14b     recall 0.333  precision 0.500  FP 1/run    (stt fixture x3, all 3 identical,
#                 ~112 s; the FP is a cover_letter timeline finding; sole_ownership lost to STT)
# DEFAULT is the precision anchor (zero false positives). LIGHT is the measured fallback for a
# VRAM-constrained / CPU seat (goal O1 "runs anywhere"): a stock, pullable model that halves VRAM
# and runs ~4x faster, catching MORE real contradictions (higher recall) at the cost of precision —
# it over-fires ~2-3 false positives per 6-question analysis for the interviewer to dismiss (every
# finding is still grounding-verified + quote-cited, D17). Select it with OLLAMA_MODEL=llama3.1:8b.
# Do NOT drop to llama3.2:3b: measured recall 0.000 (catches nothing) — it is not usable for analysis.
# #2381 (user decision 2026-12-01, field test F0): the default is qwen3:14b with a 16384-token
# window BAKED into the model (`qwen3-16k:14b`, a Modelfile `FROM qwen3:14b` + `PARAMETER num_ctx
# 16384`): a 14-minute real call sent 21–23k-char analysis prompts, and the stock model loads at
# 4096 tokens, so every call was cut. Same weights as the D23 anchor; ~11 GB loaded vs ~9.3 GB.
DEFAULT_ANALYSER_MODEL = "qwen3-16k:14b"
DEFAULT_ANALYSER_CONTEXT_TOKENS = 16384
# The stock model the 16k one is built from (the #965/#2011 measurements above ran on it).
STOCK_ANALYSER_MODEL = "qwen3:14b"
LIGHT_ANALYSER_MODEL = "llama3.1:8b"
# G15 (D23 amended 12-01): a model the repo BUILDS from its own Modelfile rather than pulls —
# model → (the Modelfile in the repo, its path inside the compose Ollama container; compose.yaml
# mounts docker/ollama/ read-only at /modelfiles). Its FROM model is pulled first.
BUILT_MODELS: dict[str, tuple[str, str, str]] = {
    DEFAULT_ANALYSER_MODEL: (
        STOCK_ANALYSER_MODEL,
        "docker/ollama/qwen3-16k.Modelfile",
        "/modelfiles/qwen3-16k.Modelfile",
    ),
}


def model_missing_hint(model: str) -> str:
    """G15: ONE line saying how to get ``model`` into Ollama — build it from the repo's Modelfile
    (and the ``docker compose exec`` form), or pull a stock model."""
    built = BUILT_MODELS.get(model)
    if built is None:
        return f"the model {model} is not installed — pull it: ollama pull {model}"
    base, modelfile, in_container = built
    return (
        f"the model {model} is not installed — build it once: ollama pull {base} && ollama create "
        f"{model} -f {modelfile} (Docker: docker compose exec ollama ollama pull {base}, then "
        f"docker compose exec ollama ollama create {model} -f {in_container})"
    )


# D28: the recruiter's workspace root when nothing else names one (`~` expanded at load).
DEFAULT_WORKSPACE = "~/SecondChair"

# Accepted OLLAMA_REASONING_EFFORT values (#2012). "" = do not send the parameter (model default).
REASONING_EFFORTS = frozenset({"", "none", "low", "medium", "high"})

# The api profile's chat models when OPENAI_CHAT_MODEL / ANTHROPIC_MODEL are unset (D12); one
# source for llm.py's providers and the prep picker's label (D12 amendment 11-26).
DEFAULT_OPENAI_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"  # #2048: the id a real run (11-26) worked with

# ── the Settings page's config dir (#2372; a new decision + D12 amendment proposed) ───────────
# Read from the PROCESS environment only (never config/.env, never the CLI): it says where the
# settings-file layer itself lives. Tests set it for the whole suite (tests/conftest.py).
CONFIG_DIR_ENV = "SECOND_CHAIR_CONFIG_DIR"
DEFAULT_CONFIG_DIR = "~/.config/second-chair"
SETTINGS_FILE = "settings.json"
# Remembered API keys. Deliberately NOT ``anthropic_key`` — a hand-kept file some seats already
# have in this folder; the app never reads, imports or touches it.
KEYS_FILE = "keys.json"
# Schema 2 (W3b, #2383/#2370): adds ``mode`` and ``features`` (the run-mode table). Schema 1 files
# (no routing) are read as they are: their fields mean the same.
SETTINGS_SCHEMA = 2
KEYS_SCHEMA = 1
# The non-secret fields the Settings page writes to settings.json ({"schema": 2, "values": {…}}).
# ``mode`` + ``features`` are the run-mode table (W3b). OPENAI_BASE_URL is NOT here on purpose: a
# page-settable base URL plus a key would be an exfiltration route (env/config only). A model name
# is page-settable: it picks a model at the configured endpoint, it cannot move the traffic.
SETTINGS_FILE_FIELDS = (
    "interviewer_name",
    "default_primary_language",
    "default_secondary_language",
    "default_assess_language",
    "keep_audio",
    "mode",
    "features",
    "pl_register",  # W4b (#2374): additive — a schema-2 file without them reads as before
    "pl_review",
)
# W4b: the Polish register of drafted questions (Settings.pl_register).
PL_REGISTERS = ("formal", "informal")

# ── run modes + per-feature routing (W3b: #2383 three modes, #2370 model per feature) ─────────
# ``local`` (default): every feature runs on this machine, nothing leaves it. ``cloud``: every
# feature runs on the cloud provider. ``mix``: each feature (row) is chosen. PROFILE / PREP_PROFILE
# stay as aliases (``_alias_backend``): PROFILE=api → cloud; PROFILE=local + PREP_PROFILE=api → mix
# with prep in the cloud. A choice is never silently moved: a cloud row without a usable key is
# refused (``route_problems``), never run locally instead.
MODES = ("local", "mix", "cloud")
BACKENDS = ("local", "cloud")


@dataclass(frozen=True)
class Feature:
    """One row of the run-mode table. ``kind`` = ``chat`` (a language model) or ``stt``
    (transcription); ``alias`` = the old profile setting it followed (PREP_PROFILE for prep)."""

    name: str
    kind: str
    alias: str = "profile"


# THE feature registry: adding a row is one entry here (W4 adds ``pl_wording``). Info-pack answers
# are verbatim (D26) and use no model, so they are not a row. The live cockpit's proposals stay
# lexical whatever MATCHER_ROUTE says (D16); ``matcher_llm`` is the model the llm/hybrid matcher
# uses in post-call analysis.
FEATURES: tuple[Feature, ...] = (
    Feature("prep", "chat", alias="prep_profile"),
    # W4b (#2374): the PL-only review pass over a valid prep draft. Follows PREP_PROFILE like prep;
    # default = prep's own model on either backend (local: OLLAMA_MODEL; cloud: PREP_CHAT_MODEL).
    Feature("pl_wording", "chat", alias="prep_profile"),
    Feature("analysis", "chat"),
    Feature("matcher_llm", "chat"),
    Feature("stt_live", "stt"),
    Feature("stt_posthoc", "stt"),
)
FEATURE_NAMES = tuple(f.name for f in FEATURES)
BY_FEATURE = {f.name: f for f in FEATURES}
# Setup-time features (D16): they draft the prep, never touch the interview. Their egress is
# announced per run (D12 amendment 11-26), not by ``data_leaves_machine``.
PREP_FEATURES = ("prep", "pl_wording")
# The features that process the interview itself (audio / transcript): what
# ``Settings.data_leaves_machine`` speaks of.
INTERVIEW_FEATURES = tuple(n for n in FEATURE_NAMES if n not in PREP_FEATURES)

# Cloud model lists per provider — CONFIGURED here, never fetched (no network call lists them;
# saving a key sends nothing). ``(model, context window tokens)``; the page adds a free-text
# override for anything else. The first entry is the provider's default (today's behaviour).
DEFAULT_OPENAI_STT_MODEL = "whisper-1"
CLOUD_CHAT_MODELS: dict[str, tuple[tuple[str, int], ...]] = {
    "anthropic": (("claude-sonnet-5-5", 200000), ("claude-haiku-4-5", 200000)),
    "openai": (("gpt-4o-mini", 128000), ("gpt-4o", 128000)),
}
CLOUD_STT_MODELS: tuple[str, ...] = (DEFAULT_OPENAI_STT_MODEL, "gpt-4o-transcribe")
# The faster-whisper sizes this code supports (never a distil-* model: English-only, it returns
# fluent nonsense on Polish). (size, approx. weights MB, approx. GPU MiB while loaded). The GPU
# figure for large-v3-turbo is measured (a cockpit keeps ~2.25 GB, #2381); the rest are estimates.
WHISPER_SIZES: tuple[tuple[str, int, int], ...] = (
    ("large-v3-turbo", 1620, 2250),
    ("large-v3", 3090, 4300),
    ("large-v2", 3090, 4300),
    ("medium", 1530, 2600),
    ("small", 484, 1000),
    ("base", 145, 600),
    ("tiny", 75, 450),
)
# Provider names a route reports (and the report / disclosure records).
LOCAL_CHAT_PROVIDER = "ollama"
LOCAL_STT_PROVIDER = "faster-whisper"
CLOUD_STT_PROVIDER = "openai-compatible-transcription"
# A chat model value may name its provider: ``anthropic:<model>`` / ``openai:<model>``; a bare
# model goes to Anthropic when an Anthropic key is held, else to the OpenAI-compatible endpoint
# (exactly the pre-W3b rule).
CHAT_PROVIDER_PREFIXES = {"anthropic": "anthropic", "openai": "openai-compatible"}
MAX_MODEL_CHARS = 200
_MODEL_SHAPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,%d}" % (MAX_MODEL_CHARS - 1))
# Source rank for the alias rule: a layer that sets PROFILE above the mode's layer wins.
_SOURCE_RANK = {"cli": 4, "env": 3, "settings": 2, "env_file": 1}
MAX_INTERVIEWER_NAME_CHARS = 200
# api provider → (Settings field, environment variable)
API_KEY_FIELDS: dict[str, tuple[str, str]] = {
    "anthropic": ("anthropic_api_key", "ANTHROPIC_API_KEY"),
    "openai": ("openai_api_key", "OPENAI_API_KEY"),
}
MAX_API_KEY_CHARS = 512
# a key as pasted: printable ASCII, no whitespace (a header value must not carry a line break)
_API_KEY_SHAPE = re.compile(r"[\x21-\x7e]{8,%d}" % MAX_API_KEY_CHARS)
# Where a setting's value came from (``Settings.sources``); keys add ``remembered`` / ``memory``.
ENVIRONMENT_SOURCES = frozenset({"env", "env_file"})
LOCKED_SOURCES = frozenset({"cli", "env"})  # the page shows these, never overrides them


def default_config_dir(environ: Mapping[str, str] | None = None) -> Path:
    """``SECOND_CHAIR_CONFIG_DIR`` (``environ``, then the process environment) or the default."""
    raw = (environ or {}).get(CONFIG_DIR_ENV) or os.environ.get(CONFIG_DIR_ENV) or ""
    return Path(raw.strip() or DEFAULT_CONFIG_DIR).expanduser()


class SettingsError(ValueError):
    """A setting is invalid (bad profile, non-loopback host, missing key for the api profile)."""


@dataclass
class Settings:
    profile: Profile = Profile.LOCAL

    # --- local profile ---
    ollama_base_url: str = "http://localhost:11434/v1"
    # Analyser default: qwen3:14b (D23, #965 — the 8B over-fires contradictions, precision 0.29-0.40;
    # the 14B + precision-tuned prompt drove false positives to zero at equal recall). Overridable
    # via OLLAMA_MODEL env / config for a smaller/portable model — the measured lighter fallback is
    # LIGHT_ANALYSER_MODEL (llama3.1:8b): OLLAMA_MODEL=llama3.1:8b (~4.9 GB VRAM, ~4x faster; trade
    # recorded above the constants and in agent/project.md).
    ollama_model: str = DEFAULT_ANALYSER_MODEL
    # Not a credential: Ollama on localhost ignores the value, but the OpenAI client refuses an
    # empty string. Overridable for an authenticated reverse proxy in front of it.
    ollama_token: str = "local-no-auth"
    # #2006 (measured 2026-11-20, qwen3:14b, Ollama 0.40.2): at temperature 0 the output is fixed
    # by the backend's PROMPT-CACHE state, not by a seed. A cold model and a warm one (whose cache
    # still holds the previous run's prompts) gave two different, each self-repeating, findings
    # sets on the same session; seed=42 changed no token count. Unloading the model before an
    # `analyse` batch makes every run start from the same empty cache. Off = old behaviour.
    ollama_reset_before_analyse: bool = True
    # #2012 (measured 2026-11-20, qwen3:14b, Ollama 0.40.2): the OpenAI endpoint returns a reasoning
    # model's thinking in a separate `reasoning` field (never inside `content`), and the one request
    # switch it honours is `reasoning_effort`: "none" turns thinking OFF; "low"/"medium"/"high" left
    # qwen3's thinking unchanged (no budget). Ollama's native `think` is ignored on this endpoint.
    # Empty (the default) sends NO reasoning_effort, so the request is byte-identical to before.
    ollama_reasoning_effort: str = ""
    # #2014 (measured 2026-11-20, qwen3:14b, Ollama 0.40.2): the model loads at a 4096-token
    # context and the OpenAI endpoint IGNORES options.num_ctx (only a Modelfile changes it). Real
    # analysis prompts ran ~3.4 chars/token and peaked at 2714 prompt tokens (#2006). Ollama cuts
    # an over-long prompt to the window silently and reports the CUT count as prompt_tokens, so a
    # reply whose prompt_tokens sits at (or just under) this window is flagged as truncated
    # (llm.ChatReply). Set it to the window the model actually loads with; 0 disables the check.
    # #2381: default 16384 = the default model's baked num_ctx. `analyse` also asks Ollama for the
    # model's baked num_ctx and uses the SMALLER of the two (llm.analysis_context_window), and
    # refuses before any call when a prompt cannot fit (analysis.PromptTooLong).
    ollama_context_tokens: int = DEFAULT_ANALYSER_CONTEXT_TOKENS
    stt_model: str = DEFAULT_STT_MODEL
    stt_device: str = "auto"  # auto | cuda | cpu
    stt_compute_type: str = "auto"  # auto → float16 on cuda, int8 on cpu

    # --- STT term-biasing (#976) ---
    # Prime the decoder with THIS session's expected vocabulary (question bank, job/candidate
    # nouns) and first-person ownership phrasing, so it is less likely to drop a near-homophone
    # ownership cue (measured class: "Sam zbudowałem" → "Tam zbudowałem"). Default OFF: the decode
    # path is byte-for-byte unchanged unless this is set. Local profile only (the api endpoint
    # takes no prompt hint). See stt.build_bias_prompt.
    stt_bias_prompt: bool = False
    stt_bias_max_chars: int = 120  # cap the assembled initial_prompt; Whisper keeps only its tail
    # Prepend the session's domain vocabulary (question bank + job nouns) to the ownership seeds.
    # Measured HARMFUL on the fixture (#976): the long question list drove the Polish decoder into
    # repetition loops that destroyed segments and did NOT recover the cue. Off by default; the
    # seeds-only prompt is what recovers "Sam". Left as an opt-in for further exploration only.
    stt_bias_include_vocab: bool = False

    # --- short-segment context + per-role model (#2063) — every one opt-in, default OFF ---
    # With all of these at their defaults the live decode is byte-for-byte the pre-#2063 path.
    # Context: prime a segment's decode with the tail of the SAME role's previous line (never the
    # other role's; only when that line was in the language being decoded), merged after the #976
    # bias prompt. Applied to segments shorter than ``stt_context_max_seconds`` (0 = every one).
    stt_context_prompt: bool = False
    stt_context_max_chars: int = 100  # tail kept from the previous line (cut at a word boundary)
    stt_context_max_seconds: float = 10.0
    # Model per role: empty = ``stt_model``. A different name loads a second model (both resident).
    stt_model_interviewer: str = ""
    stt_model_candidate: str = ""
    # Short or unsure segments in a bilingual session (#2063; D20 floor/primary rule untouched when
    # off). A segment is "unsure" when shorter than ``stt_language_unsure_seconds`` OR its vote is
    # below ``stt_language_unsure_prob``. ``sticky``: an unsure segment keeps its role's previous
    # language unless the vote reaches ``stt_language_sticky_override_prob``. ``rescore``: an unsure
    # segment is decoded in both session languages and the higher avg_logprob wins.
    stt_language_unsure_mode: str = "off"  # off | sticky | rescore
    stt_language_unsure_seconds: float = 6.0
    stt_language_unsure_prob: float = 0.9
    stt_language_sticky_override_prob: float = 0.98

    # --- api profile (announced, SI1) ---
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = ""
    openai_stt_model: str = ""
    anthropic_api_key: str = ""
    anthropic_model: str = ""

    # --- interview prep (D12 amendment 11-26, #2055) ---
    # Prep's own profile: None = follow ``profile``. Live STT, the live matcher and analysis keep
    # following ``profile``; only D29 drafting reads this. ``api`` reuses the api providers above
    # and their env-only keys. ``prep_chat_model`` = the API model prep drafts with (empty = the
    # api profile's own OPENAI_CHAT_MODEL / ANTHROPIC_MODEL); the local prep model is OLLAMA_MODEL.
    prep_profile: Profile | None = None
    prep_chat_model: str = ""

    # --- run mode + per-feature routes (W3b, #2383/#2370; ``route_for``) ---
    # ``mode`` "" = follow the PROFILE / PREP_PROFILE aliases. ``feature_backend``: feature →
    # local | cloud (read in ``mix`` only). ``feature_model``: "<feature>.<backend>" → model
    # (empty = today's default for that backend). Sources: "feature_backend.<f>",
    # "feature_model.<f>.<backend>".
    mode: str = ""
    feature_backend: dict[str, str] = field(default_factory=dict)
    feature_model: dict[str, str] = field(default_factory=dict)
    # #2047 (opt-in): False drafts LOCAL prep through ``OllamaProvider.without_thinking()``
    # (``reasoning_effort: "none"``). True (the default) sends exactly the request it sent before.
    # The api prep profile ignores it. Env PREP_THINKING=on|off, CLI --prep-thinking/--no-….
    prep_thinking: bool = True
    # W4b (#2374): how Polish questions address the candidate — ``formal`` (Pan/Pani, the user's
    # 12-01 default) or ``informal`` (ty); both gender-neutral where possible, never slash forms.
    # ``pl_review`` = the PL-only review pass (the ``pl_wording`` row) after a valid draft. Env
    # PREP_PL_REGISTER / PREP_PL_REVIEW, CLI --pl-register, the Settings page.
    pl_register: str = "formal"
    pl_review: bool = True
    # G32 (#2402): False = the LOCAL review pass sends ``reasoning_effort: "none"`` (thinking off)
    # while the draft keeps PREP_THINKING. True (default) = unchanged: the review follows
    # PREP_THINKING. Env PREP_PL_REVIEW_THINKING=on|off, CLI --pl-review-thinking/--no-….
    pl_review_thinking: bool = True

    # --- privacy (D18) ---
    keep_audio: bool = False
    sessions_dir: Path = field(default_factory=lambda: Path("sessions"))
    # --- workspace (D28) — jobs/<job>/{offer,job.json,interviews/<date>_<candidate>}, templates/ ---
    # Precedence --workspace > SECOND_CHAIR_WORKSPACE > config > this default; `~` is expanded.
    workspace_dir: Path = field(default_factory=lambda: Path(DEFAULT_WORKSPACE).expanduser())

    # --- server (D14) ---
    host: str = "127.0.0.1"
    port: int = 8765
    # D14 amendment: True only when SECOND_CHAIR_IN_CONTAINER=1 is in the process environment
    # (set by the image). Never from a .env file or the CLI — see CONTAINER_FLAG_ENV.
    in_container: bool = False
    # D28 cockpit children: ports [first, first + count). 0 = the workspace port + 1 (default).
    cockpit_port_first: int = 0
    cockpit_port_count: int = DEFAULT_COCKPIT_PORT_COUNT
    # W6b (#2380): the Interviews page's "abandoned" rule (see DEFAULT_ABANDONED_MAX_LINES)
    abandoned_max_lines: int = DEFAULT_ABANDONED_MAX_LINES
    abandoned_after_days: int = DEFAULT_ABANDONED_AFTER_DAYS

    # --- audio + segmentation (vendored from interview_copilot, measured there on real calls) ---
    sample_rate: int = 16000
    vad_aggressiveness: int = 2
    vad_frame_ms: int = 20
    vad_noise_window_seconds: float = 20.0
    vad_speech_rms_mult: float = 3.0  # a frame must beat 3x its channel's own noise floor
    vad_speech_min_rms: float = 0.004
    segment_silence_seconds: float = 0.9  # a pause closes a segment; a clock does not
    segment_min_seconds: float = 4.0
    segment_max_seconds: float = 30.0
    segment_max_silence_seconds: float = 2.5
    segment_preroll_seconds: float = 0.4
    segment_carryover_seconds: float = 1.5
    segment_min_speech_seconds: float = 0.5
    # #2063 (live only, opt-in): a closed segment shorter than this is HELD and joined to the same
    # role's next segment when that one starts within ``segment_merge_max_gap_seconds``; a held
    # segment is released alone after ``segment_merge_max_wait_seconds`` (the worst-case latency
    # it adds) or as soon as no speech has resumed within the gap. 0 = off (the default).
    segment_merge_short_seconds: float = 0.0
    segment_merge_max_gap_seconds: float = 1.5
    segment_merge_max_wait_seconds: float = 8.0

    # --- language handling (D20) ---
    stt_beam_size: int = 5
    stt_language_min_prob: float = 0.7  # below this, a segment stays in the primary language
    stt_detect_language: bool = True
    stt_codeswitch_mode: str = "split"  # split | rescore | off
    stt_codeswitch_scan: str = "ends"  # ends | full
    stt_codeswitch_window_seconds: float = 6.0
    stt_codeswitch_hop_seconds: float = 3.0
    stt_codeswitch_min_windows: int = 2
    stt_codeswitch_min_seconds: float = 10.0

    # --- question matcher (D16 — proposals only) ---
    matcher_route: str = "lexical"  # lexical | llm | hybrid | off
    matcher_min_confidence: float = 0.45  # below this no proposal is raised
    # #2378 (W7, D25 amendment 12-08): a saved answer's window starts at the interviewer line the
    # lexical matcher matches to the question, searched back this far from the asked-mark click;
    # no matched line in it → the click. 0 = only a line starting at the click itself.
    answer_anchor_lookback_seconds: float = 120.0
    # G45 (default 0.85, user 12-09; None = off = the W7 rule): with derived spans on, in a session
    # with asked-marks, a never-marked question whose matched interviewer line scores at or above
    # this opens an answer window as if that line had been clicked (``spans.build_timeline``).
    # Env UNMARKED_SPAN_MIN_CONFIDENCE (off | a matcher score).
    unmarked_span_min_confidence: float | None = 0.85

    # --- candidate-question info pack (D26, G10) — shown verbatim, never generated ---
    # Below this IDF cosine a candidate question shows "Not in your pack". Measured on the
    # synthetic pl+en bench (scripts/bench_info_pack.py, 43 lines): 0.35–0.36 is the plateau,
    # P 0.96 / R 0.89; the higher end is taken because a wrong section shown is the costlier error.
    info_pack_min_confidence: float = 0.36

    # --- analyser ---
    # #999 (opt-in): after a question's first call finds a contradiction, re-ask once without the
    # docs it already cites, so one found conflict cannot mask another. Off = one call per answer.
    analyse_second_pass: bool = False
    # #2066 (opt-in): an asked question with no saved span is analysed from a span DERIVED from its
    # asked-mark to the line before the next asked-mark (the D25 bound), labelled derived in the
    # report; saved spans always win. Off = the report is byte-identical to before.
    derive_unsaved_spans: bool = False
    # #2066: a derived span's findings carry this multiple of the model's confidence (0 < f < 1).
    derived_confidence_factor: float = 0.6

    # --- the Settings page (#2372) — settings.json layer, non-secret ---
    # Stored now; W6 pre-fills the consent "who informed" from it.
    interviewer_name: str = ""
    # The New job form's languages until the recruiter picks (the job form's own list, #2061).
    default_primary_language: str = "pl"
    default_secondary_language: str = "en"
    default_assess_language: str = "en"
    # Where settings.json / keys.json live (``SECOND_CHAIR_CONFIG_DIR``, else ~/.config/…).
    config_dir: Path = field(default_factory=default_config_dir)
    # field → where its value came from: cli | env | settings | env_file | remembered (keys);
    # absent = the default. Filled by ``load_settings``; the Settings page shows it.
    sources: dict[str, str] = field(default_factory=dict, repr=False, compare=False)

    @property
    def secrets(self) -> frozenset[str]:
        return frozenset({"openai_api_key", "anthropic_api_key"})

    def resolved_stt_device(self) -> str:
        """``auto`` → ``cuda`` when a CUDA device is visible to ctranslate2, else ``cpu``."""
        if self.stt_device != "auto":
            return self.stt_device
        return "cuda" if cuda_device_count() > 0 else "cpu"

    def resolved_stt_compute_type(self) -> str:
        if self.stt_compute_type != "auto":
            return self.stt_compute_type
        return "float16" if self.resolved_stt_device() == "cuda" else "int8"

    def chat_provider_name(self) -> str:
        """The analysis route's provider (``ollama`` / ``anthropic`` / ``openai-compatible``)."""
        return route_for(self, "analysis").provider

    def stt_provider_name(self, feature: str = "stt_posthoc") -> str:
        """The STT route's provider; the local one names its device (``faster-whisper[cuda]``)."""
        route = route_for(self, feature)
        if route.backend == "local":
            return f"{LOCAL_STT_PROVIDER}[{self.resolved_stt_device()}]"
        return route.provider

    def data_leaves_machine(self) -> bool:
        """Does any feature that processes the INTERVIEW (audio / transcript) run in the cloud?
        Prep is not counted: a prep run announces exactly what it sends (D12 amendment 11-26)."""
        return bool(cloud_features(self, INTERVIEW_FEATURES))

    # --- interview prep (D12 amendment 11-26) ---
    def api_key_present(self) -> bool:
        """An api provider key is held — from the environment or the Settings page (memory or
        remembered). Never switches a mode or a route."""
        return bool(self.openai_api_key or self.anthropic_api_key)

    def effective_prep_profile(self) -> Profile:
        """Prep's backend as a profile: the ``prep`` route (PREP_PROFILE / PROFILE are aliases)."""
        return Profile.API if route_for(self, "prep").backend == "cloud" else Profile.LOCAL

    def prep_api_provider_name(self) -> str:
        """The provider a cloud prep run talks to (the ``prep`` row's cloud choice)."""
        return route_for(self, "prep", backend="cloud").provider

    def prep_api_model(self) -> str:
        """The model a cloud prep run drafts with (the row's cloud model; ``PREP_CHAT_MODEL``,
        else the provider's default — today's rule)."""
        return route_for(self, "prep", backend="cloud").model

    def redacted(self) -> dict[str, Any]:
        """For logs and the UI: every field, secrets replaced by ``set``/``unset``."""
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "sources":
                continue  # bookkeeping, not a setting (the Settings page shows it per field)
            v = getattr(self, f.name)
            if f.name in self.secrets:
                out[f.name] = "set" if v else "unset"
            elif isinstance(v, Profile):
                out[f.name] = v.value
            else:
                out[f.name] = str(v) if isinstance(v, Path) else v
        return out

    def bind_hosts(self) -> frozenset[str]:
        """Hosts ``serve`` may bind (D14): loopback; plus the wildcard only under the container flag."""
        return LOOPBACK_HOSTS | CONTAINER_BIND_HOSTS if self.in_container else LOOPBACK_HOSTS

    def cockpit_ports(self) -> range:
        """D28: the ports cockpit children may bind (the workspace port itself is skipped)."""
        first = self.cockpit_port_first or self.port + 1
        return range(first, first + self.cockpit_port_count)

    def validate(self) -> None:
        if self.host not in self.bind_hosts():
            where = (
                "loopback or the container wildcard 0.0.0.0 / :: only"
                if self.in_container
                else f"loopback only; the wildcard needs {CONTAINER_FLAG_ENV}=1, set by the image"
            )
            raise SettingsError(
                f"host={self.host!r} refused: the server binds {where} (D14, SI1). "
                "Use 127.0.0.1 (set RECRUITER_COPILOT_HOST to choose the bind host)."
            )
        if self.ollama_reasoning_effort not in REASONING_EFFORTS:
            raise SettingsError(
                f"OLLAMA_REASONING_EFFORT={self.ollama_reasoning_effort!r} must be empty "
                "(model default) or one of none, low, medium, high"
            )
        if self.ollama_context_tokens < 0:
            raise SettingsError(
                f"OLLAMA_CONTEXT_TOKENS={self.ollama_context_tokens} must be >= 0 "
                "(the loaded context window; 0 disables the context truncation check)"
            )
        if not (1 <= self.port <= 65535):
            raise SettingsError(f"PORT={self.port} is out of range")
        if self.cockpit_port_count < 1:
            raise SettingsError(f"COCKPIT_PORT_COUNT={self.cockpit_port_count} must be >= 1")
        if self.abandoned_max_lines < 0 or self.abandoned_after_days < 0:
            raise SettingsError(
                f"abandoned_max_lines={self.abandoned_max_lines} / abandoned_after_days="
                f"{self.abandoned_after_days} must be >= 0"
            )
        if self.cockpit_port_first < 0 or self.cockpit_ports().stop - 1 > 65535:
            raise SettingsError(
                f"COCKPIT_PORT_FIRST={self.cockpit_port_first} / COCKPIT_PORT_COUNT="
                f"{self.cockpit_port_count}: the cockpit port range must stay within 1-65535 "
                "(0 = the workspace port + 1)"
            )
        if self.stt_device not in {"auto", "cuda", "cpu"}:
            raise SettingsError(f"STT_DEVICE={self.stt_device!r} must be auto, cuda or cpu")
        if self.stt_codeswitch_mode not in {"split", "rescore", "off"}:
            raise SettingsError(
                f"STT_CODESWITCH_MODE={self.stt_codeswitch_mode!r} must be split, rescore or off"
            )
        if self.stt_language_unsure_mode not in {"off", "sticky", "rescore"}:
            raise SettingsError(
                f"STT_LANGUAGE_UNSURE_MODE={self.stt_language_unsure_mode!r} must be off, sticky "
                "or rescore"
            )
        for name in ("stt_language_unsure_prob", "stt_language_sticky_override_prob"):
            if not (0.0 <= getattr(self, name) <= 1.0):
                raise SettingsError(f"{name.upper()}={getattr(self, name)} must be within 0..1")
        for name in (
            "stt_context_max_chars",
            "stt_context_max_seconds",
            "stt_language_unsure_seconds",
            "segment_merge_short_seconds",
            "segment_merge_max_gap_seconds",
            "segment_merge_max_wait_seconds",
            "answer_anchor_lookback_seconds",
        ):
            if getattr(self, name) < 0:
                raise SettingsError(f"{name.upper()}={getattr(self, name)} must be >= 0")
        if self.matcher_route not in {"lexical", "llm", "hybrid", "off"}:
            raise SettingsError(
                f"MATCHER_ROUTE={self.matcher_route!r} must be lexical, llm, hybrid or off"
            )
        u = self.unmarked_span_min_confidence
        if u is not None and not (self.matcher_min_confidence <= u <= 1.5):
            raise SettingsError(
                f"UNMARKED_SPAN_MIN_CONFIDENCE={u} must be off or at least MATCHER_MIN_CONFIDENCE "
                f"({self.matcher_min_confidence}) and at most 1.5 (a matcher score, G45)"
            )
        if not (0.0 <= self.info_pack_min_confidence <= 1.0):
            raise SettingsError(
                f"INFO_PACK_MIN_CONFIDENCE={self.info_pack_min_confidence} must be within 0..1 "
                "(a cosine threshold, D26)"
            )
        if not (0.0 < self.derived_confidence_factor < 1.0):
            raise SettingsError(
                f"DERIVED_CONFIDENCE_FACTOR={self.derived_confidence_factor} must be above 0 and "
                "below 1 (a derived span is less sure than a saved one, #2066)"
            )
        if self.vad_frame_ms not in {10, 20, 30}:
            raise SettingsError(
                f"VAD_FRAME_MS={self.vad_frame_ms} must be 10, 20 or 30 (webrtcvad)"
            )
        if self.pl_register not in PL_REGISTERS:
            raise SettingsError(
                f"PREP_PL_REGISTER={self.pl_register!r} must be formal (Pan/Pani) or informal (ty)"
            )
        if self.mode not in ("", *MODES):
            raise SettingsError(f"SECOND_CHAIR_MODE={self.mode!r} must be local, mix or cloud")
        for name, backend in self.feature_backend.items():
            if name not in BY_FEATURE or backend not in BACKENDS:
                raise SettingsError(
                    f"feature route {name}={backend!r}: the feature must be one of "
                    f"{', '.join(FEATURE_NAMES)} and the backend local or cloud"
                )
        for key, model in self.feature_model.items():
            name, _, backend = key.partition(".")
            if name not in BY_FEATURE or backend not in BACKENDS:
                raise SettingsError(
                    f"feature model {key!r}: use <feature>.local or <feature>.cloud "
                    f"(features: {', '.join(FEATURE_NAMES)})"
                )
            if model and not _MODEL_SHAPE.fullmatch(model):
                raise SettingsError(f"feature model {key}: not a model name")
        problems = route_problems(self)
        if problems and not self.api_key_present():
            # the pre-W3b wording for the alias forms (no key at all)
            if self.prep_profile is not Profile.API and _mode_from_alias(self):
                raise SettingsError(
                    "PROFILE=api needs OPENAI_API_KEY or ANTHROPIC_API_KEY (the environment, or "
                    "a key remembered on the workspace's Settings page — a key typed there "
                    "without 'Remember' lives only in that workspace's memory). Use "
                    "PROFILE=local to run without any key."
                )
            if self.prep_profile is Profile.API and _mode_from_alias(self):
                raise SettingsError(
                    "PREP_PROFILE=api needs OPENAI_API_KEY or ANTHROPIC_API_KEY (the "
                    "environment, or a key remembered on the workspace's Settings page). Use "
                    "PREP_PROFILE=local to draft interview prep without any key."
                )
        if problems:
            raise SettingsError(next(iter(problems.values())))


# ── routes: which backend / provider / model each feature uses (W3b) ─────────────────────────


@dataclass(frozen=True)
class Route:
    """One feature's route: ``backend`` local | cloud, the ``provider`` it talks to and the
    ``model``. ``as_record`` is what reports, drafts and the disclosure record (never a key)."""

    feature: str
    kind: str
    backend: str
    provider: str
    model: str

    def as_record(self) -> dict[str, str]:
        return {
            "feature": self.feature,
            "backend": self.backend,
            "provider": self.provider,
            "model": self.model,
        }


def _rank(source: str | None) -> int:
    return _SOURCE_RANK.get(source or "", 0)


def _alias_backend(s: Settings, feature: str) -> tuple[str, int, str]:
    """``(backend, rank, source)`` the PROFILE / PREP_PROFILE aliases give ``feature``."""
    if BY_FEATURE[feature].alias == "prep_profile" and s.prep_profile is not None:
        src = s.sources.get("prep_profile", "default")
        return ("cloud" if s.prep_profile is Profile.API else "local"), _rank(src), src
    src = s.sources.get("profile", "default")
    return ("cloud" if s.profile is Profile.API else "local"), _rank(src), src


def _alias_mode(s: Settings) -> tuple[str, int, str]:
    """The mode the aliases give (all local → local, all cloud → cloud, else mix) + its layer."""
    triples = [_alias_backend(s, f) for f in FEATURE_NAMES]
    backends = {b for b, _r, _s in triples}
    mode = backends.pop() if len(backends) == 1 else "mix"
    _b, rank, src = max(triples, key=lambda t: t[1])
    return mode, rank, src


def _mode_from_alias(s: Settings) -> bool:
    """True when the effective mode is the aliases' one: no mode set, or PROFILE / PREP_PROFILE
    set by a HIGHER layer than the mode (``PROFILE=api`` in the environment beats a mode saved on
    the Settings page; a tie goes to the mode)."""
    return not s.mode or _alias_mode(s)[1] > _rank(s.sources.get("mode"))


def effective_mode(s: Settings) -> str:
    """``local`` | ``mix`` | ``cloud`` — the mode this process runs in."""
    return _alias_mode(s)[0] if _mode_from_alias(s) else s.mode


def mode_source(s: Settings) -> str:
    """Where the effective mode came from (cli | env | settings | env_file | default)."""
    if _mode_from_alias(s):
        return _alias_mode(s)[2]
    return s.sources.get("mode", "default")


def _backend_choice(s: Settings, feature: str) -> tuple[str, str]:
    """``(backend, source)`` for ``feature``: the mode's, or (mix) the row's / the alias's."""
    mode = effective_mode(s)
    if mode != "mix":
        return mode, mode_source(s)
    alias, alias_rank, alias_src = _alias_backend(s, feature)
    chosen = s.feature_backend.get(feature)
    src = s.sources.get(f"feature_backend.{feature}", "default")
    if chosen and _rank(src) >= alias_rank:
        return chosen, src
    return alias, alias_src


def backend_for(s: Settings, feature: str) -> str:
    return _backend_choice(s, feature)[0]


def backend_source(s: Settings, feature: str) -> str:
    return _backend_choice(s, feature)[1]


def model_source(s: Settings, feature: str, backend: str) -> str:
    return s.sources.get(f"feature_model.{feature}.{backend}", "default")


def split_chat_model(value: str) -> tuple[str | None, str]:
    """``anthropic:<m>`` / ``openai:<m>`` → (provider, m); anything else → (None, value)."""
    head, sep, rest = value.partition(":")
    if sep and head in CHAT_PROVIDER_PREFIXES and rest:
        return CHAT_PROVIDER_PREFIXES[head], rest
    return None, value


def default_model(s: Settings, feature: str, backend: str) -> str:
    """Today's model for ``feature`` on ``backend`` (the table only makes it changeable):
    local chat = OLLAMA_MODEL, local STT = STT_MODEL; cloud chat = PREP_CHAT_MODEL (prep) or the
    Anthropic / OpenAI chat model by which key is held; cloud STT = OPENAI_STT_MODEL / whisper-1."""
    kind = BY_FEATURE[feature].kind
    if backend == "local":
        return s.ollama_model if kind == "chat" else s.stt_model
    if kind == "stt":
        return s.openai_stt_model or DEFAULT_OPENAI_STT_MODEL
    if feature in PREP_FEATURES and s.prep_chat_model:
        return s.prep_chat_model
    if s.anthropic_api_key:
        return s.anthropic_model or DEFAULT_ANTHROPIC_MODEL
    return s.openai_chat_model or DEFAULT_OPENAI_CHAT_MODEL


def route_backend(provider: str) -> str:
    """The backend a provider name means: ``local`` (Ollama / faster-whisper), ``cloud`` (an
    Anthropic / OpenAI-compatible endpoint), ``""`` (unknown — a stub)."""
    if provider.startswith((LOCAL_CHAT_PROVIDER, LOCAL_STT_PROVIDER)):
        return "local"
    if provider in ("anthropic", "openai-compatible", CLOUD_STT_PROVIDER):
        return "cloud"
    return ""


def route_for(s: Settings, feature: str, backend: str | None = None) -> Route:
    """THE routing function (W3b): ``feature``'s backend (or the one given), provider and model."""
    f = BY_FEATURE[feature]
    backend = backend or backend_for(s, feature)
    model = s.feature_model.get(f"{feature}.{backend}") or default_model(s, feature, backend)
    if backend == "local":
        provider = LOCAL_CHAT_PROVIDER if f.kind == "chat" else LOCAL_STT_PROVIDER
    elif f.kind == "stt":
        provider = CLOUD_STT_PROVIDER
    else:
        named, model = split_chat_model(model)
        provider = named or ("anthropic" if s.anthropic_api_key else "openai-compatible")
    return Route(feature, f.kind, backend, provider, model)


def routes(s: Settings) -> dict[str, Route]:
    return {name: route_for(s, name) for name in FEATURE_NAMES}


def feature_in_use(s: Settings, feature: str) -> bool:
    """``matcher_llm`` is used only when MATCHER_ROUTE is llm or hybrid; the rest always."""
    return feature != "matcher_llm" or s.matcher_route in ("llm", "hybrid")


def cloud_features(s: Settings, names: tuple[str, ...] = FEATURE_NAMES) -> list[str]:
    """The features (of ``names``) in use that run in the cloud, in registry order."""
    return [n for n in names if feature_in_use(s, n) and backend_for(s, n) == "cloud"]


def route_problem(s: Settings, feature: str, backend: str | None = None) -> str | None:
    """Why ``feature``'s cloud route cannot run (no usable key), or None. Never falls back."""
    r = route_for(s, feature, backend)
    if r.backend == "local":
        return None
    if r.kind == "stt":
        if s.openai_api_key:
            return None
        if s.anthropic_api_key:
            return (
                f"{feature} is set to run in the cloud, but cloud transcription needs an "
                "OpenAI-compatible key (OPENAI_API_KEY, or one on the Settings page) — Anthropic "
                f"has no transcription endpoint. Add an OpenAI key, or run {feature} locally"
            )
        return (
            f"{feature} is set to run in the cloud, but cloud transcription needs an "
            "OpenAI-compatible key (OPENAI_API_KEY, or one on the Settings page). Add one, or "
            f"run {feature} locally"
        )
    held = s.anthropic_api_key if r.provider == "anthropic" else s.openai_api_key
    if held:
        return None
    var = "ANTHROPIC_API_KEY" if r.provider == "anthropic" else "OPENAI_API_KEY"
    return (
        f"{feature} is set to run in the cloud on {r.provider}, but no {r.provider} key is held "
        f"({var}, or one on the Settings page). Add one, or run {feature} locally"
    )


def route_problems(s: Settings) -> dict[str, str]:
    """feature → refusal, for every feature in use whose cloud route has no usable key."""
    out: dict[str, str] = {}
    for name in FEATURE_NAMES:
        if feature_in_use(s, name) and (problem := route_problem(s, name)):
            out[name] = problem
    return out


def settings_for(s: Settings, feature: str, backend: str | None = None) -> Settings:
    """A copy of ``s`` that IS ``feature``'s route for the D12 builders (``llm.
    build_chat_provider`` / ``stt.build_stt_provider``): ``profile`` = the backend, the model
    fields = the route's model, and only the route provider's key on a cloud chat copy. The one
    generalisation of the old ``dataclasses.replace(settings, …)`` pattern (W3b)."""
    r = route_for(s, feature, backend)
    ch: dict[str, Any] = {
        "profile": Profile.API if r.backend == "cloud" else Profile.LOCAL,
        "prep_profile": None,
        "mode": r.backend,
        "feature_backend": {},
        "feature_model": {},
        "sources": {},
    }
    if r.kind == "chat":
        if r.backend == "local":
            ch["ollama_model"] = r.model
        elif r.provider == "anthropic":
            ch["anthropic_model"] = r.model
        else:
            ch["openai_chat_model"] = r.model
            ch["anthropic_api_key"] = ""  # the OpenAI-compatible route: never the Claude key
    elif r.backend == "local":
        ch["stt_model"] = r.model
    else:
        ch["openai_stt_model"] = r.model
    # G32 (opt-in): the local PL review pass without thinking while the draft keeps it. Every
    # builder of the pl_wording chat (CLI, workspace, eval) goes through this copy.
    if feature == "pl_wording" and r.backend == "local" and not s.pl_review_thinking:
        ch["ollama_reasoning_effort"] = "none"
    return replace(s, **ch)


def route_flag_args(s: Settings) -> list[str]:
    """The EFFECTIVE mode and routes as ``serve`` flags, so a cockpit child runs exactly the
    routes of the workspace home that opened it (like ``stt_flag_args``). Model names only."""
    mode = effective_mode(s)
    out = ["--mode", mode]
    for name in FEATURE_NAMES:
        if mode == "mix":
            out += ["--feature-backend", f"{name}={backend_for(s, name)}"]
        for backend in BACKENDS:
            model = s.feature_model.get(f"{name}.{backend}")
            if model:
                out += ["--feature-model", f"{name}.{backend}={model}"]
    return out


def parse_feature_pairs(pairs: list[str] | None, what: str) -> dict[str, str]:
    """CLI ``--feature-backend prep=cloud`` / ``--feature-model prep.cloud=<model>`` → dict."""
    out: dict[str, str] = {}
    for raw in pairs or []:
        key, sep, value = str(raw).partition("=")
        if not sep or not key.strip():
            raise SettingsError(f"--{what} {raw!r}: use NAME=VALUE")
        out[key.strip()] = value.strip()
    return out


# #2063's opt-in STT settings, also ``serve`` flags (#2048 F5): the flag is the env name in
# kebab case (STT_CONTEXT_PROMPT → --stt-context-prompt), same precedence (CLI > env > config >
# default), same defaults. The workspace home passes the effective values to each cockpit child.
STT_SERVE_FIELDS = (
    "stt_context_prompt",
    "stt_context_max_chars",
    "stt_context_max_seconds",
    "stt_model_interviewer",
    "stt_model_candidate",
    "stt_language_unsure_mode",
    "stt_language_unsure_seconds",
    "stt_language_unsure_prob",
    "stt_language_sticky_override_prob",
    "segment_merge_short_seconds",
    "segment_merge_max_gap_seconds",
    "segment_merge_max_wait_seconds",
)


def stt_flag_args(settings: Settings) -> list[str]:
    """``settings``' EFFECTIVE #2063 STT values as ``serve`` flags (bools as ``--x`` /
    ``--no-x``), so a cockpit child never disagrees with the workspace home that opened it."""
    out: list[str] = []
    for name in STT_SERVE_FIELDS:
        flag = "--" + name.replace("_", "-")
        value = getattr(settings, name)
        if isinstance(value, bool):
            out.append(flag if value else "--no-" + flag[2:])
        else:
            out += [flag, str(value)]
    return out


# Environment variable → field. Kept explicit so the .env.example and this table can be diffed.
ENV_MAP: dict[str, str] = {
    "PROFILE": "profile",
    "OLLAMA_BASE_URL": "ollama_base_url",
    "OLLAMA_MODEL": "ollama_model",
    "OLLAMA_TOKEN": "ollama_token",
    "OLLAMA_RESET_BEFORE_ANALYSE": "ollama_reset_before_analyse",
    "OLLAMA_REASONING_EFFORT": "ollama_reasoning_effort",
    "OLLAMA_CONTEXT_TOKENS": "ollama_context_tokens",
    "STT_MODEL": "stt_model",
    "STT_DEVICE": "stt_device",
    "STT_COMPUTE_TYPE": "stt_compute_type",
    "STT_BIAS_PROMPT": "stt_bias_prompt",
    "STT_BIAS_MAX_CHARS": "stt_bias_max_chars",
    "STT_BIAS_INCLUDE_VOCAB": "stt_bias_include_vocab",
    "STT_CONTEXT_PROMPT": "stt_context_prompt",  # #2063 (opt-in)
    "STT_CONTEXT_MAX_CHARS": "stt_context_max_chars",
    "STT_CONTEXT_MAX_SECONDS": "stt_context_max_seconds",
    "STT_MODEL_INTERVIEWER": "stt_model_interviewer",
    "STT_MODEL_CANDIDATE": "stt_model_candidate",
    "STT_LANGUAGE_UNSURE_MODE": "stt_language_unsure_mode",
    "STT_LANGUAGE_UNSURE_SECONDS": "stt_language_unsure_seconds",
    "STT_LANGUAGE_UNSURE_PROB": "stt_language_unsure_prob",
    "STT_LANGUAGE_STICKY_OVERRIDE_PROB": "stt_language_sticky_override_prob",
    "SEGMENT_MERGE_SHORT_SECONDS": "segment_merge_short_seconds",
    "SEGMENT_MERGE_MAX_GAP_SECONDS": "segment_merge_max_gap_seconds",
    "SEGMENT_MERGE_MAX_WAIT_SECONDS": "segment_merge_max_wait_seconds",
    "OPENAI_API_KEY": "openai_api_key",
    "OPENAI_BASE_URL": "openai_base_url",
    "OPENAI_CHAT_MODEL": "openai_chat_model",
    "OPENAI_STT_MODEL": "openai_stt_model",
    "ANTHROPIC_API_KEY": "anthropic_api_key",
    "ANTHROPIC_MODEL": "anthropic_model",
    "PREP_PROFILE": "prep_profile",  # D12 amendment 11-26: empty = follow PROFILE
    "PREP_CHAT_MODEL": "prep_chat_model",
    "PREP_THINKING": "prep_thinking",  # #2047 opt-in: off = local drafts with thinking off
    "PREP_PL_REGISTER": "pl_register",  # W4b (#2374): formal (default) | informal
    "PREP_PL_REVIEW": "pl_review",  # W4b: on (default) | off — the PL-only review pass
    "PREP_PL_REVIEW_THINKING": "pl_review_thinking",  # G32: on (default) | off — review thinking
    "SECOND_CHAIR_MODE": "mode",  # W3b: local | mix | cloud (empty = follow PROFILE aliases)
    "KEEP_AUDIO": "keep_audio",
    "SESSIONS_DIR": "sessions_dir",
    "SECOND_CHAIR_WORKSPACE": "workspace_dir",  # D28
    # The bind host is set with our own namespaced var. Bare ``HOST`` is consulted only as a
    # fallback and only when it parses as an address (see ``_resolve_host_from_env``): conda's
    # compiler activation exports ``HOST=x86_64-conda-linux-gnu``, which is not a bind address.
    "RECRUITER_COPILOT_HOST": "host",
    "PORT": "port",
    "COCKPIT_PORT_FIRST": "cockpit_port_first",  # D28 children; compose publishes this range
    "COCKPIT_PORT_COUNT": "cockpit_port_count",
    "SAMPLE_RATE": "sample_rate",
    "VAD_AGGRESSIVENESS": "vad_aggressiveness",
    "VAD_FRAME_MS": "vad_frame_ms",
    "SEGMENT_MAX_SECONDS": "segment_max_seconds",
    "SEGMENT_SILENCE_SECONDS": "segment_silence_seconds",
    "STT_BEAM_SIZE": "stt_beam_size",
    "STT_LANGUAGE_MIN_PROB": "stt_language_min_prob",
    "STT_DETECT_LANGUAGE": "stt_detect_language",
    "STT_CODESWITCH_MODE": "stt_codeswitch_mode",
    "MATCHER_ROUTE": "matcher_route",
    "MATCHER_MIN_CONFIDENCE": "matcher_min_confidence",
    "ANSWER_ANCHOR_LOOKBACK_SECONDS": "answer_anchor_lookback_seconds",
    "UNMARKED_SPAN_MIN_CONFIDENCE": "unmarked_span_min_confidence",  # G45: 0.85 (default) | off | score
    "ABANDONED_MAX_LINES": "abandoned_max_lines",  # W6b (#2380), G42: the Interviews page rule
    "ABANDONED_AFTER_DAYS": "abandoned_after_days",
    "INFO_PACK_MIN_CONFIDENCE": "info_pack_min_confidence",
    "ANALYSE_SECOND_PASS": "analyse_second_pass",
    "DERIVE_UNSAVED_SPANS": "derive_unsaved_spans",
    "DERIVED_CONFIDENCE_FACTOR": "derived_confidence_factor",
}

# Fields coerced from their string env form. Everything else stays a string.
_INT_FIELDS = frozenset(
    {
        "port",
        "cockpit_port_first",
        "cockpit_port_count",
        "sample_rate",
        "vad_aggressiveness",
        "vad_frame_ms",
        "stt_beam_size",
        "stt_codeswitch_min_windows",
        "stt_bias_max_chars",
        "stt_context_max_chars",
        "ollama_context_tokens",
        "abandoned_max_lines",
        "abandoned_after_days",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "stt_language_min_prob",
        "matcher_min_confidence",
        "answer_anchor_lookback_seconds",
        "info_pack_min_confidence",
        "derived_confidence_factor",
        "segment_max_seconds",
        "segment_silence_seconds",
        "segment_min_seconds",
        "segment_max_silence_seconds",
        "segment_preroll_seconds",
        "segment_carryover_seconds",
        "segment_min_speech_seconds",
        "vad_noise_window_seconds",
        "vad_speech_rms_mult",
        "vad_speech_min_rms",
        "stt_codeswitch_window_seconds",
        "stt_codeswitch_hop_seconds",
        "stt_codeswitch_min_seconds",
        "stt_context_max_seconds",
        "stt_language_unsure_seconds",
        "stt_language_unsure_prob",
        "stt_language_sticky_override_prob",
        "segment_merge_short_seconds",
        "segment_merge_max_gap_seconds",
        "segment_merge_max_wait_seconds",
    }
)
_BOOL_FIELDS = frozenset(
    {
        "keep_audio",
        "stt_context_prompt",
        "stt_detect_language",
        "stt_bias_prompt",
        "stt_bias_include_vocab",
        "ollama_reset_before_analyse",
        "analyse_second_pass",
        "derive_unsaved_spans",
        "prep_thinking",
        "pl_review",
        "pl_review_thinking",
    }
)

_TRUE = {"1", "true", "yes", "on"}


# W3b per-feature environment variables, generated from the registry (one row = one entry):
# SECOND_CHAIR_BACKEND_<FEATURE>=local|cloud (read in mix), SECOND_CHAIR_LOCAL_MODEL_<FEATURE>,
# SECOND_CHAIR_CLOUD_MODEL_<FEATURE> (a chat cloud model may be anthropic:<m> / openai:<m>).
def feature_env_vars(feature: str) -> dict[str, str]:
    """env variable → the key it sets (``backend`` or ``<backend>`` for a model)."""
    up = feature.upper()
    return {
        f"SECOND_CHAIR_BACKEND_{up}": "backend",
        f"SECOND_CHAIR_LOCAL_MODEL_{up}": "local",
        f"SECOND_CHAIR_CLOUD_MODEL_{up}": "cloud",
    }


def _coerce(name: str, raw: Any) -> Any:
    if raw is None:
        return None
    if name == "profile":
        try:
            return raw if isinstance(raw, Profile) else Profile(str(raw).strip().lower())
        except ValueError as e:
            raise SettingsError(f"PROFILE={raw!r} must be 'local' or 'api'") from e
    if name == "prep_profile":
        try:
            return raw if isinstance(raw, Profile) else Profile(str(raw).strip().lower())
        except ValueError as e:
            raise SettingsError(
                f"PREP_PROFILE={raw!r} must be 'local' or 'api' (or empty: follow PROFILE)"
            ) from e
    if name in _BOOL_FIELDS:
        return raw if isinstance(raw, bool) else str(raw).strip().lower() in _TRUE
    if name in _INT_FIELDS:
        return int(raw)
    if name in _FLOAT_FIELDS:
        return float(raw)
    if name == "unmarked_span_min_confidence":  # G45: off / empty / none = the W7 rule
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        text = str(raw).strip().lower()
        if text in {"", "off", "none", "no", "false"}:
            return None
        try:
            return float(text)
        except ValueError as e:
            raise SettingsError(
                f"UNMARKED_SPAN_MIN_CONFIDENCE={raw!r} must be off or a number"
            ) from e
    if name == "sessions_dir":
        return Path(raw)
    if name == "workspace_dir":
        return Path(str(raw).strip()).expanduser()
    if name in ("ollama_reasoning_effort", "mode", "pl_register"):
        return str(raw).strip().lower()
    if name in ("feature_backend", "feature_model"):
        if not isinstance(raw, dict):
            raise SettingsError(f"{name} must be a mapping")
        lower = name == "feature_backend"
        return {
            str(k).strip(): (str(v).strip().lower() if lower else str(v).strip())
            for k, v in raw.items()
        }
    return str(raw).strip() if isinstance(raw, str) else raw


def read_env_file(path: Path) -> dict[str, str]:
    """Minimal ``KEY=value`` parser (comments, blanks, optional quotes). Never overrides os.environ."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #", 1)[0].strip()  # trailing comment
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def _looks_like_bind_address(value: str) -> bool:
    """True when ``value`` is a usable bind host: a literal IP address, or ``localhost``.

    Deliberately narrow. Conda's compiler activation exports ``HOST=x86_64-conda-linux-gnu``
    (a build triple, not an address); a hostname like ``example.com`` is likewise not an address.
    Both read as "not a bind address" so bare ``HOST`` from the shell can be ignored rather than
    mistaken for a bind target.
    """
    if value == "localhost":
        return True
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def _env_then_file(var: str, env: dict[str, str], file_vars: dict[str, str]) -> str | None:
    """Resolve one variable with environ > env_file precedence (empty env value falls through)."""
    raw = env.get(var)
    if raw is None or raw == "":
        raw = file_vars.get(var) or None
    return raw


# ── the settings file + remembered keys (#2372) ─────────────────────────────────────────────


def private_dir(path: Path) -> Path:
    """``path`` as a 0700 folder: created with that mode (never wider, whatever the umask), or
    tightened to it when it already exists wider — BEFORE any file is written into it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise SettingsError(f"{path} is not a folder") from None
        if st.st_mode & 0o077:
            os.chmod(path, 0o700)
            logger.info("tightened %s to 0700 before writing into it", path)
    return path


def write_private_json(path: Path, data: dict[str, Any]) -> None:
    """Atomic write with 0600 FROM THE START: a temp file created ``O_EXCL`` at mode 0600 in the
    same 0700 folder, written, fsynced, then renamed over ``path`` — never chmod after a write."""
    private_dir(path.parent)
    tmp = path.parent / f".{path.name}.{_secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_private_json(path: Path, what: str, *, owner_only: bool) -> dict[str, Any] | None:
    """The JSON object in ``path``, or None (absent, unreadable, not ours, or — ``owner_only`` —
    readable by others). A refusal is logged WITHOUT any of the file's text."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as e:
        logger.warning("%s %s not read (%s)", what, path, type(e).__name__)
        return None
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        st = os.fstat(fh.fileno())
        if owner_only and (st.st_mode & 0o077 or st.st_uid != os.getuid()):
            logger.warning(
                "%s %s refused: it must belong to you with mode 0600 (now %s) — Forget the key "
                "on the Settings page and enter it again",
                what,
                path,
                oct(st.st_mode & 0o777),
            )
            return None
        try:
            data = json.load(fh)
        except (ValueError, UnicodeDecodeError) as e:
            logger.warning("%s %s ignored: not valid JSON (%s)", what, path, type(e).__name__)
            return None
    if not isinstance(data, dict):
        logger.warning("%s %s ignored: not a JSON object", what, path)
        return None
    return data


def _clean_file_value(name: str, value: Any) -> Any:
    """One settings.json value, checked; raises ValueError (message names no value)."""
    if name in ("keep_audio", "pl_review"):
        if not isinstance(value, bool):
            raise ValueError("must be true or false")
        return value
    if name == "pl_register":
        if value not in PL_REGISTERS:
            raise ValueError("must be formal or informal")
        return value
    if name == "mode":
        if value not in MODES:
            raise ValueError("must be local, mix or cloud")
        return value
    if name == "features":
        return clean_features(value)
    if not isinstance(value, str):
        raise ValueError("must be text")
    value = value.strip()
    if name == "interviewer_name":
        if len(value) > MAX_INTERVIEWER_NAME_CHARS or any(ord(c) < 32 for c in value):
            raise ValueError("too long or has control characters")
        return value
    # the default session languages: "" (none — secondary / assessed only) or a listed code
    if value and not languages.is_supported(value):
        raise ValueError("not a language of the job form's list")
    if name == "default_primary_language" and not value:
        raise ValueError("the main language cannot be empty")
    return value


def clean_model(value: object) -> str:
    """A model name as stored / typed: text, ≤ 200 characters, no spaces or control characters
    (``anthropic:``/``openai:`` prefixes allowed); "" = the default. Raises ValueError."""
    if not isinstance(value, str):
        raise ValueError("a model name must be text")
    value = value.strip()
    if value and not _MODEL_SHAPE.fullmatch(value):
        raise ValueError("not a model name (letters, digits and . _ : / @ + - only)")
    return value


def clean_features(value: object) -> dict[str, dict[str, str]]:
    """The settings file's ``features`` table: {feature: {backend?, local?, cloud?}} (each a
    known feature; backend local | cloud; local / cloud = model names). Raises ValueError."""
    if not isinstance(value, dict):
        raise ValueError("must be an object of features")
    out: dict[str, dict[str, str]] = {}
    for name, row in value.items():
        if name not in BY_FEATURE or not isinstance(row, dict):
            raise ValueError(f"unknown feature {name!r}")
        clean: dict[str, str] = {}
        for key, v in row.items():
            if key == "backend":
                if v not in BACKENDS:
                    raise ValueError(f"{name}: backend must be local or cloud")
                clean[key] = v
            elif key in BACKENDS:
                if m := clean_model(v):
                    clean[key] = m
            else:
                raise ValueError(f"{name}: unknown key {key!r}")
        out[name] = clean
    return out


def read_settings_file(config_dir: Path) -> dict[str, Any]:
    """The settings.json values (``SETTINGS_FILE_FIELDS`` only; anything else, a bad value or a
    newer schema's unknown field is skipped with a warning — the app still starts). Schema 1
    (before W3b) reads as is: it simply has no ``mode`` / ``features``."""
    data = _read_private_json(config_dir / SETTINGS_FILE, "settings file", owner_only=False)
    if data is None:
        return {}
    schema = data.get("schema")
    if schema not in (1, SETTINGS_SCHEMA):
        logger.warning(
            "settings file %s has schema %r (this version reads %d): known fields only",
            config_dir / SETTINGS_FILE,
            schema,
            SETTINGS_SCHEMA,
        )
    raw = data.get("values")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for name, value in raw.items():
        if name not in SETTINGS_FILE_FIELDS:
            logger.warning("settings file: unknown field %r ignored", name)
            continue
        try:
            out[name] = _clean_file_value(name, value)
        except ValueError as e:
            logger.warning("settings file: %s ignored (%s)", name, e)
    return out


def write_settings_file(config_dir: Path, values: dict[str, Any]) -> Path:
    """Replace settings.json with ``values`` (``SETTINGS_FILE_FIELDS`` only), schema-tagged."""
    unknown = set(values) - set(SETTINGS_FILE_FIELDS)
    if unknown:
        raise SettingsError(f"not a settings-file field: {sorted(unknown)}")
    path = config_dir / SETTINGS_FILE
    write_private_json(path, {"schema": SETTINGS_SCHEMA, "values": values})
    return path


def read_remembered_keys(config_dir: Path) -> dict[str, str]:
    """provider → key from keys.json (0600, ours, no symlink — else nothing, with a warning)."""
    data = _read_private_json(config_dir / KEYS_FILE, "remembered-keys file", owner_only=True)
    if data is None:
        return {}
    raw = data.get("keys")
    if not isinstance(raw, dict):
        return {}
    return {
        p: v
        for p, v in raw.items()
        if p in API_KEY_FIELDS and isinstance(v, str) and _API_KEY_SHAPE.fullmatch(v)
    }


def write_remembered_keys(config_dir: Path, keys: dict[str, str]) -> None:
    """keys.json = ``keys`` (0600, atomic); no key left → the file is deleted."""
    path = config_dir / KEYS_FILE
    if not keys:
        path.unlink(missing_ok=True)
        return
    write_private_json(path, {"schema": KEYS_SCHEMA, "keys": dict(sorted(keys.items()))})


def api_key_shape_ok(value: str) -> bool:
    """A key as pasted: 8–512 printable ASCII characters, no whitespace or line break."""
    return bool(_API_KEY_SHAPE.fullmatch(value))


def api_key_env(settings: Settings, base: Mapping[str, str]) -> dict[str, str]:
    """``base`` (a child's environment) with the EFFECTIVE api keys: a held key under its env
    variable, an unheld one removed. The ONLY way a key reaches a cockpit child — never argv."""
    env = dict(base)
    for field_name, var in API_KEY_FIELDS.values():
        key = getattr(settings, field_name)
        if key:
            env[var] = key
        else:
            env.pop(var, None)
    return env


class KeyStore:
    """The api keys a workspace holds (#2372, D12 amendment proposed).

    Source per provider: ``env`` (environment or config/.env — always wins; the page cannot
    change it), ``remembered`` (keys.json), ``memory`` (typed on the page without "Remember":
    this process only, gone after a restart) or None. The effective key lives on ``settings``
    (``anthropic_api_key`` / ``openai_api_key``), so every reader — the "Draft with" picker, the
    prep providers, the cockpit children's environment — sees a change at once. Setting a key
    never switches a profile. The policy checks (env-locked, shape) are the caller's."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.source: dict[str, str | None] = {}
        for provider, (field_name, _var) in API_KEY_FIELDS.items():
            src = settings.sources.get(field_name)
            if not getattr(settings, field_name):
                self.source[provider] = None
            elif src == "remembered":
                self.source[provider] = "remembered"
            else:  # environment, config/.env, or set in code (tests): not the page's to change
                self.source[provider] = "env"

    @property
    def config_dir(self) -> Path:
        return self.settings.config_dir

    def env_locked(self, provider: str) -> bool:
        return self.source[provider] == "env"

    def view(self) -> dict[str, dict[str, Any]]:
        """``set`` / ``source`` per provider — never the key."""
        return {
            p: {
                "set": self.source[p] is not None,
                "source": self.source[p],
                "remembered": self.source[p] == "remembered",
                "env_var": var,
            }
            for p, (_f, var) in API_KEY_FIELDS.items()
        }

    def _write(self, provider: str, key: str | None) -> None:
        held = read_remembered_keys(self.config_dir)
        if key is None:
            if provider not in held:
                return
            held.pop(provider)
        else:
            held[provider] = key
        write_remembered_keys(self.config_dir, held)

    def put(self, provider: str, key: str, remember: bool) -> None:
        """A new key: kept in memory; ``remember`` → also keys.json. Without it any remembered
        copy of this provider's key is removed (the tick says what is on disk)."""
        self._write(provider, key if remember else None)
        setattr(self.settings, API_KEY_FIELDS[provider][0], key)
        self.settings.sources[API_KEY_FIELDS[provider][0]] = "remembered" if remember else "memory"
        self.source[provider] = "remembered" if remember else "memory"

    def remember(self, provider: str, on: bool) -> None:
        """The tick alone, for the key already held: write it to / remove it from keys.json."""
        key = getattr(self.settings, API_KEY_FIELDS[provider][0])
        self._write(provider, key if on else None)
        self.settings.sources[API_KEY_FIELDS[provider][0]] = "remembered" if on else "memory"
        self.source[provider] = "remembered" if on else "memory"

    def forget(self, provider: str) -> None:
        """Gone from memory and from keys.json (the file is deleted when no key is left)."""
        self._write(provider, None)
        setattr(self.settings, API_KEY_FIELDS[provider][0], "")
        self.settings.sources.pop(API_KEY_FIELDS[provider][0], None)
        self.source[provider] = None


def load_settings(
    overrides: dict[str, Any] | None = None,
    env_file: Path | None = None,
    environ: dict[str, str] | None = None,
    config_dir: Path | None = None,
) -> Settings:
    """Build ``Settings`` with precedence **overrides (CLI) > environ > settings file (the
    Settings page's ``settings.json``) > env_file > defaults**; ``Settings.sources`` records which
    layer each field came from.

    ``overrides`` keys are field names (``{"profile": "api"}``); ``None`` values are ignored so a
    CLI parser can pass its whole namespace. ``environ`` defaults to ``os.environ``.
    ``config_dir`` defaults to ``SECOND_CHAIR_CONFIG_DIR`` / ``~/.config/second-chair``. An api
    key not in the environment / env_file is taken from the remembered-keys file there.

    The bind host is read from ``RECRUITER_COPILOT_HOST`` first. Bare ``HOST`` is consulted only as
    a fallback and only when it parses as an address (D14 still refuses a non-loopback one); any
    other ``HOST`` value (e.g. conda's ``x86_64-conda-linux-gnu``) is ignored with one INFO line so
    ``serve`` starts on a conda shell instead of mistaking the build triple for a bind address.
    """
    env = os.environ if environ is None else environ
    file_vars = read_env_file(env_file) if env_file else {}
    cfg_dir = Path(config_dir).expanduser() if config_dir else default_config_dir(env)
    page_values = read_settings_file(cfg_dir)
    values: dict[str, Any] = {"config_dir": cfg_dir}
    sources: dict[str, str] = {}
    for var, name in ENV_MAP.items():
        raw = env.get(var)
        if raw is not None and raw != "":
            values[name], sources[name] = _coerce(name, raw), "env"
        elif name in page_values:
            values[name], sources[name] = page_values[name], "settings"
        elif file_vars.get(var):
            values[name], sources[name] = _coerce(name, file_vars[var]), "env_file"
    for name, value in page_values.items():
        if name == "features":
            continue  # the routing table: per feature below
        if name not in values:  # a page-only field (no environment variable)
            values[name], sources[name] = value, "settings"
    # W3b per-feature routes, layer by layer (env_file < settings file < environment < CLI)
    backends: dict[str, str] = {}
    models: dict[str, str] = {}

    def put(feature: str, key: str, value: str, src: str) -> None:
        if key == "backend":
            backends[feature] = value.strip().lower()
            sources[f"feature_backend.{feature}"] = src
        elif value.strip():
            models[f"{feature}.{key}"] = value.strip()
            sources[f"feature_model.{feature}.{key}"] = src

    page_features = page_values.get("features") or {}
    for feature in FEATURE_NAMES:
        for var, key in feature_env_vars(feature).items():
            if file_vars.get(var):
                put(feature, key, file_vars[var], "env_file")
        for key, value in page_features.get(feature, {}).items():
            put(feature, key, value, "settings")
        for var, key in feature_env_vars(feature).items():
            if env.get(var):
                put(feature, key, env[var], "env")
    values["feature_backend"], values["feature_model"] = backends, models
    remembered = read_remembered_keys(cfg_dir)
    for provider, (field_name, _var) in API_KEY_FIELDS.items():
        if field_name not in values and provider in remembered:
            values[field_name], sources[field_name] = remembered[provider], "remembered"
    # Fallback: bare HOST is honored only when RECRUITER_COPILOT_HOST did not set the host and the
    # value looks like a bind address. D14 is left to validate() — HOST=0.0.0.0 is still refused.
    if "host" not in values:
        raw_host = _env_then_file("HOST", env, file_vars)
        if raw_host is not None:
            raw_host = _coerce("host", raw_host)
            if _looks_like_bind_address(raw_host):
                values["host"] = raw_host
                sources["host"] = "env" if env.get("HOST") else "env_file"
            else:
                logger.info(
                    "ignoring HOST=%r from the environment: it is not a bind address "
                    "(set RECRUITER_COPILOT_HOST to choose the bind host); "
                    "using the default loopback host",
                    raw_host,
                )
    # D14 container flag: the process environment only, and only the exact value "1".
    values["in_container"] = env.get(CONTAINER_FLAG_ENV, "").strip() == "1"
    for name, raw in (overrides or {}).items():
        if raw is not None:
            if name not in {f.name for f in fields(Settings)}:
                raise SettingsError(f"unknown setting {name!r}")
            if name == "in_container":
                raise SettingsError(
                    f"in_container is set by {CONTAINER_FLAG_ENV}=1 in the environment only (D14)"
                )
            if name == "sources":
                raise SettingsError("sources is bookkeeping, not a setting")
            if name in ("feature_backend", "feature_model"):  # merged per feature (W3b)
                prefix = name
                for key, value in _coerce(name, raw).items():
                    values[name] = {**values[name], key: value}
                    sources[f"{prefix}.{key}"] = "cli"
                continue
            values[name] = _coerce(name, raw)
            sources[name] = "cli"
    # G53: the G45 default (0.85) must never block load. Not set by any layer, it is
    # max(default, MATCHER_MIN_CONFIDENCE) — a matched line exists only at or above the matcher
    # threshold anyway. An explicitly set value below the matcher threshold still errors.
    if "unmarked_span_min_confidence" not in values:
        defaults = {f.name: f.default for f in fields(Settings)}
        default_u = defaults["unmarked_span_min_confidence"]
        matcher = values.get("matcher_min_confidence", defaults["matcher_min_confidence"])
        if default_u is not None and matcher > default_u:
            values["unmarked_span_min_confidence"] = matcher
    settings = Settings(**values, sources=sources)
    settings.validate()
    return settings


def cuda_device_count() -> int:
    """CUDA devices visible to ctranslate2 (faster-whisper's backend); 0 when it is not installed."""
    try:
        import ctranslate2  # noqa: PLC0415 — optional [local] extra

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 — absent or broken CUDA must read as "no GPU", not crash
        return 0


def gpu_report() -> dict[str, Any]:
    """What the GPU-local profile will actually get. Deterministic, safe to call without a GPU."""
    n = cuda_device_count()
    report: dict[str, Any] = {"cuda_devices": n, "faster_whisper": False, "torch_cuda": None}
    try:
        import faster_whisper  # noqa: F401, PLC0415

        report["faster_whisper"] = True
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # noqa: PLC0415

        report["torch_cuda"] = bool(torch.cuda.is_available())
        if report["torch_cuda"]:
            free, total = torch.cuda.mem_get_info()
            report["vram_free_mib"] = free // 2**20
            report["vram_total_mib"] = total // 2**20
            report["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return report

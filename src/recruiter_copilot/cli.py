"""``second-chair`` command line (Second Chair, D27).

    second-chair info <session_dir>            # bundle summary + effective settings + GPU
    second-chair new <id> --job ... --candidate ...
    second-chair purge <id>                    # D18 — deletes a candidate's data
    second-chair serve <session_dir>           # M3 cockpit for one bundle
    second-chair serve [--workspace DIR]       # no bundle: workspace home + prep editor (D28/D29)
    second-chair analyse <session_dir> [--audio <wav>]   # M1/M2; no --audio → the saved
                                                       # transcript.json (a live call, #988)

D28/D29 workspace (root: --workspace > SECOND_CHAIR_WORKSPACE > config > ~/SecondChair):

    second-chair workspace init|list
    second-chair job new "<title>" [--offer FILE ...] [--paste-file FILE]
    second-chair job list
    second-chair job generate <job-slug> [--minutes 45] [--questions 8]   # D29 → draft.json
    second-chair job draft show <job-slug> · job accept <job-slug>        # → job.json
    second-chair interview new <job-slug> --candidate NAME [--cv FILE] [--date YYYY-MM-DD]
    second-chair interview tailor <interview-dir> [--n 3] · interview accept-tailored <dir>
    second-chair template save <name> (--job SLUG | --from-session DIR) [--force]
    second-chair template list | show <name> | delete <name> | apply <name> <job-slug>
    second-chair purge <id | interview-folder-path>   # a path purges that bundle folder only

D27: ``recruiter-copilot`` is installed as an alias of the same entry point, so existing commands
keep working; ``prog`` (help, ``--version``) always shows ``second-chair``.

Precedence for settings: CLI flags > environment > config/.env > defaults (config.load_settings).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from . import __version__
from . import templates as tpl
from . import workspace as ws
from .config import (
    LOOPBACK_HOSTS,
    STT_SERVE_FIELDS,
    Settings,
    SettingsError,
    cloud_features,
    effective_mode,
    feature_in_use,
    gpu_report,
    load_settings,
    model_missing_hint,
    parse_feature_pairs,
    route_for,
    routes,
    settings_for,
)
from .intake import IntakeError, check_size, decode_text, extract_text
from .llm import ANALYSIS_REFUSED_FILE, ChatError
from .models import Languages, Profile
from .session_lock import SessionLocked, live_owner
from .store import (
    BadSessionId,
    SessionNotFound,
    bundle_summary,
    check_session_id,
    list_sessions,
    load_session,
    new_session,
    purge_bundle,
    purge_session,
)

logger = logging.getLogger("recruiter_copilot.cli")

DEFAULT_ENV_FILE = Path("config") / ".env"

# D27: the public product / command name. The import package stays `recruiter_copilot`.
PROG = "second-chair"
PRODUCT_NAME = "Second Chair"


def _add_settings_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--profile",
        choices=["local", "api"],
        default=None,
        help="alias of --mode: api = cloud (needs an API key: OPENAI_API_KEY / ANTHROPIC_API_KEY "
        "or one remembered on the Settings page)",
    )
    p.add_argument(
        "--mode",
        choices=["local", "mix", "cloud"],
        default=None,
        help="run mode (W3b): local = nothing leaves this machine (default); cloud = every "
        "feature on the cloud provider; mix = per feature (--feature-backend). Beats "
        "SECOND_CHAIR_MODE / the Settings page / PROFILE",
    )
    p.add_argument(
        "--feature-backend",
        dest="feature_backend",
        action="append",
        default=None,
        metavar="FEATURE=local|cloud",
        help="in mix mode, where one feature runs (prep, analysis, matcher_llm, stt_live, "
        "stt_posthoc); repeatable; beats SECOND_CHAIR_BACKEND_<FEATURE>",
    )
    p.add_argument(
        "--feature-model",
        dest="feature_model",
        action="append",
        default=None,
        metavar="FEATURE.local|cloud=MODEL",
        help="the model a feature uses on that backend (a cloud chat model may be "
        "anthropic:<m> or openai:<m>); repeatable; beats SECOND_CHAIR_<LOCAL|CLOUD>_MODEL_<FEATURE>",
    )
    p.add_argument("--stt-model", dest="stt_model", default=None)
    p.add_argument("--stt-device", dest="stt_device", choices=["auto", "cuda", "cpu"], default=None)
    p.add_argument("--sessions-dir", dest="sessions_dir", default=None)
    p.add_argument(
        "--workspace",
        dest="workspace_dir",
        default=None,
        help="workspace root (D28); beats SECOND_CHAIR_WORKSPACE/config; default ~/SecondChair",
    )
    p.add_argument("--env-file", default=None, help=f"default: {DEFAULT_ENV_FILE}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            f"{PRODUCT_NAME} — disclosed, local-first interviewer copilot "
            "(`recruiter-copilot` is the same command)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="show a session bundle, the effective settings and the GPU")
    p.add_argument("session_dir", nargs="?", default=None)
    p.add_argument("--json", action="store_true")
    _add_settings_flags(p)

    p = sub.add_parser("new", help="create an empty session folder to fill")
    p.add_argument("session_id")
    p.add_argument("--job", required=True)
    p.add_argument("--candidate", required=True)
    _add_settings_flags(p)

    p = sub.add_parser("list", help="list sessions")
    _add_settings_flags(p)

    p = sub.add_parser("purge", help="delete a candidate's session data (D18)")
    p.add_argument(
        "session_id",
        help="a sessions/ id, or a bundle folder path (contains '/'), e.g. a workspace "
        "interview jobs/<job>/interviews/<date>_<candidate> (D28) — only that folder is deleted",
    )
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    _add_settings_flags(p)

    p = sub.add_parser(
        "serve",
        help="run the cockpit for one bundle (M3), or with no bundle the workspace home (D28/D29)",
    )
    p.add_argument(
        "session_dir",
        nargs="?",
        default=None,
        help="the session bundle the cockpit serves; leave out to open the workspace home "
        "(jobs, prep editor, interviews, templates, reports) for --workspace",
    )
    p.add_argument(
        "--host",
        dest="host",
        default=None,
        help="bind host, highest precedence over RECRUITER_COPILOT_HOST/config; loopback only "
        "(127.0.0.1, localhost, ::1) — a non-loopback value is refused (D14); inside the Docker "
        "image (SECOND_CHAIR_IN_CONTAINER=1) the wildcard 0.0.0.0 / :: is allowed too",
    )
    p.add_argument(
        "--cockpit-port-first",
        dest="cockpit_port_first",
        type=int,
        default=None,
        help="workspace home: first port a cockpit opened from it may bind (default 0 = the "
        "workspace port + 1; env COCKPIT_PORT_FIRST). Compose publishes exactly this range",
    )
    p.add_argument(
        "--cockpit-port-count",
        dest="cockpit_port_count",
        type=int,
        default=None,
        help="workspace home: how many ports from --cockpit-port-first (default 40; env "
        "COCKPIT_PORT_COUNT)",
    )
    p.add_argument(
        "--port",
        dest="port",
        type=int,
        default=None,
        help="bind port, highest precedence over PORT from the env/config (default 8765); "
        "must be 1-65535",
    )
    p.add_argument(
        "--replay",
        default=None,
        help="prepared transcript to drive the demo (default: <session_dir>/replay.json)",
    )
    p.add_argument(
        "--info-pack-min-confidence",
        dest="info_pack_min_confidence",
        type=float,
        default=None,
        help="D26: below this IDF cosine a candidate question shows 'Not in your pack' "
        "(default 0.36, measured by scripts/bench_info_pack.py; env INFO_PACK_MIN_CONFIDENCE)",
    )
    p.add_argument(
        "--keep-audio",
        dest="keep_audio",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep each role's live audio as a WAV in the interview folder's audio/ (SI3/D18; "
        "purge removes it; ~115 MB per role per hour). Default off, env KEEP_AUDIO; the "
        "workspace home passes its value to every cockpit it opens",
    )
    _add_prep_profile_flag(p)
    _add_stt_flags(p)
    _add_settings_flags(p)

    p = sub.add_parser("analyse", help="post-hoc: recording → transcript → report (M1/M2)")
    p.add_argument("session_dir")
    p.add_argument(
        "--audio",
        default=None,
        help="recording to transcribe; omit to analyse the transcript.json already in the "
        "session folder (a live call saved on Stop, or an earlier run)",
    )
    p.add_argument(
        "--channels",
        default="interviewer,candidate",
        choices=["interviewer,candidate", "candidate,interviewer", "mono"],
        help="which stereo channel carries which role; 'mono' downmixes and drops speaker tags",
    )
    p.add_argument(
        "--matcher-route",
        dest="matcher_route",
        choices=["lexical", "llm", "hybrid", "off"],
        default=None,
    )
    p.add_argument("--out", default=None, help="write transcript here instead of the session dir")
    p.add_argument(
        "--ollama-reset",
        dest="ollama_reset_before_analyse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="unload the local model first so the run starts from an empty prompt cache "
        "(reproducible findings, #2006; default on, env OLLAMA_RESET_BEFORE_ANALYSE)",
    )
    p.add_argument(
        "--reasoning-effort",
        dest="ollama_reasoning_effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="send reasoning_effort to the local model ('none' = thinking off for qwen3, #2012); "
        "omitted = the parameter is not sent (model default). Env OLLAMA_REASONING_EFFORT",
    )
    p.add_argument(
        "--second-pass",
        dest="analyse_second_pass",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="after an answer's first call finds a contradiction, re-ask once without the docs "
        "it cites, so one conflict cannot mask another (#999; default off, env "
        "ANALYSE_SECOND_PASS)",
    )
    p.add_argument(
        "--derive-unsaved",
        dest="derive_unsaved_spans",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="analyse an asked question that has no saved answer span from a span derived from "
        "its asked-mark to the line before the next asked-mark, labelled 'derived' in the report "
        "with lower confidence; saved spans always win (#2066; default off, env "
        "DERIVE_UNSAVED_SPANS)",
    )
    p.add_argument(
        "--unmarked-span-min-confidence",
        dest="unmarked_span_min_confidence",
        default=None,
        metavar="SCORE|off",
        help="with --derive-unsaved: a question never marked asked whose matched interviewer "
        "line scores at least SCORE opens an answer window as if that line had been clicked "
        "(G45; default 0.85, 'off' restores the W7 rule = only marked questions get a window; "
        "env UNMARKED_SPAN_MIN_CONFIDENCE)",
    )
    p.add_argument(
        "--keep-audio",
        dest="keep_audio",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="KEEP_AUDIO for this run, same precedence as serve (flag > env KEEP_AUDIO > config "
        "> off; #2068). analyse never copies or deletes --audio (D18): off, it logs that the "
        "recording was left alone",
    )
    p.add_argument(
        "--send-candidate-docs",
        dest="send_candidate_docs",
        action="store_true",
        help="when analysis runs in the cloud: send the CV, cover letter and previous summary to "
        "the provider for THIS run (SI1); without it the transcript-only analysis runs and the "
        "report says the documents were not sent. A local analysis always reads them here",
    )
    _add_settings_flags(p)
    _add_workspace_parsers(sub)
    return parser


def _add_prep_flags(p: argparse.ArgumentParser) -> None:
    """Model-call flags for the D29 generation commands (same meaning as on ``analyse``)."""
    p.add_argument(
        "--ollama-reset",
        dest="ollama_reset_before_analyse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="unload the local model first so the draft starts from an empty prompt cache "
        "(reproducible, D23; default on, env OLLAMA_RESET_BEFORE_ANALYSE)",
    )
    _add_prep_profile_flag(p)
    _add_settings_flags(p)


def _add_stt_flags(p: argparse.ArgumentParser) -> None:
    """#2048 F5: ``serve`` flags for #2063's opt-in live-STT settings — the env names in kebab
    case, CLI > env > config > default, defaults unchanged (every one OFF until set)."""
    g = p.add_argument_group("live STT, opt-in (#2063; each beats its env var / config)")
    g.add_argument(
        "--stt-context-prompt",
        dest="stt_context_prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="prime a short segment's decode with the same role's previous line (default off; "
        "env STT_CONTEXT_PROMPT)",
    )
    g.add_argument(
        "--stt-context-max-chars",
        dest="stt_context_max_chars",
        type=int,
        default=None,
        help="tail of the previous line kept (default 100; env STT_CONTEXT_MAX_CHARS)",
    )
    g.add_argument(
        "--stt-context-max-seconds",
        dest="stt_context_max_seconds",
        type=float,
        default=None,
        help="context only for segments shorter than this; 0 = every one (default 10; env "
        "STT_CONTEXT_MAX_SECONDS)",
    )
    for role in ("interviewer", "candidate"):
        g.add_argument(
            f"--stt-model-{role}",
            dest=f"stt_model_{role}",
            default=None,
            help=f"the {role}'s STT model; empty = --stt-model (default empty; env "
            f"STT_MODEL_{role.upper()})",
        )
    g.add_argument(
        "--stt-language-unsure-mode",
        dest="stt_language_unsure_mode",
        choices=["off", "sticky", "rescore"],
        default=None,
        help="short/unsure segments in a bilingual session (default off; env "
        "STT_LANGUAGE_UNSURE_MODE)",
    )
    g.add_argument(
        "--stt-language-unsure-seconds",
        dest="stt_language_unsure_seconds",
        type=float,
        default=None,
        help="'unsure' below this length (default 6; env STT_LANGUAGE_UNSURE_SECONDS)",
    )
    g.add_argument(
        "--stt-language-unsure-prob",
        dest="stt_language_unsure_prob",
        type=float,
        default=None,
        help="'unsure' below this language vote (default 0.9; env STT_LANGUAGE_UNSURE_PROB)",
    )
    g.add_argument(
        "--stt-language-sticky-override-prob",
        dest="stt_language_sticky_override_prob",
        type=float,
        default=None,
        help="sticky: a vote this high still switches (default 0.98; env "
        "STT_LANGUAGE_STICKY_OVERRIDE_PROB)",
    )
    g.add_argument(
        "--segment-merge-short-seconds",
        dest="segment_merge_short_seconds",
        type=float,
        default=None,
        help="hold a segment shorter than this to join the role's next one; 0 = off (default 0; "
        "env SEGMENT_MERGE_SHORT_SECONDS)",
    )
    g.add_argument(
        "--segment-merge-max-gap-seconds",
        dest="segment_merge_max_gap_seconds",
        type=float,
        default=None,
        help="join only when the next segment starts within this (default 1.5; env "
        "SEGMENT_MERGE_MAX_GAP_SECONDS)",
    )
    g.add_argument(
        "--segment-merge-max-wait-seconds",
        dest="segment_merge_max_wait_seconds",
        type=float,
        default=None,
        help="a held segment is released alone after this (default 8; env "
        "SEGMENT_MERGE_MAX_WAIT_SECONDS)",
    )


def _add_prep_profile_flag(p: argparse.ArgumentParser) -> None:
    """D12 amendment 11-26: interview prep's own profile (live STT / analysis keep --profile)."""
    p.add_argument(
        "--prep-profile",
        dest="prep_profile",
        choices=["local", "api"],
        default=None,
        help="the profile interview prep drafts with (alias: api = the prep row in the cloud, "
        "mode mix); beats PREP_PROFILE/config; default: follow --profile. api needs an API key "
        "(OPENAI_API_KEY / ANTHROPIC_API_KEY, or one remembered on the Settings page)",
    )
    p.add_argument(
        "--prep-thinking",
        dest="prep_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="local prep drafts with the model's thinking (default on, env PREP_THINKING); "
        "--no-prep-thinking sends reasoning_effort none (#2047, opt-in). The api profile ignores it",
    )
    p.add_argument(
        "--pl-register",
        dest="pl_register",
        choices=["formal", "informal"],
        default=None,
        help="how Polish questions address the candidate: formal = Pan/Pani (default), informal "
        "= ty; both gender-neutral where possible (W4b; beats PREP_PL_REGISTER / Settings page)",
    )
    p.add_argument(
        "--pl-review-thinking",
        dest="pl_review_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="the local Polish review pass with the model's thinking (default on = follows "
        "--prep-thinking, env PREP_PL_REVIEW_THINKING); --no-pl-review-thinking sends "
        "reasoning_effort none to the review call only, the draft keeps its thinking (G32)",
    )


def _add_workspace_parsers(sub) -> None:
    """D28/D29: workspace, job, interview and template commands (each leaf takes --workspace)."""
    p = sub.add_parser("workspace", help="the job-organised workspace folder (D28)")
    wsub = p.add_subparsers(dest="workspace_cmd", required=True)
    _add_settings_flags(wsub.add_parser("init", help="create jobs/ and templates/"))
    _add_settings_flags(wsub.add_parser("list", help="jobs, interviews, templates, reports"))

    p = sub.add_parser("job", help="job openings in the workspace (D28)")
    jsub = p.add_subparsers(dest="job_cmd", required=True)
    q = jsub.add_parser("new", help="create jobs/<slug>/ and drop the offer documents in")
    q.add_argument("title")
    q.add_argument(
        "--offer", action="append", default=[], help="job doc (PDF, DOCX, MD, TXT); repeatable"
    )
    q.add_argument("--paste-file", default=None, help="a text file stored as pasted offer text")
    q.add_argument(
        "--languages",
        default=None,
        help="session languages PRIMARY[,SECONDARY], e.g. pl,en (default: en) — generated "
        "questions get a wording in each (D29)",
    )
    q.add_argument(
        "--assess-language",
        dest="assess_language",
        default=None,
        help="language the role requires and the interview checks (D17), e.g. en",
    )
    _add_settings_flags(q)
    _add_settings_flags(jsub.add_parser("list", help="list jobs"))
    q = jsub.add_parser(
        "generate", help="draft requirements, questions and a timed plan from the offer (D29)"
    )
    q.add_argument("job_slug")
    q.add_argument("--minutes", type=int, default=45, help="interview length (default 45)")
    q.add_argument("--questions", type=int, default=8, help="questions to draft (default 8)")
    q.add_argument(
        "--kind-ratio",
        dest="kind_ratio",
        default=None,
        metavar="KIND=PCT,...",
        help="the question-type mix in percent, a whole-number share for each of "
        "experience, technical, knowledge, behavioural adding up to 100 (default "
        "experience=40,technical=25,knowledge=20,behavioural=15; same rule as the web form, D29)",
    )
    _add_prep_flags(q)
    q = jsub.add_parser("draft", help="the pending generated draft (D29)")
    dsub = q.add_subparsers(dest="draft_cmd", required=True)
    q = dsub.add_parser("show", help="print the pending draft")
    q.add_argument("job_slug")
    _add_settings_flags(q)
    q = jsub.add_parser("accept", help="validate the pending draft and merge it into job.json")
    q.add_argument("job_slug")
    _add_settings_flags(q)

    p = sub.add_parser("interview", help="interview bundles under a job (D28)")
    isub = p.add_subparsers(dest="interview_cmd", required=True)
    q = isub.add_parser("new", help="create interviews/<date>_<candidate>/ from job.json")
    q.add_argument("job_slug")
    q.add_argument("--candidate", required=True)
    q.add_argument("--cv", default=None, help="candidate CV (PDF, DOCX, MD, TXT)")
    q.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    _add_settings_flags(q)
    q = isub.add_parser(
        "rename",
        help="rename an interview: the candidate's display name AND its folder (W6a, G39) — the "
        "web page's Rename, same code; refused while a cockpit serves it or the new folder "
        "name is taken",
    )
    q.add_argument("job_slug")
    q.add_argument("interview", help="the interview folder name, e.g. 2026-12-03_ann-example")
    q.add_argument("--candidate", required=True, help="the new candidate name")
    _add_settings_flags(q)
    q = isub.add_parser(
        "tailor", help="draft questions probing this bundle's CV (cv_tailored, D29) — pending"
    )
    q.add_argument("interview_dir")
    q.add_argument("--n", type=int, default=3, help="questions to draft (default 3)")
    q.add_argument(
        "--send-candidate-docs",
        dest="send_candidate_docs",
        action="store_true",
        help="with an api prep profile: send the CV to the provider for THIS run (SI1); without "
        "it the CV questions are drafted on the local model",
    )
    _add_prep_flags(q)
    q = isub.add_parser(
        "accept-tailored", help="merge the pending CV-tailored draft into session.json"
    )
    q.add_argument("interview_dir")
    _add_settings_flags(q)

    p = sub.add_parser("template", help="reusable question-set templates (D29)")
    tsub = p.add_subparsers(dest="template_cmd", required=True)
    q = tsub.add_parser("save", help="save a job's (or a bundle's) questions as a template")
    q.add_argument("name")
    src = q.add_mutually_exclusive_group(required=True)
    src.add_argument("--job", dest="job_slug", default=None)
    src.add_argument("--from-session", dest="from_session", default=None, help="a bundle dir")
    q.add_argument("--force", action="store_true", help="overwrite an existing template")
    _add_settings_flags(q)
    _add_settings_flags(tsub.add_parser("list", help="list templates"))
    for cmd in ("show", "delete"):
        q = tsub.add_parser(cmd, help=f"{cmd} a template")
        q.add_argument("name")
        _add_settings_flags(q)
    q = tsub.add_parser("apply", help="merge a template's questions into a job's job.json")
    q.add_argument("name")
    q.add_argument("job_slug")
    _add_settings_flags(q)


# Settings a CLI flag may override (highest precedence, see config.load_settings).
_CLI_OVERRIDES = (
    "profile",
    "mode",  # W3b run mode (--feature-backend / --feature-model: settings_from_args)
    "prep_profile",  # D12 amendment 11-26
    "prep_thinking",  # #2047 opt-in
    "pl_register",  # W4b (#2374)
    "pl_review_thinking",  # G32 (#2402) opt-in
    "stt_model",
    "stt_device",
    "sessions_dir",
    "workspace_dir",  # D28
    "matcher_route",
    "host",
    "port",
    "cockpit_port_first",  # D28 children
    "cockpit_port_count",
    "ollama_reset_before_analyse",
    "ollama_reasoning_effort",
    "analyse_second_pass",
    "derive_unsaved_spans",  # #2066 analyse --derive-unsaved/--no-derive-unsaved
    "unmarked_span_min_confidence",  # G45 analyse --unmarked-span-min-confidence
    "info_pack_min_confidence",  # D26
    "keep_audio",  # #2053: serve --keep-audio/--no-keep-audio (SI3)
    *STT_SERVE_FIELDS,  # #2048 F5: serve flags for #2063's opt-in STT settings
)


def settings_from_args(args: argparse.Namespace) -> Settings:
    env_file = Path(args.env_file) if args.env_file else DEFAULT_ENV_FILE
    overrides = {k: getattr(args, k, None) for k in _CLI_OVERRIDES}
    for name, flag in (("feature_backend", "feature-backend"), ("feature_model", "feature-model")):
        pairs = getattr(args, name, None)
        if pairs:
            overrides[name] = parse_feature_pairs(pairs, flag)
    return load_settings(overrides=overrides, env_file=env_file)


def cmd_info(args: argparse.Namespace, settings: Settings, out) -> int:
    payload: dict[str, object] = {
        "version": __version__,
        "settings": settings.redacted(),
        "effective": {
            "stt_provider": settings.stt_provider_name(),
            "stt_device": settings.resolved_stt_device(),
            "stt_compute_type": settings.resolved_stt_compute_type(),
            "chat_provider": settings.chat_provider_name(),
            "data_leaves_machine": settings.data_leaves_machine(),
            "prep_profile": settings.effective_prep_profile().value,  # D12 amendment 11-26
            "mode": effective_mode(settings),  # W3b
            "routes": {name: r.as_record() for name, r in routes(settings).items()},
            "cloud_features": cloud_features(settings),
        },
        "gpu": gpu_report(),
    }
    if args.session_dir:
        payload["session"] = bundle_summary(load_session(Path(args.session_dir)))
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=out)
        return 0
    print(f"{PROG} {__version__}", file=out)
    eff = payload["effective"]
    assert isinstance(eff, dict)
    print(
        f"profile: {settings.profile.value}  stt: {eff['stt_provider']} "
        f"({eff['stt_compute_type']})  chat: {eff['chat_provider']}",
        file=out,
    )
    prep = route_for(settings, "prep")
    print(f"interview prep: {eff['prep_profile']} ({prep.provider} {prep.model})", file=out)
    print(f"mode: {eff['mode']}", file=out)
    for name, r in routes(settings).items():
        unused = (
            "" if feature_in_use(settings, name) else "  (not used: MATCHER_ROUTE is lexical/off)"
        )
        print(f"  {name}: {r.backend} — {r.provider} {r.model}{unused}", file=out)
    local_chat = {
        r.model
        for name, r in routes(settings).items()
        if r.kind == "chat" and r.backend == "local" and feature_in_use(settings, name)
    }
    have = installed_models(settings) if local_chat else None  # G15: one bounded /api/tags
    for model in sorted(local_chat):  # silent when Ollama did not answer
        if have is not None and _tagged(model) not in have:
            print(f"!! {model_missing_hint(model)}", file=out)
    line = si1_disclosure_line(settings)
    if line:
        print(line, file=out)
    gpu = payload["gpu"]
    assert isinstance(gpu, dict)
    if gpu.get("cuda_devices", 0) > 0:
        print(
            f"gpu: {gpu.get('gpu_name', 'CUDA')}  free {gpu.get('vram_free_mib', '?')} MiB "
            f"of {gpu.get('vram_total_mib', '?')} MiB",
            file=out,
        )
    else:
        print(
            "gpu: none visible to ctranslate2 — local profile will run STT on CPU"
            + (
                ""
                if gpu.get("faster_whisper")
                else " (faster-whisper not installed: " "pip install -e '.[local]')"
            ),
            file=out,
        )
    if "session" in payload:
        s = payload["session"]
        assert isinstance(s, dict)
        docs = s["docs"]
        assert isinstance(docs, dict)
        print(
            f"session {s['id']}: {s['job']} ({s['requirements']} requirements) — "
            f"{s['candidate']}; languages {s['languages']}, assess {s['assess_language']}",
            file=out,
        )
        print(
            "  docs: " + ", ".join(f"{k}={'yes' if v else 'NO'}" for k, v in docs.items()),
            file=out,
        )
        print(f"  questions: {s['questions']}", file=out)
        consent = (
            "complete"
            if s["consent_complete"]
            else "INCOMPLETE — recording is blocked until filled (D18)"
        )
        print(f"  consent: {consent}", file=out)
    return 0


def cmd_analyse(args: argparse.Namespace, settings: Settings, out) -> int:
    """F8 post-hoc: recording → transcript → question proposals → analysis → report (M1/M2)."""
    from .pipeline import run_posthoc  # noqa: PLC0415 — heavy imports stay out of `info`

    folder = Path(args.session_dir)
    session = load_session(folder)
    target = Path(args.out) if args.out else folder
    if args.audio is None:
        # #988: no recording → the transcript the cockpit saved on Live Stop (or an earlier run).
        from .pipeline import TRANSCRIPT_JSON, load_transcript  # noqa: PLC0415

        try:
            lines = load_transcript(target)
        except FileNotFoundError:
            print(
                f"error: no {TRANSCRIPT_JSON} in {target} — pass --audio <recording>, or stop a "
                "live capture in the cockpit first (it saves the transcript there)",
                file=sys.stderr,
            )
            return 1
        print(
            f"no --audio: analysing the saved transcript {target / TRANSCRIPT_JSON} "
            f"({len(lines)} lines)",
            file=out,
        )
        _write_report(session, lines, settings, folder, out, send_docs=args.send_candidate_docs)
        return 0
    stt = route_for(settings, "stt_posthoc")
    if stt.backend == "cloud":
        print(
            f"!! stt_posthoc runs in the cloud: the recording's audio segments WILL be sent to "
            f"{stt.provider} ({stt.model}) (SI1 disclosure — recorded in the report)",
            file=out,
        )
    print(f"transcribing {args.audio} with {settings.stt_provider_name()} ...", file=out)
    result = run_posthoc(session, target, Path(args.audio), settings, channel_map=args.channels)
    st = result.stats
    print(
        f"{st.lines} lines from {st.segments} segments over {st.audio_seconds:.1f}s of audio "
        f"(decode {st.decode_seconds:.1f}s, rtf {st.realtime_factor:.3f})",
        file=out,
    )
    print(f"languages: {st.languages}   speakers: {st.speakers}", file=out)
    if st.code_switch_segments:
        print(f"code-switch handled in {st.code_switch_segments} segment(s)", file=out)
    print(f"transcript → {target / 'transcript.txt'}", file=out)
    if result.proposals:
        print(
            f"question proposals (route={settings.matcher_route}) — confirm in the cockpit:",
            file=out,
        )
        for p in result.proposals:
            print(f'  {p.question_id}  conf {p.confidence:.2f}  "{p.evidence[:70]}"', file=out)
    else:
        print(f"no question proposals raised (route={settings.matcher_route})", file=out)

    _write_report(
        session,
        result.lines,
        settings,
        folder,
        out,
        send_docs=args.send_candidate_docs,
        stt_feature="stt_posthoc",
    )
    return 0


def si1_disclosure_line(settings: Settings) -> str:
    """The SI1 line ``serve`` prints when any feature runs in the cloud: it names EXACTLY those
    features and where each goes (W3b, ``ui_i18n.si1_route_lines``); "" when all is local.
    Interview prep prints what each run sends instead (``prep_run_line``, #2048)."""
    from .ui_i18n import si1_route_lines  # noqa: PLC0415

    return si1_route_lines(settings)["en"]


def _bind_note(settings: Settings) -> str:
    if settings.in_container and settings.host not in LOOPBACK_HOSTS:
        return "container: compose publishes it on the host's 127.0.0.1 only, D14"
    return "loopback only, D14"


def cmd_serve(args: argparse.Namespace, settings: Settings, out) -> int:
    """M3 cockpit: load the bundle, prepare the replay demo, launch loopback uvicorn (D14).

    No bundle → the workspace home (D28/D29 UI, ``workspace_app``): home + prep editor over
    ``--workspace``; "Open cockpit" there spawns ``serve <interview-dir>`` children."""
    if args.session_dir is None:
        from . import procs  # noqa: PLC0415
        from .session_lock import pid_alive  # noqa: PLC0415
        from .workspace_app import serve_workspace  # noqa: PLC0415

        # G43 (D28, one home per root): a hand-started home on a root whose run file names a LIVE
        # home (its pid runs and its URL answers as this root's home) is refused with one line;
        # a stale file still starts. The probes are looked up per call (tests inject them).
        decision = procs.decide_home(
            settings.workspace_dir,
            alive=pid_alive,
            answers=lambda url, root, pid: procs.home_answers(url, root, pid),
        )
        if decision.action == "reuse":
            print(
                f"error: a Second Chair home for {settings.workspace_dir} is already running at "
                f"{decision.url} — open that, or stop it first (one home per workspace, D28)",
                file=sys.stderr,
            )
            return 1
        print(
            f"workspace home for {settings.workspace_dir} on http://{settings.host}:{settings.port}"
            f" ({_bind_note(settings)}) — Ctrl-C once stops it and every cockpit opened from it",
            file=out,
        )
        if si1_disclosure_line(settings):
            print(si1_disclosure_line(settings), file=out)
        if settings.keep_audio:
            print(
                "KEEP_AUDIO on: every cockpit opened from here keeps each role's live audio in "
                "its interview folder's audio/ (SI3; purge removes it)",
                file=out,
            )
        serve_workspace(settings)
        return 0
    from .server import build_replay_events, load_replay_turns, serve  # noqa: PLC0415

    folder = Path(args.session_dir)
    session = load_session(folder)
    replay_path = Path(args.replay) if args.replay else folder / "replay.json"
    replay_events: list[dict] = []
    if replay_path.is_file():
        replay_events = build_replay_events(load_replay_turns(replay_path), session.questions)
    consent = "complete" if session.consent.is_complete else "INCOMPLETE (cockpit is gated, D18)"
    print(
        f"cockpit for {session.id} on http://{settings.host}:{settings.port} "
        f"({_bind_note(settings)}) — consent {consent}",
        file=out,
    )
    if si1_disclosure_line(settings):
        print(si1_disclosure_line(settings), file=out)
    stt_live = route_for(settings, "stt_live")
    if stt_live.backend == "cloud":
        print(
            f"!! live transcription runs in the cloud: the call audio leaves this machine for "
            f"{stt_live.provider} ({stt_live.model}) while capture runs (SI1; the cockpit shows a "
            "banner)",
            file=out,
        )
    if replay_events:
        print(f"replay demo ready: {len(replay_events)} events from {replay_path}", file=out)
    if settings.keep_audio:
        print(
            f"KEEP_AUDIO on: each role's live audio is kept in {folder / 'audio'} "
            "(SI3; purge removes it)",
            file=out,
        )
    serve(settings, session, replay_events, session_dir=folder)
    return 0


def installed_models(settings: Settings, timeout: float = 1.5) -> set[str] | None:
    """G15: the models the local Ollama has (``/api/tags`` names, tagged), or None when it did not
    answer. One bounded GET; loads no model; never raises."""
    from .llm import _ollama_json  # noqa: PLC0415 — the one Ollama JSON helper

    root = settings.ollama_base_url.rstrip("/").removesuffix("/v1")
    try:
        tags = _ollama_json(f"{root}/api/tags", timeout=timeout)
    except (OSError, ValueError):
        return None
    names: set[str] = set()
    for m in tags.get("models") or []:
        if isinstance(m, dict):
            names |= {_tagged(str(m[k])) for k in ("name", "model") if m.get(k)}
    return names


def _tagged(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def analyser_model_hint(settings: Settings) -> str:
    """G15: "" when ``OLLAMA_MODEL`` is installed (or Ollama did not answer — nothing to say
    then); else one line on how to build / pull it (``config.model_missing_hint``)."""
    have = installed_models(settings)
    if have is None or _tagged(settings.ollama_model) in have:
        return ""
    return model_missing_hint(settings.ollama_model)


def _nvidia_smi(query: str) -> str | None:
    """``nvidia-smi <query> --format=csv,noheader,nounits`` stdout (None = no NVIDIA tool / no
    answer). Bounded (10 s); never raises."""
    import subprocess  # noqa: PLC0415

    try:
        done = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def gpu_free_mib() -> int | None:
    """#2370: free memory of the first GPU in MiB from ``nvidia-smi`` (None = unknown)."""
    text = _nvidia_smi("--query-gpu=memory.free")
    first = (text or "").strip().splitlines()[:1]
    return int(first[0].strip()) if first and first[0].strip().isdigit() else None


def _gpu_mib_by_pid() -> dict[int, int] | None:
    """GPU memory per PID from ``nvidia-smi`` (None = no NVIDIA tool / no answer). Bounded."""
    text = _nvidia_smi("--query-compute-apps=pid,used_memory")
    if text is None:
        return None
    out: dict[int, int] = {}
    for row in text.splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = out.get(int(parts[0]), 0) + int(parts[1])
    return out


def gpu_holding_cockpits(
    settings: Settings, folder: Path, gpu: dict[int, int] | None | bool = True
) -> list[dict]:
    """#2381 (field test F0/F9): cockpits (``serve`` holding a live ``.serve.lock``) that hold
    GPU memory — each keeps its Whisper model resident, and two of them (2 × 2.25 GB) left the 16k
    analyser no room on the 12-01 call. Scans the analysed folder, every workspace interview and
    every ``sessions/`` bundle. ``gpu`` = PID → MiB (``True`` = ask ``nvidia-smi``; None = unknown:
    every live cockpit is listed, with ``gpu_mib`` None)."""
    usage = _gpu_mib_by_pid() if gpu is True else gpu
    dirs = {Path(folder)}
    jobs = Path(settings.workspace_dir) / "jobs"
    if jobs.is_dir():
        dirs.update(p for p in jobs.glob(f"*/{ws.INTERVIEWS_DIR}/*") if p.is_dir())
    if Path(settings.sessions_dir).is_dir():
        dirs.update(p for p in Path(settings.sessions_dir).iterdir() if p.is_dir())
    holders: list[dict] = []
    for d in sorted(dirs):
        owner = live_owner(d)
        if owner is None:
            continue
        pid = int(owner.get("pid") or 0)
        mib = None if usage is None else usage.get(pid, 0)
        if mib == 0:
            continue  # a cockpit whose Whisper never loaded holds no GPU memory
        holders.append({"pid": pid, "folder": str(d), "gpu_mib": mib})
    return holders


def gpu_holder_warning(holder: dict) -> str:
    held = (
        f"holds {holder['gpu_mib']} MiB of GPU memory"
        if holder["gpu_mib"] is not None
        else "is running (GPU use unknown — nvidia-smi did not answer)"
    )
    return (
        f"!! warning: a cockpit (serve PID {holder['pid']}, {holder['folder']}) {held} — its "
        "Whisper model stays resident, so the analyser may not fit next to it. Stop that cockpit "
        "first (Stop in the workspace, or Ctrl-C once in its terminal)."
    )


def analysis_docs_line(settings: Settings, send_docs: bool) -> tuple[bool, str]:
    """``(candidate_docs, line)`` for one analysis run (W3b, SI1): on a LOCAL analysis route the
    candidate documents are read on this machine; on a CLOUD route they go only with the per-run
    tick (``--send-candidate-docs``) — without it the transcript-only analysis runs. ``line`` is
    "" when nothing leaves the machine."""
    r = route_for(settings, "analysis")
    if r.backend == "local":
        return True, ""
    if send_docs:
        return True, (
            f"!! analysis runs in the cloud: the transcript and the candidate documents (CV, "
            f"cover letter, previous summary) WILL be sent to {r.provider} ({r.model}) for this "
            "run (SI1 disclosure — recorded in the report)"
        )
    return False, (
        f"!! analysis runs in the cloud: the transcript WILL be sent to {r.provider} "
        f"({r.model}); the candidate documents stay on this machine (pass "
        "--send-candidate-docs to send them for this run; SI1 disclosure — recorded in the report)"
    )


def _write_report(
    session,
    lines,
    settings: Settings,
    folder: Path,
    out,
    *,
    send_docs: bool = False,
    stt_feature: str = "stt_live",
) -> dict[str, Path]:
    """Analyse the transcript (D17) and render the report to md + HTML in the SESSION folder.

    Kept separate so ``purge`` reaches the files (they live under ``folder``, D18) and so the
    disclosure is written by the routes that actually ran (W3b: the ``analysis`` and
    ``matcher_llm`` rows, and ``stt_feature`` — the cockpit's live STT, or ``stt_posthoc`` for a
    recording). Report rendering is pure; the file I/O lives here (the CLI), not in report.py.
    """
    from .analysis import analyse  # noqa: PLC0415
    from .llm import PromptTooLong, analysis_context_window, build_feature_chat  # noqa: PLC0415
    from .report import build_report, output_paths, render_html, render_markdown  # noqa: PLC0415

    a_route = route_for(settings, "analysis")
    local = a_route.backend == "local"
    candidate_docs, docs_line = analysis_docs_line(settings, send_docs)
    if docs_line:
        print(docs_line, file=out)
    print(
        f"analysing {len(lines)} transcript line(s) with {a_route.provider} ({a_route.model}) ...",
        file=out,
    )
    if local and settings.ollama_reasoning_effort:
        print(f"reasoning_effort={settings.ollama_reasoning_effort} (opt-in, #2012)", file=out)
    if settings.analyse_second_pass:
        print("second_pass=on (opt-in, #999)", file=out)
    if settings.derive_unsaved_spans:
        print(
            "derive_unsaved=on (opt-in, #2066): asked questions without a saved answer are read "
            "from a span derived from the asked-mark, labelled 'derived' in the report",
            file=out,
        )
        if settings.unmarked_span_min_confidence is not None:
            print(
                "unmarked_span_min_confidence="
                f"{settings.unmarked_span_min_confidence} (G45, default 0.85; off = the W7 rule): "
                "a never-marked question with a matched line at or above it is derived too",
                file=out,
            )
    chat = build_feature_chat(settings, "analysis")
    # W3b: the llm/hybrid answer matcher asks for its own row (lexical needs no model)
    matcher_chat = (
        build_feature_chat(settings, "matcher_llm")
        if feature_in_use(settings, "matcher_llm")
        else None
    )
    window = 0
    if local:
        a_settings = settings_for(settings, "analysis")
        # #2381: the window the prompts must fit = what the model really loads (baked num_ctx caps
        # OLLAMA_CONTEXT_TOKENS); the post-call truncation signal compares against the same number.
        window, source = analysis_context_window(a_settings)
        if hasattr(chat, "context_window"):
            chat.context_window = window
        shown = window or "unchecked"
        print(f"analyser {a_route.model}: {shown} tokens ({source})", file=out)
        hint = analyser_model_hint(a_settings)  # G15: say how to build it before the call fails
        if hint:
            print(f"!! {hint}", file=out)
        for holder in gpu_holding_cockpits(settings, folder):
            print(gpu_holder_warning(holder), file=out)
    # #2006: temp-0 output depends on Ollama's prompt-cache state, so start every run cold.
    reset = getattr(chat, "reset_prompt_cache", None)
    if local and settings.ollama_reset_before_analyse and reset:
        reset()
    refused_path = folder / ANALYSIS_REFUSED_FILE
    try:
        analysis = analyse(
            session,
            lines,
            chat,
            matcher_route=settings.matcher_route,
            min_confidence=settings.matcher_min_confidence,
            second_pass=settings.analyse_second_pass,
            derive_unsaved=settings.derive_unsaved_spans,
            derived_confidence_factor=settings.derived_confidence_factor,
            context_window=window,
            model_name=getattr(chat, "model_name", ""),
            matcher_chat=matcher_chat,
            candidate_docs=candidate_docs,
            anchor_lookback_s=settings.answer_anchor_lookback_seconds,  # #2378, as the server
            unmarked_min_confidence=settings.unmarked_span_min_confidence,  # G45, 0.85
        )
    except PromptTooLong as e:
        # #2381: the workspace UI shows this on the interview row (ids/sizes only, no content);
        # inside the bundle, so purge removes it (D18). Then main() prints it and exits 1.
        record = {**e.as_record(), "at": datetime.now().isoformat(timespec="seconds")}
        folder.mkdir(parents=True, exist_ok=True)
        _write_atomic(refused_path, json.dumps(record, indent=1))
        raise
    if refused_path.is_file():
        refused_path.unlink()  # an earlier refusal no longer describes this interview
    report = build_report(
        session, analysis, settings, stt_feature=stt_feature, candidate_docs_sent=candidate_docs
    )
    paths = output_paths(folder, datetime.now())
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(paths["md"], render_markdown(report))
    _write_atomic(paths["html"], render_html(report))
    for kind in ("md", "html"):
        logger.info("report written: %s", paths[kind])
        print(f"report → {paths[kind]}", file=out)
    n_contra = len(analysis.contradictions())
    d = report.disclosure
    print(
        f"analysis: {len(analysis.analyses)} question finding(s), {n_contra} grounded "
        f"contradiction(s); profile={d.profile.value}, mode={effective_mode(settings)}, "
        f"data left machine={'yes' if d.data_left_machine else 'no'} (D18)",
        file=out,
    )
    for r in analysis.rejected_contradictions:  # #1994: dropped as non-conflicts — say so
        print(
            f"  dropped non-conflict ({r.question_id}, rule={r.rule}): "
            f"{r.contradiction.claim!r} vs {r.contradiction.source_doc}",
            file=out,
        )
    for m in analysis.filtered_meta_lines:  # #1995: meta/tool talk withheld — say so
        print(
            f"  filtered meta line ({m.question_id or '-'}, rule={m.rule}) "
            f"[{m.line.t_start:.2f}s]: {m.line.text!r}",
            file=out,
        )
    return paths


def cmd_workspace(args: argparse.Namespace, settings: Settings, out) -> int:
    root = settings.workspace_dir
    if args.workspace_cmd == "init":
        ws.init_workspace(root)
        print(f"workspace ready at {root} (jobs/, templates/ — D28)", file=out)
        return 0
    jobs = ws.list_jobs(root)
    print(f"workspace {root}", file=out)
    print(f"jobs ({len(jobs)}):", file=out)
    for job in jobs:
        print(
            f"  {job.slug}  {job.title!r}  questions={job.questions} offer_docs={job.offer_docs} "
            f"interviews={job.interviews}",
            file=out,
        )
        for iv in ws.list_interviews(job.path):
            print(f"    {iv.name}  [{iv.status}]", file=out)
    templates = tpl.list_templates(root)
    print(f"templates ({len(templates)}): {', '.join(t.slug for t in templates) or '-'}", file=out)
    reports = ws.list_reports(root)
    print(f"reports ({len(reports)}):", file=out)
    for path in reports:
        print(f"  {path.relative_to(root)}", file=out)
    return 0


def _read_paste_file(path: Path) -> str:
    if not path.is_file():
        raise IntakeError(f"{path}: no such file")
    check_size(path.stat().st_size, path.name)
    return decode_text(path.read_bytes())


def _parse_kind_ratio(spec: str | None) -> dict[str, int] | None:
    """G28: ``experience=40,technical=25,knowledge=20,behavioural=15`` → the checked mix, by the
    web form's own rule (``prep.kind_ratio_errors``); None when the flag is absent (the default
    mix). A malformed or invalid value raises ``WorkspaceError`` — an ``error:`` line, exit 1."""
    from . import prep  # noqa: PLC0415

    if spec is None:
        return None
    raw: dict[str, object] = {}
    for part in spec.split(","):
        key, sep, value = part.partition("=")
        key, value = key.strip().lower(), value.strip()
        if not sep or not key or not value.lstrip("-").isdigit() or key in raw:
            raise ws.WorkspaceError(
                f"--kind-ratio {spec!r}: use KIND=PERCENT pairs, each type once, e.g. "
                "experience=40,technical=25,knowledge=20,behavioural=15"
            )
        raw[key] = int(value)
    errors = prep.kind_ratio_errors(raw)
    if errors:
        raise ws.WorkspaceError(f"--kind-ratio {spec!r}: {errors[0]}")
    return prep.kind_ratio(raw)


def _parse_languages(spec: str | None, assess: str | None) -> Languages | None:
    """``pl,en`` (+ ``--assess-language en``) → ``Languages``; None when neither flag was given."""
    if spec is None and assess is None:
        return None
    codes = [c.strip().lower() for c in (spec or "en").split(",") if c.strip()]
    check = [*codes, *([assess.strip().lower()] if assess else [])]
    if not 1 <= len(codes) <= 2 or not all(c.isalpha() and 2 <= len(c) <= 3 for c in check):
        raise ws.WorkspaceError(
            f"--languages {spec!r} / --assess-language {assess!r}: use PRIMARY[,SECONDARY] "
            "language codes such as pl,en"
        )
    return Languages(
        primary=codes[0],
        secondary=codes[1] if len(codes) > 1 else None,
        assess_language=assess.strip().lower() if assess else None,
    )


def prep_disclosure_line(settings: Settings, sent: str) -> str:
    """D12 amendment 11-26: what an api prep run sends, printed before the call."""
    return (
        f"!! interview prep: {sent} WILL be sent to {settings.prep_api_provider_name()} "
        f"({settings.prep_api_model()}); everything else stays on this machine (SI1 disclosure)"
    )


def prep_run_line(settings: Settings, *, cv: bool, send_docs: bool) -> tuple[bool, str]:
    """``(use_api, line)`` for one prep run (#2048): the line says exactly what THIS run sends —
    a prep-only run never sends a transcript, and the candidate documents go only as the CV, only
    with ``--send-candidate-docs`` on an api prep profile. ``PROFILE`` (the cockpit's) does not
    change what prep sends (D12 amendment 11-26)."""
    api_run = settings.effective_prep_profile() is Profile.API
    use_api = api_run and (send_docs or not cv)
    if use_api:
        sent = "the CV (with the job's requirement list)" if cv else "the job documents"
        return True, prep_disclosure_line(settings, sent)
    if api_run:
        return False, (
            f"interview prep: the CV stays on this machine — drafting on the local model "
            f"({settings.ollama_model}), nothing leaves it (pass --send-candidate-docs to send the "
            f"CV to {settings.prep_api_provider_name()})"
        )
    return False, (
        f"interview prep: drafting on this machine ({settings.ollama_model}) — nothing leaves it"
    )


def _prep_chat(settings: Settings, out, *, cv: bool = False, send_docs: bool = False):
    """The prep profile's chat model for D29 generation (D12 amendment 11-26): the run's exact
    disclosure first (``prep_run_line``); on local a cold prompt cache (D23) unless
    ``--no-ollama-reset``. ``cv`` = a CV run: it goes to the API only with ``send_docs``
    (``--send-candidate-docs``), else local. Returns ``(chat, forced_local)``."""
    from .llm import build_prep_chat_provider  # noqa: PLC0415

    api_run = settings.effective_prep_profile() is Profile.API
    use_api, line = prep_run_line(settings, cv=cv, send_docs=send_docs)
    print(line, file=out)
    chat = build_prep_chat_provider(settings, use_api)
    reset = getattr(chat, "reset_prompt_cache", None)
    if not use_api and settings.ollama_reset_before_analyse and reset:
        reset()
    return chat, api_run and not use_api


def _pl_reviewer(
    settings: Settings, out, languages: list[str], *, cv: bool = False, send_docs: bool = False
):
    """W4b (#2374): the ``pl_wording`` row's chat for the PL review pass, or None (off, or no
    Polish). CV questions are candidate data (D28): a cloud row gets them only with
    ``--send-candidate-docs`` (D12/SI1), else they are reviewed on this machine. Says where."""
    if not settings.pl_review or "pl" not in languages:
        return None
    from .config import route_for  # noqa: PLC0415
    from .llm import OllamaProvider, build_feature_chat  # noqa: PLC0415

    route = route_for(settings, "pl_wording")
    backend = "local" if (cv and route.backend == "cloud" and not send_docs) else route.backend
    route = route_for(settings, "pl_wording", backend)
    if backend == "cloud":
        what = "the drafted CV questions" if cv else "the drafted questions"
        print(
            f"!! Polish review: {what} WILL be sent to {route.provider} ({route.model}) (SI1)",
            file=out,
        )
    else:
        print(f"Polish review on this machine ({route.model})", file=out)
    chat = build_feature_chat(settings, "pl_wording", backend)
    if not settings.prep_thinking and isinstance(chat, OllamaProvider):
        return chat.without_thinking()
    return chat


def _print_stats(stats, out) -> None:
    print(
        f"  model {stats.model or '?'}: {stats.calls} call(s), {stats.wall_seconds:.1f}s, "
        f"first try {'valid' if stats.first_try_valid else 'INVALID → 1 repair call'}"
        + (", plan minutes rescaled in code" if stats.rescaled else "")
        + (f", TRUNCATION {stats.truncation}" if stats.truncation else ""),
        file=out,
    )


def _print_draft(draft, out) -> None:
    print(
        f"draft for {draft.job_title!r} [{draft.status}] — languages {','.join(draft.languages)}, "
        f"{draft.target_minutes} min, created {draft.created_at}",
        file=out,
    )
    print(f"requirements ({len(draft.requirements)}):", file=out)
    for r in draft.requirements:
        flag = "" if r.grounded else "  !! UNGROUNDED (quote not in the offer)"
        print(f"  {r.id} [{r.kind.value} w={r.weight:g}] {r.text}{flag}", file=out)
        print(f"      quote: {r.source_quote!r}", file=out)
    print(f"questions ({len(draft.questions)}):", file=out)
    for q in draft.questions:
        tags = ",".join(q.requirement_ids) or "-"
        lang = "  [assesses language]" if q.assesses_language else ""
        print(f"  {q.id} → {tags}{lang}", file=out)
        for code, text in q.text.items():
            print(f"      {code}: {text}", file=out)
    print(f"plan ({draft.plan.total_minutes}/{draft.plan.target_minutes} min):", file=out)
    for s in draft.plan.sections:
        print(f"  {s.name} {s.minutes} min: {', '.join(s.question_ids) or '-'}", file=out)
    _print_stats(draft.stats, out)


def cmd_job(args: argparse.Namespace, settings: Settings, out) -> int:
    root = settings.workspace_dir
    if args.job_cmd == "list":
        for job in ws.list_jobs(root):
            print(f"{job.slug}\t{job.title}", file=out)
        return 0
    if args.job_cmd in {"generate", "draft", "accept"}:
        from . import prep  # noqa: PLC0415

        job_dir = ws.job_path(root, args.job_slug)
        if args.job_cmd == "draft":
            _print_draft(prep.load_draft(job_dir), out)
            return 0
        if args.job_cmd == "accept":
            ids = prep.accept_draft(job_dir)
            spec = ws.load_job(job_dir)
            print(
                f"accepted the draft into {job_dir / ws.JOB_FILE}: {len(ids)} question(s) added "
                f"({len(spec.questions)} total, {len(spec.requirements)} requirement(s), plan "
                f"{spec.plan.total_minutes if spec.plan else 0} min)",
                file=out,
            )
            return 0
        ratio = _parse_kind_ratio(args.kind_ratio)  # G28: refused before any model call
        chat, _ = _prep_chat(settings, out)
        langs = prep.session_languages(ws.load_job(job_dir).languages)
        reviewer = _pl_reviewer(settings, out, langs)  # W4b
        print(f"drafting interview prep for {job_dir.name} with {chat.name} ...", file=out)
        draft = prep.draft_job_prep(
            job_dir,
            chat,
            target_minutes=args.minutes,
            n_questions=args.questions,
            ratio=ratio,
            register=settings.pl_register,
            reviewer=reviewer,
        )
        _print_draft(draft, out)
        if draft.ungrounded:
            print(
                f"  !! {len(draft.ungrounded)} requirement(s) not found in the offer: "
                f"{', '.join(draft.ungrounded)} — kept as grounded=False; you decide",
                file=out,
            )
        for warning in draft.warnings:
            print(f"  !! {warning}", file=out)
        print(
            f"PENDING draft → {job_dir / prep.DRAFT_FILE} (job.json unchanged until "
            f"`{PROG} job accept {job_dir.name}`)",
            file=out,
        )
        return 0
    offers = [Path(f) for f in args.offer]
    pasted = _read_paste_file(Path(args.paste_file)) if args.paste_file else None
    languages = _parse_languages(args.languages, args.assess_language)
    for f in offers:  # validate before the job folder exists, so a bad doc leaves no job behind
        extract_text(f)
    folder = ws.create_job(root, args.title, languages)
    docs = ws.add_offer_docs(folder, offers, pasted) if (offers or pasted is not None) else []
    print(f"created job {folder.name} at {folder}", file=out)
    for doc in docs:
        print(f"  offer/{doc.name} ({doc.kind}, {doc.chars} chars) → {doc.text_file}", file=out)
    return 0


def cmd_interview(args: argparse.Namespace, settings: Settings, out) -> int:
    if args.interview_cmd in {"tailor", "accept-tailored"}:
        from . import prep  # noqa: PLC0415

        folder = Path(args.interview_dir).expanduser()
        if args.interview_cmd == "accept-tailored":
            ids = prep.accept_cv_draft(folder)
            print(
                f"added {len(ids)} cv_tailored question(s) to {folder / 'session.json'}: "
                f"{', '.join(ids)} (kept out of job.json and templates, D28/D29)",
                file=out,
            )
            return 0
        chat, forced_local = _prep_chat(settings, out, cv=True, send_docs=args.send_candidate_docs)
        langs = prep.session_languages(load_session(folder).languages)
        reviewer = _pl_reviewer(  # W4b: CV questions are candidate data (the tick rule)
            settings, out, langs, cv=True, send_docs=args.send_candidate_docs
        )
        print(f"drafting CV-tailored questions for {folder.name} with {chat.name} ...", file=out)
        try:
            questions = prep.draft_cv_questions(
                folder, chat, n=args.n, register=settings.pl_register, reviewer=reviewer
            )
        except ChatError as e:
            if not forced_local:
                raise
            raise ChatError(
                f"the CV stays on this machine without --send-candidate-docs, and the local model "
                f"is unreachable ({e}) — start the local model, or pass --send-candidate-docs to "
                f"send the CV to {settings.prep_api_provider_name()}"
            ) from e
        draft = prep.load_cv_draft(folder)
        for q in questions:
            flag = "  !! cv_quote not found in the CV" if q.id in draft.ungrounded else ""
            print(f"  {q.id} (cv: {draft.cv_quotes.get(q.id, '')!r}){flag}", file=out)
            for code, text in q.text.items():
                print(f"      {code}: {text}", file=out)
        _print_stats(draft.stats, out)
        print(
            f"PENDING draft → {folder / prep.CV_DRAFT_FILE} (accept with `{PROG} interview "
            f"accept-tailored {folder}`)",
            file=out,
        )
        return 0
    if args.interview_cmd == "rename":
        job_dir = ws.job_path(settings.workspace_dir, args.job_slug)
        check_session_id(args.interview)  # a bare folder name: never a path out of interviews/
        folder = job_dir / ws.INTERVIEWS_DIR / args.interview
        # the route's own function: .serve.lock refusal, taken-name refusal, one atomic rename.
        # (The web route's "a model task is running here" check needs the server's task board;
        # a second process cannot see it, so the CLI relies on .serve.lock only.)
        new = ws.rename_interview(folder, args.candidate)
        print(
            f"renamed interview {args.interview} → {new.name} ({new}); the consent record keeps "
            "the old spelling (D18)",
            file=out,
        )
        return 0
    job_dir = ws.job_path(settings.workspace_dir, args.job_slug)
    folder = ws.create_interview(
        job_dir, args.candidate, args.date, Path(args.cv) if args.cv else None
    )
    session = load_session(folder)
    print(
        f"created interview {folder} — {len(session.questions)} question(s); fill consent "
        f"before recording (D18); serve it with: {PROG} serve {folder}",
        file=out,
    )
    return 0


def cmd_template(args: argparse.Namespace, settings: Settings, out) -> int:
    root = settings.workspace_dir
    cmd = args.template_cmd
    if cmd == "list":
        for t in tpl.list_templates(root):
            print(f"{t.slug}\t{t.name}\t{len(t.questions)} question(s)", file=out)
        return 0
    if cmd == "show":
        t = tpl.load_template(root, args.name)
        print(f"{t.name} ({t.slug}) — created {t.created_at}", file=out)
        print(f"  languages {t.languages.primary}+{t.languages.secondary or '-'}", file=out)
        for q in t.questions:
            print(f"  {q.id}: {q.wording(t.languages.primary)}", file=out)
        if t.plan is not None:
            print(f"  plan: {t.plan.target_minutes} min target", file=out)
            for s in t.plan.sections:
                print(f"    {s.name} {s.minutes} min: {', '.join(s.question_ids)}", file=out)
        return 0
    if cmd == "delete":
        print(f"deleted {tpl.delete_template(root, args.name)}", file=out)
        return 0
    if cmd == "apply":
        job_dir = ws.job_path(root, args.job_slug)
        added = tpl.apply_template(job_dir, args.name, root=root)
        print(f"applied {args.name} to {job_dir.name}: {len(added)} question(s) added", file=out)
        return 0
    # save
    if args.job_slug:
        path, left_out = tpl.save_job_as_template(
            root, ws.job_path(root, args.job_slug), args.name, overwrite=args.force
        )
    else:
        path, left_out = tpl.save_session_as_template(
            root, Path(args.from_session), args.name, overwrite=args.force
        )
    print(f"saved template {path}", file=out)
    if left_out:
        print(
            f"  left out cv_tailored question(s) (candidate data, D29): {', '.join(left_out)}",
            file=out,
        )
    return 0


def _is_path_arg(value: str) -> bool:
    """A purge target is a folder path when it reads like one; otherwise a sessions/ id."""
    return "/" in value or "\\" in value or value.startswith(("~", "."))


def cmd_purge(args: argparse.Namespace, settings: Settings, out) -> int:
    target = args.session_id
    as_path = _is_path_arg(target)
    label = str(Path(target).expanduser()) if as_path else repr(target)
    if not args.yes:
        answer = input(f"delete ALL data of session {label}? [y/N] ")
        if answer.strip().lower() != "y":
            print("aborted", file=out)
            return 1
    if as_path:
        deleted = purge_bundle(Path(target))
    else:
        deleted = purge_session(settings.sessions_dir, target)
    print(f"purged {target}: {len(deleted)} file(s) deleted", file=out)
    return 0


def _write_atomic(path: Path, text: str) -> None:
    """Write-temp-then-rename so a crash never leaves a half-written report (house rule)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None, out=None) -> int:
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        settings = settings_from_args(args)
        if args.command == "info":
            return cmd_info(args, settings, out)
        if args.command == "new":
            _, folder = new_session(
                settings.sessions_dir, args.session_id, args.job, args.candidate
            )
            print(
                f"created {folder} — fill session.json and drop docs into {folder / 'docs'}",
                file=out,
            )
            return 0
        if args.command == "list":
            for p in list_sessions(settings.sessions_dir):
                print(p.name, file=out)
            return 0
        if args.command == "analyse":
            return cmd_analyse(args, settings, out)
        if args.command == "serve":
            return cmd_serve(args, settings, out)
        if args.command == "purge":
            return cmd_purge(args, settings, out)
        if args.command == "workspace":
            return cmd_workspace(args, settings, out)
        if args.command == "job":
            return cmd_job(args, settings, out)
        if args.command == "interview":
            return cmd_interview(args, settings, out)
        if args.command == "template":
            return cmd_template(args, settings, out)
        print(f"{args.command}: not built yet (see agent/project.md milestones)", file=out)
        return 2
    except (
        SettingsError,
        SessionNotFound,
        BadSessionId,
        FileExistsError,
        SessionLocked,
        IntakeError,
        ws.WorkspaceError,  # includes prep.PrepError (D29: reasons listed, nothing written)
        ChatError,
    ) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

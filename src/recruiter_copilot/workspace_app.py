"""The workspace app: home page + prep editor over one workspace folder (D28/D29 UI).

D14 (amended 11-24): a few hand-written pages — this module serves the workspace **home**
(``static/home.html``) and the **job page / prep editor** (``static/job.html``), FastAPI + plain
HTML/JS (shared ``static/workspace.css`` + ``static/workspace.js``), no build step, framework, CDN
or webfont, bound to loopback only. The **cockpit** stays its own app (``server.create_app``): one
bundle per process with its ``.serve.lock``. "Open cockpit" here spawns ``second-chair serve
<interview-dir> --port <free>`` as a CHILD process (own session, ``PR_SET_PDEATHSIG=SIGINT``, stop =
ONE SIGINT — ``procs``, shared with a desktop launcher) and this app stops its children
on exit.

Rules the routes keep:

- **Nothing applies without a click (D16/D29).** Generation writes the pending ``draft.json`` only;
  ``job.json`` changes on Accept (``prep.accept_draft``) or on Save of an edited bank, both through
  the same deterministic validator (``prep.validate_prep``). On a validator error nothing is saved
  and the reasons come back for the editor to show next to the fields they name.
- **Long model calls are background tasks** (``TaskBoard``): POST starts one, GET polls it. One
  generation at a time (one local model). No request blocks on the model.
- **Paths stay inside the workspace.** Every job / interview / report a request names goes through
  ``store.check_session_id`` (no ``..``, no separators) and is resolved and checked to sit under the
  workspace root (a symlink pointing out is refused). Uploads arrive as a raw request body (no
  multipart parser — ``python-multipart`` is not a dependency): the name comes from ``X-Filename``,
  is checked (no separators, no ``..``, supported suffix), the body is size-capped while it is read,
  staged in a ``.upload-<hex>/`` folder next to its destination and handed to the ``workspace`` /
  ``intake`` helpers, then the stage is removed. A CV is staged inside its interview folder, so
  candidate data never sits outside ``interviews/<…>/`` (D28).
- **Consent (D18).** The start-interview form records ``Consent{informed_by, informed_at=now,
  method, candidate_agreed}`` only when the recruiter ticks "candidate agreed" (never pre-ticked);
  a row can complete it later. The cockpit stays gated until it is complete.
- **No score, rank or verdict at prep (D11/SI2):** only the validator's fields reach a file.
- **SI1:** under ``PROFILE=api`` every payload says so (``disclosure.line``), and the pages show
  the line before "Generate" / "Tailor" send anything.
- **Prep's own profile (D12 amendment 11-26):** with an API key in the environment the job page
  offers "Draft with" local / api per run (``prep``); a request carries ``draft_with`` and
  ``send_candidate_docs`` (default false). On an api run the job documents go to the provider and
  the CV only with the tick — else the CV part drafts locally (``_PrepChats``), and an unreachable
  local model fails that part naming both options. The task says what it sends (``egress``).
- **Loopback only (D14):** besides the bind host, a request whose ``Host`` is not a loopback name is
  refused (DNS rebinding), and a state-changing request from another origin is refused.
- **Settings page (#2372; a new decision + D12/SI1 amendments proposed):** ``/settings`` + ``GET/PUT
  /api/settings`` + ``DELETE /api/settings/keys/{provider}``. A write there must ALSO prove it
  comes from this origin: a matching ``Origin``, or (no ``Origin``) ``Sec-Fetch-Site:
  same-origin`` — the general D14 rule lets an Origin-less write through, this one does not. API
  keys go through ``config.KeyStore`` (memory by default, ``keys.json`` 0600 on "Remember", the
  environment always wins); a reply says only ``set`` + source, never the key. Cockpit children
  get the keys through their ENVIRONMENT only (``config.api_key_env``), never their argv.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import date as date_cls
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import languages, prep, procs, ui_i18n
from . import templates as tpl
from . import workspace as ws
from .config import (
    API_KEY_FIELDS,
    BACKENDS,
    BY_FEATURE,
    CHAT_PROVIDER_PREFIXES,
    CLOUD_CHAT_MODELS,
    CLOUD_STT_MODELS,
    DEFAULT_ABANDONED_AFTER_DAYS,
    DEFAULT_ABANDONED_MAX_LINES,
    DEFAULT_ANALYSER_CONTEXT_TOKENS,
    DEFAULT_COCKPIT_PORT_COUNT,
    FEATURES,
    LOCKED_SOURCES,
    LOOPBACK_HOSTS,
    MAX_INTERVIEWER_NAME_CHARS,
    MODES,
    PL_REGISTERS,
    SETTINGS_SCHEMA,
    WHISPER_SIZES,
    KeyStore,
    Settings,
    api_key_env,
    api_key_shape_ok,
    backend_source,
    clean_model,
    cloud_features,
    effective_mode,
    feature_in_use,
    mode_source,
    model_missing_hint,
    model_source,
    read_settings_file,
    route_flag_args,
    route_for,
    route_problem,
    route_problems,
    stt_flag_args,
    write_settings_file,
)
from .info_pack import split_sections
from .intake import (
    MAX_BYTES,
    MAX_PROFILE_CHARS,
    SUPPORTED_SUFFIXES,
    CvProfile,
    IntakeError,
    check_size,
    cv_profile,
    cv_signal,
    extract_text,
)
from .llm import ANALYSIS_REFUSED_FILE, ChatError
from .models import (
    QUESTION_KINDS,
    Consent,
    Languages,
    OfferDoc,
    Question,
    Session,
    load_json,
    to_dict,
)
from .session_lock import SessionLocked, live_owner
from .store import (
    DOCS_DIR,
    SESSION_FILE,
    BadSessionId,
    SessionNotFound,
    check_session_id,
    purge_bundle,
    save_session,
)

logger = logging.getLogger("recruiter_copilot.workspace_app")

STATIC_DIR = Path(__file__).parent / "static"
PAGES = {
    "home": "home.html",
    "job": "job.html",
    "settings": "settings.html",
    # W6a (#2371): the top bar's other pages
    "interviews": "interviews.html",
    "candidates": "candidates.html",
    "templates": "templates.html",
}
ASSETS = {
    "workspace.css": "text/css; charset=utf-8",
    "workspace.js": "text/javascript; charset=utf-8",
    "i18n.js": "text/javascript; charset=utf-8",  # #2062 interface-language runtime
}

RESERVED_PORTS = procs.RESERVED_PORTS  # another local service's port — never bind or signal it
CHILD_PORT_SPAN = DEFAULT_COCKPIT_PORT_COUNT  # default span; Settings.cockpit_ports() is the range
CHILD_START_TIMEOUT_S = 30.0
CHILD_STOP_WAIT_S = procs.STOP_WAIT_S
GRACEFUL_SHUTDOWN_S = 5
UVICORN_STARTUP_FAILURE = 3  # uvicorn.run's own exit code when the port cannot be bound
MAX_FIELD_CHARS = 200
MAX_PASTE_BYTES = MAX_BYTES
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_MINUTES = 240
MAX_QUESTIONS = 30

UPLOAD_STAGE_PREFIX = ".upload-"
_REPORT_NAME = re.compile(r"^report_[A-Za-z0-9._-]{1,120}\.(html|md)$")
_LANG = re.compile(r"^[a-z]{2,3}$")

# Report HTML is ours (report.render_html: inline <style>, no script) — served with a CSP that
# lets nothing else load or run.
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'"
PAGE_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'none'"
)


class Refused(ValueError):
    """A request the workspace app will not carry out (HTTP status attached)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ── pure helpers (no FastAPI) ───────────────────────────────────────────────────────────────


def si1_line(settings: Settings) -> str:
    """The SI1 disclosure line (same text as ``cli.si1_disclosure_line``, D29; W3b: it names
    exactly the features that run in the cloud — "" when everything is local)."""
    return ui_i18n.si1_route_lines(settings)["en"]


def disclosure(settings: Settings) -> dict[str, Any]:
    """``line`` = the SI1 line; ``lines`` = it in each interface language (#2062), so a page
    switching language needs no new request. W3b: ``mode`` + ``cloud_features`` (the line names
    them); ``data_left_machine`` = an interview feature (audio / transcript) runs in the cloud."""
    lines = ui_i18n.si1_route_lines(settings)
    return {
        "profile": settings.profile.value,
        "mode": effective_mode(settings),
        "chat_provider": settings.chat_provider_name(),
        "data_left_machine": settings.data_leaves_machine(),
        "cloud_features": cloud_features(settings),
        "line": lines["en"],
        "lines": lines,
    }


# ── interview prep's own profile (D12 amendment 11-26, #2055) ───────────────────────────────

DRAFT_WITH = ("local", "api")


def prep_cloud_available(settings: Settings) -> bool:
    """W3b: the "Draft with" picker offers the cloud only outside local-only mode and only when
    the prep row's cloud route has a usable key (never a key alone: SI1, local by default)."""
    return effective_mode(settings) != "local" and route_problem(settings, "prep", "cloud") is None


def prep_view(settings: Settings, local_reachable: bool | None = None) -> dict[str, Any]:
    """What the job page's "Draft with" picker shows: ``api`` is present only in mix / cloud mode
    with a usable key (otherwise no picker, the page keeps its single line). Never carries a
    key. The default is the prep row's backend. ``local.reachable`` (#2048): ``False`` = the
    local model did not answer, so the page says an api run's CV questions need the tick;
    ``None`` = not checked (no picker)."""
    available = prep_cloud_available(settings)
    default = settings.effective_prep_profile().value
    return {
        "api_available": available,
        "default": default if available else "local",
        "local": {
            "provider": "ollama",
            "model": route_for(settings, "prep", "local").model,
            "reachable": local_reachable,
        },
        "api": (
            {"provider": settings.prep_api_provider_name(), "model": settings.prep_api_model()}
            if available
            else None
        ),
    }


@dataclass(frozen=True)
class PrepChoice:
    """One prep run's choice: ``use_api`` = the job part drafts on the API; ``send_docs`` = the
    recruiter ticked "send candidate documents" for THIS run (never a default, SI1)."""

    use_api: bool
    send_docs: bool

    @property
    def cv_on_api(self) -> bool:
        return self.use_api and self.send_docs


def prep_choice(payload: dict[str, Any], settings: Settings) -> PrepChoice:
    """``draft_with`` (``local`` | ``api``; default = the prep profile) and
    ``send_candidate_docs`` (default false) from a prepare / generate / tailor request.
    ``api`` without a key in the environment is refused before anything is sent."""
    raw = payload.get("draft_with")
    if raw is None:
        raw = settings.effective_prep_profile().value
    if raw not in DRAFT_WITH:
        raise Refused("draft_with must be 'local' or 'api'", 422)
    send = payload.get("send_candidate_docs", False)
    if not isinstance(send, bool):
        raise Refused("send_candidate_docs must be true or false", 422)
    use_api = raw == "api"
    if use_api and not settings.api_key_present():
        raise Refused(
            "drafting with the API needs an API key — add one on the Settings page (or "
            "OPENAI_API_KEY / ANTHROPIC_API_KEY in the environment), or draft with the local model",
            422,
        )
    if use_api and effective_mode(settings) == "local":
        raise Refused(
            "local-only mode: nothing leaves this machine — choose mix or cloud on the Settings "
            "page to draft with a cloud model, or draft with the local model",
            422,
        )
    if use_api and (problem := route_problem(settings, "prep", "cloud")):
        raise Refused(problem, 422)
    return PrepChoice(use_api=use_api, send_docs=send and use_api)


def cv_local_unreachable(provider: str, cause: Exception) -> ChatError:
    """The CV part of an api run without the tick drafts locally; when the local model is not
    there it fails with BOTH options named — never a silent fallback to sending (SI1)."""
    return ChatError(
        f"the CV questions are drafted on this machine because the CV was not ticked to go to "
        f"{provider}, and the local model is unreachable ({cause}) — start the local model, or "
        f"tick 'Send the candidate's CV to {provider}' for this run"
    )


# ── the Settings page (#2372) ───────────────────────────────────────────────────────────────

# The page's editable fields → the Settings fields behind each (``default_languages`` is one
# field of three selects). W3b (#2383/#2370) adds its routing fields here and in ``runs_view``.
PAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "interviewer_name": ("interviewer_name",),
    "default_languages": (
        "default_primary_language",
        "default_secondary_language",
        "default_assess_language",
    ),
    "keep_audio": ("keep_audio",),
    # W4b (#2374): Polish questions — the register and the PL review pass (the pl_wording row)
    "pl_register": ("pl_register",),
    "pl_review": ("pl_review",),
}
SETTINGS_PATH_PREFIX = "/api/settings"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _chat_value(provider: str, model: str) -> str:
    """A cloud chat choice as the picker's value: ``anthropic:<m>`` / ``openai:<m>``."""
    prefix = next(p for p, name in CHAT_PROVIDER_PREFIXES.items() if name == provider)
    return f"{prefix}:{model}"


def _model_cell(settings: Settings, name: str, backend: str) -> dict[str, Any]:
    r = route_for(settings, name, backend)
    value = _chat_value(r.provider, r.model) if r.kind == "chat" and backend == "cloud" else r.model
    src = model_source(settings, name, backend)
    return {"value": value, "provider": r.provider, "source": src, "locked": src in LOCKED_SOURCES}


def runs_view(settings: Settings) -> dict[str, Any]:
    """The run-mode table (W3b #2383 / #2370): ``mode`` (local | mix | cloud) and one row per
    feature (``config.FEATURES``) — its backend, provider and model, the model of either backend
    (``models``), where each came from and whether the CLI / environment locks it, and
    ``problem`` = why a cloud row cannot run (no usable key). The pre-W3b keys stay. Setting a
    key never changes a mode or a route. ``stt_anthropic_only``: only an Anthropic key is held,
    so cloud transcription cannot run (Anthropic has no transcription endpoint)."""
    prep_source = settings.sources.get("prep_profile")
    msrc = mode_source(settings)
    rows = []
    for f in FEATURES:
        r = route_for(settings, f.name)
        bsrc = backend_source(settings, f.name)
        in_use = feature_in_use(settings, f.name)
        problem = route_problem(settings, f.name) if in_use else None
        rows.append(
            {
                "name": f.name,
                "kind": f.kind,
                "backend": r.backend,
                "provider": r.provider,
                "model": r.model,
                "backend_source": bsrc,
                "backend_locked": bsrc in LOCKED_SOURCES,
                "models": {b: _model_cell(settings, f.name, b) for b in BACKENDS},
                "in_use": in_use,
                "problem": problem,  # the machine form (English); the page shows ``problems``
                "problems": (
                    {lang: ui_i18n.localize(problem, lang) for lang in ui_i18n.UI_LANGS}
                    if problem
                    else None
                ),
            }
        )
    return {
        "profile": settings.profile.value,
        "profile_source": settings.sources.get("profile", "default"),
        "prep_profile": settings.effective_prep_profile().value,
        "prep_follows_profile": settings.prep_profile is None,
        "prep_profile_source": prep_source or "default",
        "data_leaves_machine": settings.data_leaves_machine(),
        "editable": True,
        "mode": effective_mode(settings),
        "mode_source": msrc,
        "mode_locked": msrc in LOCKED_SOURCES,
        "features": rows,
        "cloud_features": cloud_features(settings),
        "keys": {
            "chat": settings.api_key_present(),
            "stt": bool(settings.openai_api_key),
        },
        "stt_anthropic_only": bool(settings.anthropic_api_key and not settings.openai_api_key),
        "lines": ui_i18n.si1_route_lines(settings),
    }


# ── the model picker (#2370): what each row can choose, with size, window and warnings ──────

# D23 (amended 12-01): an analysis window below this cuts real-call prompts (#2381).
ANALYSIS_MIN_WINDOW = DEFAULT_ANALYSER_CONTEXT_TOKENS
WHISPER_NAMES = frozenset(name for name, _mb, _gpu in WHISPER_SIZES)


def model_catalogue(
    settings: Settings,
    local_models: list[dict[str, Any]] | None,
    vram_free_mib: int | None,
) -> dict[str, Any]:
    """The picker's options (pure). ``local_models`` = Ollama's ``/api/tags`` + ``/api/show``
    rows (``llm.ollama_models``; None = Ollama did not answer); the local STT options are the
    faster-whisper sizes the code supports; the cloud options are the CONFIGURED lists (no
    network call lists them). ``vram_free_mib`` None = unknown (no nvidia-smi answer)."""
    chat = [{**m, "installed": True} for m in local_models or []]
    known = {m["name"] for m in chat}
    wanted = {route_for(settings, f.name, "local").model for f in FEATURES if f.kind == "chat"}
    for name in sorted(wanted - known):  # chosen / default but not (known to be) installed
        chat.append({"name": name, "size_mib": None, "window": None, "installed": False})
    return {
        "local_chat": chat,
        "ollama_answered": local_models is not None,
        "local_stt": [
            {"name": n, "size_mib": mb, "vram_mib": gpu, "window": None}
            for n, mb, gpu in WHISPER_SIZES
        ],
        "cloud_chat": {
            prefix: [{"value": f"{prefix}:{m}", "name": m, "window": w} for m, w in models]
            for prefix, models in CLOUD_CHAT_MODELS.items()
        },
        "cloud_stt": [{"value": m, "name": m, "window": None} for m in CLOUD_STT_MODELS],
        "vram_free_mib": vram_free_mib,
        "analysis_min_window": ANALYSIS_MIN_WINDOW,
    }


def _local_info(catalogue: dict[str, Any], kind: str, model: str) -> dict[str, Any] | None:
    rows = catalogue["local_chat"] if kind == "chat" else catalogue["local_stt"]
    return next((m for m in rows if m["name"] == model), None)


def _cloud_window(catalogue: dict[str, Any], provider: str, model: str) -> int | None:
    prefix = next((p for p, n in CHAT_PROVIDER_PREFIXES.items() if n == provider), "")
    for m in catalogue["cloud_chat"].get(prefix, []):
        if m["name"] == model:
            return m["window"]
    return None


def route_warnings(settings: Settings, catalogue: dict[str, Any]) -> dict[str, list[dict]]:
    """feature → warnings (pure; codes the page words in EN + PL):
    ``vram`` / ``vram_unknown`` — a LOCAL model that will not fit the free GPU memory (or the free
    memory is unknown); ``window`` / ``window_unknown`` — the analysis model's window is below
    16384 (D23 amended 12-01); ``second_model`` — a local prep / matcher model other than the
    local analysis one loads a second large model next to it (G16)."""
    free = catalogue.get("vram_free_mib")
    out: dict[str, list[dict]] = {}
    analysis = route_for(settings, "analysis")
    for f in FEATURES:
        if not feature_in_use(settings, f.name):
            continue
        r = route_for(settings, f.name)
        warns: list[dict] = []
        info = _local_info(catalogue, f.kind, r.model) if r.backend == "local" else None
        if r.backend == "local":
            need = (info or {}).get("vram_mib" if f.kind == "stt" else "size_mib")
            if free is None:
                warns.append({"code": "vram_unknown", "model": r.model})
            elif need and need > free:
                warns.append({"code": "vram", "model": r.model, "need": need, "free": free})
        if f.name == "analysis":
            if r.backend == "local":
                window = (info or {}).get("window")
            else:
                window = _cloud_window(catalogue, r.provider, r.model)
            if window is None and r.backend == "local":
                warns.append({"code": "window_unknown", "model": r.model})
            elif window is not None and window < ANALYSIS_MIN_WINDOW:
                warns.append(
                    {
                        "code": "window",
                        "model": r.model,
                        "window": window,
                        "min": ANALYSIS_MIN_WINDOW,
                    }
                )
        if (
            f.name in ("prep", "pl_wording", "matcher_llm")
            and r.backend == "local"
            and analysis.backend == "local"
            and r.model != analysis.model
        ):
            warns.append(
                {
                    "code": "second_model",
                    "model": r.model,
                    "analysis_model": analysis.model,
                    "size": (info or {}).get("size_mib"),
                }
            )
        if warns:
            out[f.name] = warns
    return out


def parse_runs(payload: object, settings: Settings) -> dict[str, Any] | None:
    """``PUT /api/settings`` ``runs`` → the checked change: ``{"mode": m | None, "backends":
    {f: b}, "models": {"<f>.<b>": m}}`` holding only what CHANGES (the page sends the whole
    table). A changed value the CLI / environment sets → 409; an unknown feature / backend / a
    bad model → 422; a cloud row without a usable key → 422 with why (never a fallback)."""
    if payload is None:
        return None
    if not isinstance(payload, dict) or set(payload) - {"mode", "features"}:
        raise Refused("runs must be an object with mode and features", 422)
    change: dict[str, Any] = {"mode": None, "backends": {}, "models": {}}
    mode = payload.get("mode")
    if mode is not None:
        if mode not in MODES:
            raise Refused("mode must be local, mix or cloud", 422)
        if mode != effective_mode(settings):
            src = mode_source(settings)
            if src in LOCKED_SOURCES:
                raise Refused(_lock_message("the run mode", src), 409)
            change["mode"] = mode
    rows = payload.get("features") or {}
    if not isinstance(rows, dict):
        raise Refused("runs features must be an object (feature → backend, model)", 422)
    # rows are compared with the routes UNDER THE NEW MODE (a switch to mix keeps cloud rows)
    base = settings
    if change["mode"]:
        base = replace(settings, mode=change["mode"], sources=_trial_sources(settings, change))
    new_mode = effective_mode(base)
    for name, row in rows.items():
        if name not in BY_FEATURE or not isinstance(row, dict) or set(row) - {"backend", "model"}:
            raise Refused(
                "unknown feature row — use prep, analysis, matcher_llm, stt_live or stt_posthoc "
                "with backend and model",
                422,
            )
        current = route_for(base, name).backend
        backend = row.get("backend", current)
        if backend not in BACKENDS:
            raise Refused(f"{name}: backend must be local or cloud", 422)
        if new_mode != "mix":
            backend = new_mode  # local / cloud mode: every row runs there (no per-row choice)
        elif backend != current:
            src = backend_source(base, name)
            if src in LOCKED_SOURCES:
                raise Refused(_lock_message(f"where {name} runs", src), 409)
            change["backends"][name] = backend
        if "model" in row:
            try:
                model = clean_model(row["model"])
            except ValueError as e:
                raise Refused(f"{name}: the model {e}", 422) from None
            if BY_FEATURE[name].kind == "stt" and backend == "local" and model:
                if model not in WHISPER_NAMES:
                    raise Refused(
                        f"{name}: choose a faster-whisper size from the list (never distil-*)", 422
                    )
            current = _model_cell(settings, name, backend)["value"]
            if model and model != current:
                src = model_source(settings, name, backend)
                if src in LOCKED_SOURCES:
                    raise Refused(_lock_message(f"the {name} model", src), 409)
                change["models"][f"{name}.{backend}"] = model
    if change["mode"] is None and not change["backends"] and not change["models"]:
        return change
    trial = replace(
        settings,
        mode=change["mode"] or settings.mode,
        feature_backend={**settings.feature_backend, **change["backends"]},
        feature_model={**settings.feature_model, **change["models"]},
        sources=_trial_sources(settings, change),
    )
    problems = route_problems(trial)
    if problems:
        raise Refused(next(iter(problems.values())), 422)
    return change


def _with_keys(settings: Settings, changes: list[KeyChange]) -> Settings:
    """A trial copy holding the keys this same Save adds (a key typed together with a switch
    to the cloud satisfies that switch); ``settings`` itself when the Save adds none."""
    new = {API_KEY_FIELDS[ch.provider][0]: ch.value for ch in changes if ch.value is not None}
    return replace(settings, **new, sources=dict(settings.sources)) if new else settings


def default_model_probe(settings: Settings) -> tuple[list[dict[str, Any]] | None, int | None]:
    """The local Ollama's models (``llm.ollama_models``: /api/tags + /api/show, bounded) and the
    free GPU memory (``cli.gpu_free_mib``: nvidia-smi). Never a cloud call; never raises."""
    from .cli import gpu_free_mib  # noqa: PLC0415 — the one nvidia-smi helper
    from .llm import ollama_models  # noqa: PLC0415

    return ollama_models(settings), gpu_free_mib()


def _lock_message(what: str, src: str) -> str:
    if src == "cli":
        return f"{what} is set on the command line — change it there"
    return f"{what} is set by the environment — change it there"


def _trial_sources(settings: Settings, change: dict[str, Any]) -> dict[str, str]:
    sources = dict(settings.sources)
    if change["mode"]:
        sources["mode"] = "settings"
    for name in change["backends"]:
        sources[f"feature_backend.{name}"] = "settings"
    for key in change["models"]:
        sources[f"feature_model.{key}"] = "settings"
    return sources


def apply_runs(settings: Settings, change: dict[str, Any], stored: dict[str, Any]) -> None:
    """Write a checked ``parse_runs`` change into ``stored`` (settings.json values) and onto
    ``settings`` (the running workspace sees it at once; new cockpits get it as flags)."""
    if change["mode"]:
        stored["mode"] = change["mode"]
    table = {k: dict(v) for k, v in (stored.get("features") or {}).items()}
    for name, backend in change["backends"].items():
        table.setdefault(name, {})["backend"] = backend
    for key, model in change["models"].items():
        name, _, backend = key.partition(".")
        table.setdefault(name, {})[backend] = model
    if table:
        stored["features"] = table
    sources = _trial_sources(settings, change)
    if change["mode"]:
        settings.mode = change["mode"]
    settings.feature_backend = {**settings.feature_backend, **change["backends"]}
    settings.feature_model = {**settings.feature_model, **change["models"]}
    settings.sources.update(sources)


def _field_source(settings: Settings, names: tuple[str, ...]) -> str:
    """One page field's source: a locked layer wins (any of its settings), else the first."""
    srcs = [settings.sources.get(n, "default") for n in names]
    return next((s for s in srcs if s in LOCKED_SOURCES), srcs[0])


def _field_value(settings: Settings, page_field: str) -> Any:
    if page_field == "default_languages":
        return {
            "primary": settings.default_primary_language,
            "secondary": settings.default_secondary_language,
            "assess_language": settings.default_assess_language,
        }
    return getattr(settings, PAGE_FIELDS[page_field][0])


def settings_view(settings: Settings, keys: KeyStore) -> dict[str, Any]:
    """``GET /api/settings`` (schema 1). Keys: ``set`` + ``source`` (env | memory | remembered)
    only — NEVER the key. Fields: value, source (cli | env | settings | env_file | default),
    ``locked`` = set by the command line / environment (the page shows it, never overrides)."""
    fields_out = {}
    for page_field, names in PAGE_FIELDS.items():
        src = _field_source(settings, names)
        fields_out[page_field] = {
            "value": _field_value(settings, page_field),
            "source": src,
            "locked": src in LOCKED_SOURCES,
        }
    return {
        "schema": SETTINGS_SCHEMA,
        "keys": keys.view(),
        "fields": fields_out,
        "runs": runs_view(settings),
        "config_dir": str(settings.config_dir),
        "languages": languages.languages_view(),
    }


def _locked_refusal(settings: Settings, page_field: str) -> Refused | None:
    src = _field_source(settings, PAGE_FIELDS[page_field])
    if src == "env":
        return Refused(f"{page_field} is set by the environment — change it there", 409)
    if src == "cli":
        return Refused(f"{page_field} is set on the command line — change it there", 409)
    return None


def parse_settings_fields(payload: object, settings: Settings) -> dict[str, Any]:
    """``PUT /api/settings`` ``fields`` → Settings field → value, all checked first (nothing is
    applied when one is refused). A field set by the CLI / environment is refused (409)."""
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise Refused("fields must be an object", 422)
    out: dict[str, Any] = {}
    for page_field, value in payload.items():
        if page_field not in PAGE_FIELDS:
            raise Refused(
                "unknown settings field — use interviewer_name, default_languages, keep_audio, "
                "pl_register or pl_review",
                422,
            )
        refused = _locked_refusal(settings, page_field)
        if refused is not None:
            raise refused
        if page_field == "interviewer_name":
            name = _text(
                {"interviewer_name": value}, "interviewer_name", limit=MAX_INTERVIEWER_NAME_CHARS
            )
            if any(ord(c) < 32 for c in name):
                raise Refused("interviewer_name has control characters", 422)
            out["interviewer_name"] = name
        elif page_field == "keep_audio":
            if not isinstance(value, bool):
                raise Refused("keep_audio must be true or false", 422)
            out["keep_audio"] = value
        elif page_field == "pl_review":  # W4b (#2374)
            if not isinstance(value, bool):
                raise Refused("pl_review must be true or false", 422)
            out["pl_review"] = value
        elif page_field == "pl_register":
            if value not in PL_REGISTERS:
                raise Refused("pl_register must be formal or informal", 422)
            out["pl_register"] = value
        else:
            if not isinstance(value, dict):
                raise Refused(
                    "default_languages must be an object (primary, secondary, assess_language)", 422
                )
            langs = parse_languages(
                value.get("primary"), value.get("secondary"), value.get("assess_language")
            )
            for code in (langs.primary, langs.secondary):
                if code and not languages.is_supported(code):
                    raise Refused(f"language {code!r}: choose one from the list", 422)
            out["default_primary_language"] = langs.primary
            out["default_secondary_language"] = langs.secondary or ""
            out["default_assess_language"] = langs.assess_language or ""
    return out


@dataclass(frozen=True)
class KeyChange:
    provider: str
    value: str | None  # a new key, or None = keep the held one
    remember: bool | None  # None = leave the tick as it is


def parse_key_changes(payload: object, keys: KeyStore) -> list[KeyChange]:
    """``PUT /api/settings`` ``keys`` → checked changes. A refusal never quotes the key."""
    if payload is None:
        return []
    if not isinstance(payload, dict):
        raise Refused("keys must be an object", 422)
    out: list[KeyChange] = []
    for provider, entry in payload.items():
        if provider not in API_KEY_FIELDS:
            raise Refused("unknown key provider — use anthropic or openai", 422)
        if not isinstance(entry, dict):
            raise Refused("each key entry must be an object (value, remember)", 422)
        value = entry.get("value")
        if value is not None and not isinstance(value, str):
            raise Refused(f"the {provider} key must be text", 422)
        value = (value or "").strip() or None
        remember = entry.get("remember")
        if remember is not None and not isinstance(remember, bool):
            raise Refused("remember must be true or false", 422)
        if value is None and remember is None:
            continue
        if keys.env_locked(provider):
            raise Refused(
                f"the {provider} key is set by the environment ({API_KEY_FIELDS[provider][1]}) — "
                "it wins over the page; change it there",
                409,
            )
        if value is not None and not api_key_shape_ok(value):
            raise Refused(
                f"the {provider} key does not look like an API key — paste it whole: 8 to 512 "
                "characters, no spaces or line breaks",
                422,
            )
        if value is None and keys.source[provider] is None:
            raise Refused(f"there is no {provider} key to remember — paste it first", 422)
        out.append(KeyChange(provider, value, remember))
    return out


def inside_folder(folder: Path, path: Path) -> bool:
    """D18: is ``path`` (resolved) ``folder`` or under it? Keys never sit with candidate data."""
    f, p = folder.resolve(), path.resolve()
    return p == f or p.is_relative_to(f)


# G15: Ollama's answer for a model it does not have ('model "x" not found, try pulling it first')
_OLLAMA_NO_MODEL = re.compile(r"""model ['"](?P<m>[^'"]+)['"] not found""")


def with_model_hint(message: str) -> str:
    """A model error the page shows gets ONE line on how to build / pull the model (G15)."""
    m = _OLLAMA_NO_MODEL.search(message)
    if m is None or "is not installed" in message:
        return message
    return f"{message} — {model_missing_hint(m['m'])}"


def safe_upload_name(raw: str | None) -> str:
    """The checked file name from an ``X-Filename`` header (URI-encoded by the page).

    Refused (``IntakeError``): empty, any path separator, ``..``, a leading dot, control
    characters, or a type intake cannot read. The stored name is slugged later by
    ``workspace.store_document``; this name only has to be a safe single path component."""
    name = unquote(raw or "").strip()
    if not name:
        raise IntakeError("the upload has no file name (X-Filename)")
    if "/" in name or "\\" in name or ".." in name or name.startswith("."):
        raise IntakeError(f"{name!r}: a file name only — no folders, no '..'")
    if any(ord(c) < 32 or ord(c) == 127 for c in name) or len(name) > 160:
        raise IntakeError("the file name has control characters or is too long")
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IntakeError(
            f"{name}: unsupported type {suffix or '(none)'} — use PDF, DOCX, MD or TXT, "
            "or paste the text"
        )
    return name


def inside(root: Path, path: Path) -> Path:
    """``path`` resolved; refused when it (or a symlink in it) leads outside ``root``."""
    real_root = Path(root).expanduser().resolve()
    if path.is_symlink():
        raise Refused(f"{path.name}: a symlink — refused", 403)
    real = path.resolve()
    if real != real_root and not real.is_relative_to(real_root):
        raise Refused("that path is outside the workspace", 403)
    return real


def parse_languages(primary: object, secondary: object, assess: object) -> Languages:
    def code(v: object) -> str | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        if not isinstance(v, str) or not _LANG.match(v.strip().lower()):
            raise Refused(f"language {v!r}: use a 2-3 letter code such as pl or en", 422)
        return v.strip().lower()

    p = code(primary) or "en"
    s = code(secondary)
    a = code(assess)
    if s == p:
        s = None
    if a is not None and a not in {p, s}:
        raise Refused(f"the assessed language {a!r} must be one of the session languages", 422)
    return Languages(primary=p, secondary=s, assess_language=a)


def _text(payload: dict[str, Any], key: str, *, required: bool = False, limit: int = 0) -> str:
    v = payload.get(key, "")
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise Refused(f"{key} must be text", 422)
    v = v.strip()
    if required and not v:
        raise Refused(f"{key} is required", 422)
    if v and len(v) > (limit or MAX_FIELD_CHARS):
        raise Refused(f"{key} is too long (max {limit or MAX_FIELD_CHARS} characters)", 422)
    return v


def _int(payload: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    v = payload.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise Refused(f"{key} must be a whole number", 422)
    if not lo <= int(v) <= hi:
        raise Refused(f"{key} must be between {lo} and {hi}", 422)
    return int(v)


def kind_ratio_from(payload: dict[str, Any]) -> dict[str, int]:
    """#2373: the generate / prepare form's question-type mix (``kind_ratio``, percent per type,
    whole numbers 0–100 adding up to 100); absent = ``prep.DEFAULT_KIND_RATIO``. Refused (422,
    localised) otherwise — the page checks the same before it sends."""
    raw = payload.get("kind_ratio")
    if raw is None:
        return dict(prep.DEFAULT_KIND_RATIO)
    errors = prep.kind_ratio_errors(raw)
    if errors:
        raise Refused(errors[0], 422)
    return prep.kind_ratio(raw)


def consent_from(payload: object) -> Consent | None:
    """The consent record a form sent, or None when "candidate agreed" is not ticked.

    Ticked but incomplete (no "informed by" / "how") is refused — never half a record."""
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise Refused("consent must be an object", 422)
    agreed = payload.get("candidate_agreed", False)
    if not isinstance(agreed, bool):
        raise Refused("candidate_agreed must be true or false", 422)
    informed_by = _text(payload, "informed_by")
    method = _text(payload, "method")
    if not agreed:
        return None
    if not informed_by or not method:
        raise Refused(
            "consent: say who informed the candidate and how, then tick 'candidate agreed'", 422
        )
    return Consent(
        informed_by=informed_by, informed_at=ws.now_iso(), method=method, candidate_agreed=True
    )


MAX_FORM_HEADER_CHARS = 4096


def interview_header(raw: str | None) -> dict[str, Any]:
    """The start-interview form carried in ``X-Interview`` (URI-encoded JSON) beside a CV body."""
    if not raw:
        raise Refused("the interview form is missing (X-Interview)", 400)
    if len(raw) > MAX_FORM_HEADER_CHARS:
        raise Refused("the interview form is too long", 400)
    try:
        obj = json.loads(unquote(raw))
    except json.JSONDecodeError as e:
        raise Refused(f"the interview form is not JSON ({e})", 400) from e
    if not isinstance(obj, dict):
        raise Refused("the interview form must be a JSON object", 400)
    return obj


def _raw_session(folder: Path) -> Session:
    """``session.json`` as stored — NOT ``store.load_session``, which folds the CV text in."""
    path = folder / SESSION_FILE
    if not path.is_file():
        raise SessionNotFound(str(path))
    return load_json(Session, path)


def has_cv(folder: Path) -> bool:
    docs = folder / DOCS_DIR
    return docs.is_dir() and any(p.stem == "cv" for p in docs.iterdir() if p.is_file())


def cv_flags(job_folder: Path, docs: list[OfferDoc]) -> dict[str, list[dict[str, object]]]:
    """#2375: offer document name → the cues that make it read like a CV (only those that do).
    Deterministic (``intake.cv_signal``); a warning for the recruiter, nothing is moved."""
    out: dict[str, list[dict[str, object]]] = {}
    for doc in docs:
        sig = cv_signal(ws.offer_doc_text(job_folder, doc))
        if sig.looks_like_cv:
            out[doc.name] = [c.as_dict() for c in sig.cues]
    return out


def cv_hint_from(payload: dict[str, Any]) -> CvProfile | None:
    """#2376: the name/title a model fallback found before the interview existed (the page sends
    it back with the form). Used only when the rules still find nothing in the stored CV."""
    raw = payload.get("cv_hint")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise Refused("cv_hint must be an object", 422)
    name = _text(raw, "name", limit=MAX_PROFILE_CHARS)
    title = _text(raw, "title", limit=MAX_PROFILE_CHARS)
    return CvProfile(name, title, "model") if (name or title) else None


def interview_view(job_slug: str, folder: Path, cockpit_url: str | None) -> dict[str, Any]:
    session = _raw_session(folder)
    owner = live_owner(folder)
    reports = ws._reports_in(folder)  # noqa: SLF001 — same package, one definition of "report"
    job_info = ws.job_info_text(folder.parent.parent)  # interviews/<name> → the job folder
    own_info = ws.interview_info_text(folder)
    return {
        "name": folder.name,
        "job": job_slug,
        "date": folder.name[:10],
        "candidate": session.candidate.display_name,
        "status": ws.interview_status(folder),
        "consent_ok": session.consent.is_complete,
        "consent": to_dict(session.consent),
        "questions": len(session.questions),
        "cv_tailored": [q.id for q in session.questions if q.cv_tailored],
        "has_cv": has_cv(folder),
        "has_cv_draft": (folder / prep.CV_DRAFT_FILE).is_file(),
        # D28 note 11-25 (#2052): the candidate's other documents and the job's info pack copy
        "docs": {kind: ws.has_document(folder, kind) for kind in ws.CANDIDATE_DOC_STEMS},
        # #2375: the three candidate documents together (stored file name, "" = none)
        "doc_files": {kind: ws.candidate_doc_name(folder, kind) for kind in ws.CANDIDATE_KINDS},
        # #2376: the current title read from the CV (a suggestion; "" = none found)
        "cv_title": ws.load_cv_profile(folder).title,
        "has_info": bool(own_info),
        "info_current": own_info == job_info,
        "served": owner is not None,
        "served_by_pid": owner.get("pid") if owner else None,
        "cockpit_url": cockpit_url,
        "reports": [
            {"name": p.name, "url": f"/report/{job_slug}/{folder.name}/{p.name}"} for p in reports
        ],
        "analysis_refused": analysis_refused(folder),  # #2381: None unless the last run refused
        "path": str(folder),
    }


def interview_row(
    job_slug: str,
    job_title: str,
    folder: Path,
    cockpit_url: str | None,
    *,
    today: date_cls | None = None,
    max_lines: int = DEFAULT_ABANDONED_MAX_LINES,
    after_days: int = DEFAULT_ABANDONED_AFTER_DAYS,
) -> dict[str, Any]:
    """W6a (#2371): one interview on the Interviews / Candidates pages — what the list needs, no
    document text. ``state`` is derived from the folder (``workspace.interview_state``). W6b
    (#2380): + ``abandoned`` (``workspace.is_abandoned``; the page offers Delete…, nothing here
    deletes), its transcript line count and the file count a purge would remove."""
    session = _raw_session(folder)
    consent_ok = session.consent.is_complete
    served = live_owner(folder) is not None
    return {
        "job": job_slug,
        "job_title": job_title,
        "name": folder.name,
        "date": folder.name[:10],  # the same date the job page shows
        "created_at": session.created_at,
        "candidate": session.candidate.display_name,
        "state": ws.interview_state(folder, consent_ok),
        "consent_ok": consent_ok,
        "served": served,
        "cockpit_url": cockpit_url,
        "reports": [
            {"name": p.name, "url": f"/report/{job_slug}/{folder.name}/{p.name}"}
            for p in ws._reports_in(folder)  # noqa: SLF001 — one definition of "report"
        ],
        # the job page opened at this interview (its row marked, breadcrumb Workspace › Job › it)
        "job_url": f"/job/{job_slug}?iv={folder.name}",
        "transcript_lines": ws.transcript_lines(folder),
        "abandoned": ws.is_abandoned(
            folder,
            live=served or cockpit_url is not None,
            today=today or date_cls.today(),
            max_lines=max_lines,
            after_days=after_days,
            created_at=session.created_at,
        ),
        "files": ws.folder_file_count(folder),
    }


def newest_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interviews by date, newest first; the same day → the later-created first."""
    return sorted(rows, key=lambda r: (r["date"], r["created_at"], r["name"]), reverse=True)


def candidate_key(name: str) -> str:
    """Interviews of one candidate across jobs: the display name slugged the way folders are
    (case, spaces and Polish letters folded). There is no candidate id (D28): two people with
    the same name share a group — the page shows each interview's job and date."""
    return ws.slugify(name, fallback="candidate")


def group_by_candidate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` (newest first) grouped by candidate; a group is named as in its newest interview;
    groups sorted by name."""
    groups: dict[str, dict[str, Any]] = {}
    for row in newest_first(rows):
        key = candidate_key(row["candidate"])
        group = groups.setdefault(key, {"key": key, "name": row["candidate"], "interviews": []})
        group["interviews"].append(row)
    out = []
    for g in groups.values():
        ivs = g["interviews"]
        out.append(
            {
                **g,
                "jobs": len({iv["job"] for iv in ivs}),
                "reports": sum(len(iv["reports"]) for iv in ivs),
                "latest": ivs[0]["date"],
            }
        )
    return sorted(out, key=lambda g: (g["name"].casefold(), g["key"]))


def analysis_refused(folder: Path) -> dict[str, Any] | None:
    """#2381: the record `analyse` leaves when it refuses a prompt that cannot fit the model's
    window (``llm.ANALYSIS_REFUSED_FILE``) — model, window, estimated need, question ids, when.
    Only those typed fields reach the page; an unreadable or foreign file is ignored."""
    path = folder / ANALYSIS_REFUSED_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        return {
            "model": str(raw.get("model", ""))[:80],
            "window": int(raw.get("window", 0)),
            "need": int(raw.get("need", 0)),
            "questions": [str(q)[:40] for q in raw.get("questions", [])][:50],
            "at": str(raw.get("at", ""))[:32],
        }
    except (TypeError, ValueError):
        return None


def info_view(text: str) -> dict[str, Any] | None:
    """The job's info pack for the page: its ``##`` section headings (what the cockpit can answer
    from, D26) and size; None = no pack."""
    if not text.strip():
        return None
    return {"chars": len(text), "sections": [s.heading for s in split_sections(text)]}


def editor_reply(payload: dict[str, Any]) -> dict[str, Any]:
    """The editor's body in the validator's reply shape (requirements, questions, plan)."""
    plan = payload.get("plan")
    return {
        "requirements": payload.get("requirements"),
        "questions": payload.get("questions"),
        "plan": {"sections": plan.get("sections")} if isinstance(plan, dict) else plan,
    }


def validate_editor(
    payload: dict[str, Any], languages: Languages, offer: str
) -> tuple[prep.PrepValidation, int]:
    """Run the D29 validator on an edited draft/bank. Raises ``PrepError`` (nothing saved)."""
    target = _int(payload, "target_minutes", prep.DEFAULT_TARGET_MINUTES, 1, MAX_MINUTES)
    v = prep.validate_prep(
        editor_reply(payload),
        languages=prep.session_languages(languages),
        offer=offer,
        target_minutes=target,
        require_all_sections=False,
    )
    if v.errors:
        raise prep.PrepError(v.errors)
    return v, target


# ── background tasks (model calls) ──────────────────────────────────────────────────────────


@dataclass
class Part:
    """One side of a combined "prepare" run (D29 note 11-25): the job questions or the CV
    questions. A failure in one part never loses the other's draft."""

    state: str = "pending"  # pending | running | done | error | skipped
    calls: int = 0
    error: str = ""
    reasons: list[str] = field(default_factory=list)

    def view(self, lang: str) -> dict[str, Any]:
        return {
            "state": self.state,
            "calls": self.calls,
            "error": self.error,
            "message": ui_i18n.localize(self.error, lang),
            "reasons": list(self.reasons),
            "messages": prep.plain_reasons(self.reasons, lang),
        }


@dataclass
class Task:
    id: str
    kind: str  # "generate" | "tailor" | "prepare"
    target: str  # job slug or "<job>/<interview>"
    started: float = field(default_factory=time.monotonic)
    state: str = "running"  # running | done | error
    calls: int = 0
    finished: float | None = None
    error: str = ""
    reasons: list[str] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    phase: str = ""  # "prepare": the part being drafted now ("job" | "cv")
    parts: dict[str, Part] = field(default_factory=dict)
    reviewing: bool = False  # W4b: the PL review pass's call is running now
    # D12 amendment 11-26: what this run sends to an API ({} = nothing leaves the machine):
    # {"provider", "model", "job_docs": bool, "cv": bool}. Never a key.
    egress: dict[str, Any] = field(default_factory=dict)

    def view(self, lang: str = "en") -> dict[str, Any]:
        """``error`` / ``reasons`` = the machine form; ``message`` / ``messages`` = the same for
        the recruiter, in the interface language ``lang`` (#2043, #2062)."""
        end = self.finished if self.finished is not None else time.monotonic()
        return {
            "id": self.id,
            "kind": self.kind,
            "target": self.target,
            "state": self.state,
            "elapsed_s": round(end - self.started, 1),
            "calls": self.calls,
            "error": self.error,
            "message": ui_i18n.localize(self.error, lang),
            "reasons": list(self.reasons),
            "messages": prep.plain_reasons(self.reasons, lang),
            "result": self.result,
            "phase": self.phase,
            "parts": {name: part.view(lang) for name, part in self.parts.items()},
            "egress": dict(self.egress),
            "reviewing": self.reviewing,
        }


class _CountingChat:
    """Wraps the chat provider so the page can say "model call 1 of up to 2" (first + repair);
    in a combined run each part counts its own calls too."""

    def __init__(self, inner: object, task: Task) -> None:
        self._inner = inner
        self._task = task

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        self._task.calls += 1
        part = self._task.parts.get(self._task.phase)
        if part is not None:
            part.calls += 1
        return self._inner.complete(*args, **kwargs)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ReviewChat:
    """The PL review pass's chat (W4b #2374), built on FIRST USE: a cloud row whose key went
    away fails inside the pass (a visible fallback note), never the draft. While its call runs
    the task says "Polish review" (``Task.reviewing``); it is not counted as a draft call, so
    "call 1 of up to 2" / "repair" keep meaning the draft's own calls."""

    def __init__(self, build: Callable[[], object], task: Task) -> None:
        self._build = build
        self._task = task
        self._inner: object | None = None

    def _get(self) -> object:
        if self._inner is None:
            self._inner = self._build()
        return self._inner

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        inner = self._get()
        self._task.reviewing = True
        try:
            return inner.complete(*args, **kwargs)  # type: ignore[attr-defined]
        finally:
            self._task.reviewing = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)


class _PrepChats:
    """One prep run's providers (D12 amendment 11-26): the job part on the run's choice, the CV
    part on the API only when the recruiter ticked "send candidate documents" — otherwise on the
    local model. Each provider is built once per run and counted like before."""

    def __init__(
        self,
        make: Callable[[bool], object],
        task: Task,
        choice: PrepChoice,
        api_provider: str,
        make_review: Callable[[str], object] | None = None,
        review_backend: str = "local",
    ) -> None:
        self._make = make
        self._task = task
        self.choice = choice
        self.api_provider = api_provider
        self._built: dict[bool, _CountingChat] = {}
        # W4b (#2374): the PL review pass — None = off; ``review_backend`` = the pl_wording row's
        self._make_review = make_review
        self.review_backend = review_backend
        self._reviewers: dict[str, _ReviewChat] = {}

    def reviewer(self, cv: bool = False) -> _ReviewChat | None:
        """The ``pl_wording`` route's chat for this run (None = the pass is off). CV questions
        are candidate data (D28): a cloud row reviews them in the cloud only on this run's
        candidate-documents tick (D12/SI1), else on this machine."""
        if self._make_review is None:
            return None
        backend = self.review_backend
        if cv and backend == "cloud" and not self.choice.send_docs:
            backend = "local"
        if backend not in self._reviewers:
            make = self._make_review
            self._reviewers[backend] = _ReviewChat(lambda: make(backend), self._task)
        return self._reviewers[backend]

    def get(self, use_api: bool) -> _CountingChat:
        if use_api not in self._built:
            self._built[use_api] = _CountingChat(self._make(use_api), self._task)
        return self._built[use_api]

    def job(self) -> _CountingChat:
        return self.get(self.choice.use_api)

    def cv(self, fn: Callable[[object], Any]) -> Any:
        """Run the CV part ``fn(chat)``; a forced-local CV part whose model is unreachable fails
        naming both options (never a silent switch to sending the CV)."""
        forced_local = self.choice.use_api and not self.choice.send_docs
        try:
            return fn(self.get(self.choice.cv_on_api))
        except ChatError as e:
            if forced_local:
                raise cv_local_unreachable(self.api_provider, e) from e
            raise


class TaskBoard:
    """One model task at a time (one local model); each runs on a daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, Task] = {}

    def running(self) -> Task | None:
        return next((t for t in self._tasks.values() if t.state == "running"), None)

    def get(self, task_id: str) -> Task:
        task = self._tasks.get(task_id)
        if task is None:
            raise Refused(f"no task {task_id!r}", 404)
        return task

    def check_free(self) -> None:
        busy = self.running()
        if busy is not None:
            raise Refused(
                f"the model is busy with a {busy.kind} for {busy.target} — wait for it", 409
            )

    def start(
        self,
        kind: str,
        target: str,
        work: Callable[[Task], dict[str, Any]],
        parts: dict[str, str] | None = None,
        egress: dict[str, Any] | None = None,
    ) -> Task:
        """``parts`` (a combined run): part name → its first state ("pending" | "skipped");
        ``egress``: what the run sends to an API (D12 amendment 11-26), logged here."""
        with self._lock:
            self.check_free()
            task = Task(id=secrets.token_hex(8), kind=kind, target=target)
            task.parts = {name: Part(state=state) for name, state in (parts or {}).items()}
            task.egress = dict(egress or {})
            self._tasks[task.id] = task
        review = task.egress.get("pl_review") or {}
        if review:  # W4b: the PL review pass on a cloud pl_wording row
            what = ["the drafted job questions"] if review.get("job_questions") else []
            what += ["the CV questions"] if review.get("cv_questions") else []
            logger.info(
                "%s %s: Polish review — %s → %s (%s) (SI1)",
                kind,
                target,
                " and ".join(what),
                review.get("provider"),
                review.get("model"),
            )
        if task.egress.get("job_docs") or task.egress.get("cv"):
            sent = ["the job documents"] if task.egress.get("job_docs") else []
            sent += ["the CV"] if task.egress.get("cv") else []
            logger.info(
                "%s %s: %s → %s (%s); everything else stays on this machine (SI1)",
                kind,
                target,
                " and ".join(sent),
                task.egress.get("provider"),
                task.egress.get("model"),
            )

        def run() -> None:
            try:
                task.result = work(task)
                task.state = "done"
            except prep.PrepError as e:
                task.error, task.reasons, task.state = str(e), list(e.reasons), "error"
            except (ChatError, ws.WorkspaceError, IntakeError, SessionLocked, OSError) as e:
                task.error, task.state = with_model_hint(str(e)), "error"
            except Exception as e:  # noqa: BLE001 — a task must end in a state the page can show
                logger.exception("%s task for %s failed", kind, target)
                task.error, task.state = f"unexpected error: {e}", "error"
            finally:
                task.finished = time.monotonic()

        threading.Thread(target=run, name=f"sc-{kind}-{task.id}", daemon=True).start()
        return task


PREPARE_DOC_KINDS = ("cv", *ws.CANDIDATE_DOC_STEMS)
# The job draft's notes on what CODE changed (moved / added / linked); its warnings are recomputed
# on the combined set instead.
# (capitalised since #2048's plain wording; lower case = drafts saved before it)
CODE_NOTE_HEADS = (
    "Placed ",  # W4b (#2374)
    "Polish review not applied",
    "Moved ",
    "Added from the offer",
    "Linked ",
    "moved ",
    "added from the offer",
    "linked ",
)


class _DocRefused(Exception):
    """A prepare-form document refused by name or size — carries which field it was."""

    def __init__(self, kind: str, cause: IntakeError) -> None:
        super().__init__(str(cause))
        self.kind = kind
        self.cause = cause


def _run_part(task: Task, name: str, fn: Callable[[], object]) -> list[Exception]:
    """Run one part of a combined task; its failure is recorded on the part (never raised), so
    the other part still runs and keeps its draft. Returns the failure, if any."""
    part = task.parts[name]
    task.phase, part.state = name, "running"
    try:
        fn()
    except prep.PrepError as e:
        part.state, part.error, part.reasons = "error", str(e), list(e.reasons)
        return [e]
    except (ChatError, ws.WorkspaceError, IntakeError, SessionLocked, OSError) as e:
        part.state, part.error = "error", with_model_hint(str(e))
        return [e]
    except Exception as e:  # noqa: BLE001 — a part must end in a state the page can show
        logger.exception("%s part of %s failed", name, task.target)
        part.state, part.error = "error", f"unexpected error: {e}"
        return [e]
    part.state = "done"
    return []


# ── cockpit children ────────────────────────────────────────────────────────────────────────


# Port pick, detach (own session + PR_SET_PDEATHSIG=SIGINT) and the one-SIGINT stop live in
# ``procs`` — shared with a desktop launcher. Children are spawned on the event-loop (main)
# thread: the kernel sends PDEATHSIG when the THREAD that forked exits.
port_is_free = procs.port_is_free
detach_with_parent_death_signal = procs.detach_with_parent_death_signal


@dataclass
class Child:
    folder: Path
    port: int
    proc: Any  # subprocess.Popen
    started_at: str = field(default_factory=ws.now_iso)  # W6b: shown on the Interviews page

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def alive(self) -> bool:
        return self.proc.poll() is None


class CockpitChildren:
    """``second-chair serve <interview-dir> --port <free>`` children, one per interview folder."""

    def __init__(
        self,
        settings: Settings,
        *,
        popen: Callable[..., Any] | None = None,
        port_free: Callable[[int], bool] = port_is_free,
        own_port: int | None = None,
    ) -> None:
        self.settings = settings
        self._popen = popen or self._default_popen
        self._port_free = port_free
        self._own_port = own_port
        self._children: dict[str, Child] = {}

    def child_env(self) -> dict[str, str]:
        """The child's environment: this process's, with the EFFECTIVE api keys (environment,
        or the Settings page's memory / remembered key) — the only way a key reaches a cockpit
        (#2372); ``command`` never carries one. W6a (#2371): + this home's URL, so the cockpit
        links back to it (a ``serve`` started by hand has none)."""
        env = api_key_env(self.settings, os.environ)
        env[procs.HOME_URL_ENV] = procs.home_url(self._own_port or self.settings.port)
        return env

    def _default_popen(self, cmd: list[str]) -> subprocess.Popen:
        return subprocess.Popen(  # noqa: S603 — fixed argv, our own interpreter
            cmd,
            stdin=subprocess.DEVNULL,
            preexec_fn=detach_with_parent_death_signal,
            env=self.child_env(),
        )

    def child_host(self) -> str:
        """Loopback; under the D14 container flag the child inherits the parent's host (the
        wildcard, published on the host's loopback by compose). The child re-validates it."""
        return self.settings.host if self.settings.in_container else "127.0.0.1"

    def port_range(self) -> range:
        """``cockpit_port_first`` when set, else from the workspace port + 1 (today's default)."""
        if self.settings.cockpit_port_first:
            return self.settings.cockpit_ports()
        first = (self._own_port or self.settings.port) + 1
        return range(first, first + self.settings.cockpit_port_count)

    def command(self, folder: Path, port: int) -> list[str]:
        return [
            sys.executable,
            "-m",
            "recruiter_copilot.cli",
            "serve",
            str(folder),
            "--port",
            str(port),
            "--host",
            self.child_host(),
            "--profile",
            self.settings.profile.value,
            # #2053 (SI3): the parent's EFFECTIVE value (CLI > env > config), so a child never
            # disagrees with the workspace home about keeping audio.
            "--keep-audio" if self.settings.keep_audio else "--no-keep-audio",
            # #2048 F5: the same for #2063's opt-in STT settings (the live STT runs in the child)
            *stt_flag_args(self.settings),
            # W3b: the EFFECTIVE mode + routes (model names only), so the child's stt_live route
            # (and its "audio leaves this machine" banner) is the one the Settings page shows
            *route_flag_args(self.settings),
        ]

    def url_for(self, folder: Path) -> str | None:
        child = self._children.get(str(folder))
        return child.url if child is not None and child.alive() else None

    def _pick_port(self) -> int:
        taken = {c.port for c in self._children.values() if c.alive()}
        if self._own_port is not None:
            taken.add(self._own_port)
        try:
            return procs.pick_port(self.port_range(), skip=taken, port_free=self._port_free)
        except procs.NoFreePort as e:
            raise Refused(str(e), 503) from e

    def spawn(self, folder: Path) -> Child:
        """Start (or reuse) the child for ``folder``. Call on the event-loop thread (PDEATHSIG)."""
        existing = self._children.get(str(folder))
        if existing is not None and existing.alive():
            return existing
        owner = live_owner(folder)
        if owner is not None:
            raise SessionLocked(
                f"{folder.name} is already served by PID {owner.get('pid')} — use that cockpit "
                "tab, or stop it first"
            )
        port = self._pick_port()
        child = Child(folder=folder, port=port, proc=self._popen(self.command(folder, port)))
        self._children[str(folder)] = child
        logger.info("cockpit child PID %s for %s on port %d", child.proc.pid, folder.name, port)
        return child

    def wait_listening(self, child: Child, timeout_s: float = CHILD_START_TIMEOUT_S) -> bool:
        """Bounded: True once the child accepts connections, False when it exits or times out."""
        return procs.wait_listening(child.port, child.proc, timeout_s, port_free=self._port_free)

    def stop(self, folder: Path) -> int | None:
        """ONE SIGINT (serve's clean path), then a bounded wait; SIGTERM only if that times out."""
        child = self._children.pop(str(folder), None)
        if child is None:
            return None
        return self._stop_child(child)

    @staticmethod
    def _stop_child(child: Child) -> int | None:
        return procs.stop_process(
            child.proc,
            CHILD_STOP_WAIT_S,
            on_escalate=lambda: logger.warning(
                "cockpit child PID %s ignored SIGINT; SIGTERM", child.proc.pid
            ),
        )

    def stop_all(self) -> None:
        children, self._children = list(self._children.values()), {}
        for child in children:
            try:
                self._stop_child(child)
            except Exception:  # noqa: BLE001 — keep stopping the rest
                logger.exception("could not stop cockpit child PID %s", child.proc.pid)

    def running(self) -> list[Child]:
        return [c for c in self._children.values() if c.alive()]


# ── the app ─────────────────────────────────────────────────────────────────────────────────


def _default_prep_chat_factory(settings: Settings) -> Callable[[bool], object]:
    """``build(use_api)`` → the prep provider (D12 amendment 11-26, ``build_prep_chat_provider``);
    the local one starts from a cold prompt cache (D23), as the CLI does."""

    def build(use_api: bool) -> object:
        from .llm import build_prep_chat_provider  # noqa: PLC0415

        chat = build_prep_chat_provider(settings, use_api)
        reset = getattr(chat, "reset_prompt_cache", None)
        if not use_api and settings.ollama_reset_before_analyse and reset:
            reset()
        return chat

    return build


def _default_review_chat_factory(settings: Settings) -> Callable[[str], object]:
    """``build(backend)`` → the ``pl_wording`` row's chat on that backend (W4b #2374;
    ``llm.build_feature_chat``). No cold reset: it reviews right after the draft, usually on the
    same model. PREP_THINKING=off applies to it like to local drafting (#2047)."""

    def build(backend: str) -> object:
        from .llm import OllamaProvider, build_feature_chat  # noqa: PLC0415

        chat = build_feature_chat(settings, "pl_wording", backend)
        if not settings.prep_thinking and isinstance(chat, OllamaProvider):
            return chat.without_thinking()
        return chat

    return build


def _host_name(host_header: str) -> str:
    host = host_header.strip()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _lang_of(request: Request | None) -> str:
    """The page's interface language (#2062): its ``X-UI-Lang`` header, else English."""
    return ui_i18n.ui_lang(request.headers.get(ui_i18n.HEADER) if request is not None else None)


def _error(status: int, message: str, request: Request | None = None, **extra: Any) -> JSONResponse:
    """``error`` = the machine form, as before (English; what logs and scripts read);
    ``message`` = the same in the page's interface language (#2062)."""
    content = {"error": message, "message": ui_i18n.localize(message, _lang_of(request))}
    return JSONResponse(status_code=status, content={**content, **extra})


def create_workspace_app(
    settings: Settings,
    root: Path | None = None,
    *,
    chat_factory: Callable[[], object] | None = None,
    prep_chat_factory: Callable[[bool], object] | None = None,
    children: CockpitChildren | None = None,
    max_upload_bytes: int = MAX_BYTES,
    allowed_hosts: frozenset[str] = LOOPBACK_HOSTS,
    local_probe: Callable[[], bool] | None = None,
    model_probe: Callable[[], tuple[list[dict[str, Any]] | None, int | None]] | None = None,
    review_chat_factory: Callable[[str], object] | None = None,
    today: Callable[[], date_cls] | None = None,
) -> FastAPI:
    """Build the workspace app over ``root`` (default ``settings.workspace_dir``). No server is
    started here (MOD). ``chat_factory`` / ``prep_chat_factory`` / ``children`` are test seams
    (stub chat, fake popen): ``prep_chat_factory(use_api)`` hands out the local or the api
    provider (D12 amendment 11-26); a plain ``chat_factory()`` serves both. ``local_probe()``
    says whether the local model answers (default ``llm.local_model_reachable``; asked only
    when the "Draft with" picker shows, i.e. with an API key). ``review_chat_factory(backend)``
    (W4b) hands out the ``pl_wording`` row's chat; with only a draft stub given there is no
    review pass (tests that predate W4b keep their exact calls). ``today()`` (W6b) is the date
    the abandoned rule counts from (default: the local date)."""
    root = ws.init_workspace(Path(root if root is not None else settings.workspace_dir))
    today_of = today or date_cls.today
    if prep_chat_factory is not None:
        make_chat: Callable[[bool], object] = prep_chat_factory
    elif chat_factory is not None:
        make_chat = lambda _use_api: chat_factory()  # noqa: E731
    else:
        make_chat = _default_prep_chat_factory(settings)
    make_review: Callable[[str], object] | None
    if review_chat_factory is not None:
        make_review = review_chat_factory
    elif prep_chat_factory is not None or chat_factory is not None:
        make_review = None  # a draft stub alone: no review pass (the draft records "off")
    else:
        make_review = _default_review_chat_factory(settings)
    keys = KeyStore(settings)  # #2372: the Settings page's keys (mutates settings' key fields)
    if inside_folder(root, settings.config_dir):
        logger.warning(
            "the config folder %s is inside the workspace — the Settings page will not write "
            "there (D18: keys never sit with candidate data); set SECOND_CHAIR_CONFIG_DIR elsewhere",
            settings.config_dir,
        )

    def _probe_local() -> bool:
        from .llm import local_model_reachable  # noqa: PLC0415

        return local_model_reachable(settings)

    probe = local_probe or _probe_local
    # #2370: the model picker's local probe (Ollama tags/show + nvidia-smi); tests pass a stub
    probe_models = model_probe or (lambda: default_model_probe(settings))

    async def prep_payload() -> dict[str, Any]:
        """``prep_view`` for the job page; the local probe runs off the event loop (bounded)."""
        if not prep_cloud_available(settings):  # no picker → no probe (W3b: local mode too)
            return prep_view(settings)
        return prep_view(settings, await asyncio.to_thread(probe))

    def prep_chats(task: Task, choice: PrepChoice) -> _PrepChats:
        # the provider is read per run: a key set on the Settings page applies at once; W4b: the
        # PL review pass (the pl_wording row) as the Settings page has it now
        return _PrepChats(
            make_chat,
            task,
            choice,
            settings.prep_api_provider_name(),
            make_review if settings.pl_review else None,
            route_for(settings, "pl_wording").backend,
        )

    def egress_of(
        choice: PrepChoice, job_part: bool, cv_part: bool, langs: list[str] | None = None
    ) -> dict[str, Any]:
        """What this run sends to the API (empty = nothing leaves the machine). W4b: with Polish
        and the review pass on a cloud ``pl_wording`` row, ``pl_review`` names what it sends —
        the drafted job questions; CV questions only on this run's candidate-documents tick."""
        job_docs = choice.use_api and job_part
        cv = choice.cv_on_api and cv_part
        review: dict[str, Any] = {}
        row = route_for(settings, "pl_wording")
        if settings.pl_review and "pl" in (langs or []) and row.backend == "cloud":
            job_qs, cv_qs = job_part, cv_part and choice.send_docs
            if job_qs or cv_qs:
                review = {
                    "provider": row.provider,
                    "model": row.model,
                    "job_questions": job_qs,
                    "cv_questions": cv_qs,
                }
        if not (job_docs or cv or review):
            return {}
        out: dict[str, Any] = {
            "provider": settings.prep_api_provider_name(),
            "model": settings.prep_api_model(),
            "job_docs": job_docs,
            "cv": cv,
        }
        if review:
            out["pl_review"] = review
        return out

    def job_langs(folder: Path) -> list[str]:
        return prep.session_languages(ws.load_job(folder).languages)

    board = TaskBoard()
    kids = children or CockpitChildren(settings)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        if kids.running():
            logger.info("stopping %d cockpit child(ren): one SIGINT each", len(kids.running()))
        await asyncio.to_thread(kids.stop_all)

    app = FastAPI(title="Second Chair workspace", docs_url=None, redoc_url=None, lifespan=_lifespan)
    app.state.root = root
    app.state.tasks = board
    app.state.children = kids
    app.state.keys = keys

    # ── guards ──
    @app.middleware("http")
    async def _loopback_only(request: Request, call_next: Callable) -> Response:
        if _host_name(request.headers.get("host", "")) not in allowed_hosts:
            return _error(403, "this app answers on loopback names only (D14)", request)
        origin = request.headers.get("origin")
        if request.method not in SAFE_METHODS and origin:
            o = urlsplit(origin)
            if o.hostname not in allowed_hosts or o.netloc != request.headers.get("host", ""):
                return _error(403, "cross-origin request refused (D14)", request)
        # #2372: a settings write must PROVE it is same-origin — the rule above lets an
        # Origin-less write through; here only Sec-Fetch-Site: same-origin stands in for Origin
        if (
            request.method not in SAFE_METHODS
            and request.url.path.startswith(SETTINGS_PATH_PREFIX)
            and not origin
            and request.headers.get("sec-fetch-site") != "same-origin"
        ):
            return _error(
                403,
                "settings changes are accepted only from the Settings page itself (D14)",
                request,
            )
        return await call_next(request)

    @app.exception_handler(Refused)
    async def _refused(r: Request, e: Refused) -> JSONResponse:
        return _error(e.status, str(e), r)

    @app.exception_handler(prep.PrepError)
    async def _prep_error(r: Request, e: prep.PrepError) -> JSONResponse:
        # #2043: ``errors`` = the machine form (the page places each next to its field; logged
        # here), ``messages[i]`` = the same reason as a plain sentence for the recruiter — in the
        # page's interface language (#2062).
        logger.info("validator refused the edit: %s", e.reasons)
        return _error(
            422,
            "the draft did not pass the checks — nothing was saved",
            r,
            errors=e.reasons,
            messages=prep.plain_reasons(e.reasons, _lang_of(r)),
        )

    @app.exception_handler(IntakeError)
    async def _intake(r: Request, e: IntakeError) -> JSONResponse:
        return _error(422, str(e), r)

    @app.exception_handler(SessionLocked)
    async def _locked(r: Request, e: SessionLocked) -> JSONResponse:
        return _error(409, str(e), r)

    @app.exception_handler(BadSessionId)
    async def _bad_id(r: Request, e: BadSessionId) -> JSONResponse:
        return _error(400, str(e), r)

    @app.exception_handler(FileNotFoundError)
    async def _missing(r: Request, e: FileNotFoundError) -> JSONResponse:
        return _error(404, f"not found: {e}", r)

    @app.exception_handler(ws.WorkspaceError)
    async def _ws_error(r: Request, e: ws.WorkspaceError) -> JSONResponse:
        if isinstance(e, FileNotFoundError):
            return _error(404, str(e), r)
        if isinstance(e, ws.InterviewExists):  # W6a: rename onto a taken folder name
            return _error(409, str(e), r)
        return _error(422, str(e), r)

    # ── path helpers ──
    def job_dir(slug: str) -> Path:
        return inside(root, ws.job_path(root, slug))

    def interview_dir(slug: str, name: str) -> Path:
        base = job_dir(slug)
        try:
            check_session_id(name)
        except BadSessionId as e:
            raise BadSessionId(f"invalid interview name {name!r}") from e
        folder = base / ws.INTERVIEWS_DIR / name
        real = inside(root, folder)
        if not (real / SESSION_FILE).is_file():
            raise SessionNotFound(f"no interview {name!r} in job {slug!r}")
        return real

    async def read_body(request: Request, label: str, cap: int) -> bytes:
        length = request.headers.get("content-length", "")
        if length.isdigit():
            check_size(int(length), label, cap)
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            check_size(len(buf), label, cap)
        return bytes(buf)

    async def read_json(request: Request) -> dict[str, Any]:
        data = await read_body(request, "request", MAX_JSON_BYTES)
        try:
            obj = json.loads(data.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise Refused(f"the request body is not JSON ({e})", 400) from e
        if not isinstance(obj, dict):
            raise Refused("the request body must be a JSON object", 400)
        return obj

    @contextmanager
    def staged(parent: Path, name: str, data: bytes):
        stage = parent / f"{UPLOAD_STAGE_PREFIX}{secrets.token_hex(6)}"
        stage.mkdir(parents=True)
        try:
            path = stage / name
            path.write_bytes(data)
            yield path
        finally:
            shutil.rmtree(stage, ignore_errors=True)  # only the stage created above

    def refuse_if_served(folder: Path, what: str) -> None:
        owner = live_owner(folder)
        if owner is not None:
            raise SessionLocked(
                f"{folder.name} is being served by a cockpit (PID {owner.get('pid')}) — stop the "
                f"cockpit, then {what}"
            )

    # ── pages + assets ──
    def page(name: str) -> HTMLResponse:
        html = (STATIC_DIR / PAGES[name]).read_text(encoding="utf-8")
        return HTMLResponse(html, headers={"Content-Security-Policy": PAGE_CSP})

    @app.get("/", response_class=HTMLResponse)
    async def home_page() -> HTMLResponse:
        return page("home")

    @app.get("/job/{slug}", response_class=HTMLResponse)
    async def job_page(slug: str) -> HTMLResponse:
        check_session_id(slug)
        return page("job")

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page() -> HTMLResponse:
        return page("settings")  # static: the key never reaches the HTML (it reads /api/settings)

    # W6a (#2371): every interview across jobs, grouped by candidate, the templates
    @app.get("/interviews", response_class=HTMLResponse)
    async def interviews_page() -> HTMLResponse:
        return page("interviews")

    @app.get("/candidates", response_class=HTMLResponse)
    async def candidates_page() -> HTMLResponse:
        return page("candidates")

    @app.get("/templates", response_class=HTMLResponse)
    async def templates_page() -> HTMLResponse:
        return page("templates")

    # ── settings (#2372) ──
    def config_writable() -> None:
        if inside_folder(root, settings.config_dir):
            raise Refused(
                "the config folder is inside the workspace — set SECOND_CHAIR_CONFIG_DIR to a "
                "folder outside it (D18: keys and settings never sit with candidate data)",
                409,
            )

    @app.get("/api/settings")
    async def settings_get() -> Any:
        return settings_view(settings, keys)

    @app.put("/api/settings")
    async def settings_put(request: Request) -> Any:
        payload = await read_json(request)
        unknown = set(payload) - {"fields", "keys", "runs"}
        if unknown:
            raise Refused("unknown settings section — use fields, keys and runs", 422)
        # everything checked before anything is applied
        new_fields = parse_settings_fields(payload.get("fields"), settings)
        changes = parse_key_changes(payload.get("keys"), keys)
        runs = parse_runs(payload.get("runs"), _with_keys(settings, changes))
        runs_changed = bool(runs and (runs["mode"] or runs["backends"] or runs["models"]))
        if new_fields or changes or runs_changed:
            config_writable()
        try:
            for ch in changes:
                if ch.value is not None:
                    keys.put(ch.provider, ch.value, remember=bool(ch.remember))
                elif ch.remember is not None:
                    keys.remember(ch.provider, ch.remember)
            if new_fields or runs_changed:
                stored = read_settings_file(settings.config_dir)
                stored.update(new_fields)
                if runs_changed:
                    apply_runs(settings, runs, stored)
                write_settings_file(settings.config_dir, stored)
                for name, value in new_fields.items():
                    setattr(settings, name, value)
                    settings.sources[name] = "settings"
        except OSError as e:
            raise Refused(
                f"could not write to the config folder ({e.strerror or type(e).__name__})", 500
            ) from None
        # names and sources only — never a key (the leak sweep in tests/test_settings.py)
        logger.info(
            "settings saved: fields %s; keys %s; mode %s; cloud features %s",
            sorted(new_fields),
            {ch.provider: keys.source[ch.provider] for ch in changes},
            effective_mode(settings),
            cloud_features(settings),
        )
        return settings_view(settings, keys)

    @app.get("/api/settings/models")
    async def settings_models() -> Any:
        """#2370: the model picker's options + the three warnings. Asks the LOCAL Ollama
        (``/api/tags`` + ``/api/show``, bounded, no model load) and ``nvidia-smi`` — never a
        cloud endpoint (the cloud lists are configured)."""
        local_models, free = await asyncio.to_thread(probe_models)
        catalogue = model_catalogue(settings, local_models, free)
        return {**catalogue, "warnings": route_warnings(settings, catalogue)}

    @app.delete("/api/settings/keys/{provider}")
    async def settings_forget_key(provider: str) -> Any:
        if provider not in API_KEY_FIELDS:
            raise Refused("unknown key provider — use anthropic or openai", 404)
        if keys.env_locked(provider):
            raise Refused(
                f"the {provider} key is set by the environment ({API_KEY_FIELDS[provider][1]}) — "
                "it wins over the page; change it there",
                409,
            )
        config_writable()
        try:
            keys.forget(provider)
        except OSError as e:
            raise Refused(
                f"could not write to the config folder ({e.strerror or type(e).__name__})", 500
            ) from None
        logger.info("settings: the %s key was forgotten (memory and the remembered file)", provider)
        return settings_view(settings, keys)

    @app.get("/static/{name}")
    async def asset(name: str, request: Request) -> Response:
        if name not in ASSETS:
            return _error(404, "no such asset", request)
        return Response((STATIC_DIR / name).read_bytes(), media_type=ASSETS[name])

    @app.get("/static/i18n/catalogues.js")
    async def catalogues() -> Response:
        # #2062: both string catalogues, served with the pages (no build step)
        return Response(ui_i18n.catalogues_script(), media_type=ASSETS["i18n.js"])

    # ── workspace ──
    def templates_view() -> list[dict[str, Any]]:
        return [
            {
                "slug": t.slug,
                "name": t.name,
                "questions": len(t.questions),
                "languages": to_dict(t.languages),
                "created_at": t.created_at,
                "has_plan": t.plan is not None,
            }
            for t in tpl.list_templates(root)
        ]

    def interviews_of(job: Path) -> list[dict[str, Any]]:
        return [
            interview_view(job.name, iv.path, kids.url_for(inside(root, iv.path)))
            for iv in ws.list_interviews(job)
            if not iv.path.is_symlink()  # a symlinked folder is never listed (or served)
        ]

    @app.get("/api/workspace")
    async def workspace_view(request: Request) -> Any:
        jobs = []
        for job in ws.list_jobs(root):
            spec = ws.load_job(job.path)
            jobs.append(
                {
                    "slug": job.slug,
                    "title": job.title,
                    "languages": to_dict(spec.languages),
                    "questions": job.questions,
                    "offer_docs": job.offer_docs,
                    "has_draft": (job.path / prep.DRAFT_FILE).is_file(),
                    "updated_at": spec.updated_at,
                    "interviews": interviews_of(job.path),
                }
            )
        return {
            "root": str(root),
            "disclosure": disclosure(settings),
            "prep": prep_view(settings),  # D12 amendment 11-26: the "Draft with" picker
            "jobs": jobs,
            "templates": templates_view(),
            "languages": languages.languages_view(),  # #2061: the one list, for the dropdowns
            # #2372: the New job form starts from the Settings page's default languages
            "defaults": {"languages": _field_value(settings, "default_languages")},
            "task": (board.running().view(_lang_of(request)) if board.running() else None),
        }

    # ── W6a (#2371): the Interviews / Candidates & reports / Templates pages ──
    def all_interview_rows() -> list[dict[str, Any]]:
        rows = []
        for job in ws.list_jobs(root):
            for iv in ws.list_interviews(job.path):
                if iv.path.is_symlink():  # never listed (or served), as on the job page
                    continue
                url = kids.url_for(inside(root, iv.path))
                rows.append(
                    interview_row(
                        job.slug,
                        job.title,
                        iv.path,
                        url,
                        today=today_of(),
                        max_lines=settings.abandoned_max_lines,
                        after_days=settings.abandoned_after_days,
                    )
                )
        return newest_first(rows)

    def cockpits_view() -> list[dict[str, Any]]:
        """W6b (#2382): the cockpits THIS home started and that still run (``kids.running``)."""
        out = []
        for child in kids.running():
            folder = child.folder
            try:
                candidate = _raw_session(folder).candidate.display_name
            except Exception:  # noqa: BLE001 — a folder gone under a child: still listed, stoppable
                candidate = ""
            job_folder = folder.parent.parent
            try:
                title = ws.load_job(job_folder).title
            except Exception:  # noqa: BLE001
                title = job_folder.name
            out.append(
                {
                    "job": job_folder.name,
                    "job_title": title,
                    "name": folder.name,
                    "date": folder.name[:10],
                    "candidate": candidate,
                    "url": child.url,
                    "port": child.port,
                    "pid": child.proc.pid,
                    "started_at": child.started_at,
                }
            )
        return sorted(out, key=lambda c: (c["started_at"], c["port"]))

    # (under /api/workspace/: a client-normalised "/api/interviews/<job>/.." must never land on a
    # listing — test_path_traversal_is_refused)
    @app.get("/api/workspace/interviews")
    async def interviews_list() -> Any:
        return {
            "interviews": all_interview_rows(),
            "states": list(ws.INTERVIEW_STATES),
            "disclosure": disclosure(settings),
            "cockpits": cockpits_view(),
            # W6b (#2380): the rule the page states next to the abandoned section
            "abandoned_rule": {
                "max_lines": settings.abandoned_max_lines,
                "after_days": settings.abandoned_after_days,
            },
        }

    @app.get("/api/workspace/cockpits")
    async def cockpits_list() -> Any:
        """W6b (#2382): the top bar's badge + the Interviews page's running-cockpits list."""
        return {"cockpits": cockpits_view()}

    @app.get(procs.HOME_IDENTITY_PATH)
    async def home_identity() -> Any:
        """W6b (#2382, D28): what a launcher's ONE loopback GET checks before it reuses this home
        instead of starting another — the app, this process and its workspace root."""
        return {"app": procs.HOME_APP_ID, "pid": os.getpid(), "root": str(root.resolve())}

    @app.get("/api/workspace/candidates")
    async def candidates_list() -> Any:
        return {
            "candidates": group_by_candidate(all_interview_rows()),
            "disclosure": disclosure(settings),
        }

    @app.get("/api/workspace/templates")
    async def templates_list() -> Any:
        return {"templates": templates_view(), "disclosure": disclosure(settings)}

    @app.post("/api/jobs")
    async def new_job(request: Request) -> Any:
        payload = await read_json(request)
        title = _text(payload, "title", required=True)
        langs = parse_languages(
            payload.get("primary"), payload.get("secondary"), payload.get("assess_language")
        )
        folder = ws.create_job(root, title, langs)
        return {"slug": folder.name, "url": f"/job/{folder.name}"}

    # ── one job ──
    @app.get("/api/jobs/{slug}")
    async def job_view(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        spec = ws.load_job(folder)
        return {
            "slug": slug,
            "spec": to_dict(spec),
            # #2375: offer documents that read like a CV (F5) — shown with a warning on the page
            "cv_warnings": cv_flags(folder, spec.offer_docs),
            "has_draft": (folder / prep.DRAFT_FILE).is_file(),
            "info": info_view(ws.job_info_text(folder)),  # D28 note 11-25: the job's info pack
            "interviews": interviews_of(folder),
            "templates": templates_view(),
            "plan_sections": list(prep.PLAN_SECTIONS),
            "defaults": {
                "target_minutes": prep.DEFAULT_TARGET_MINUTES,
                "n_questions": prep.DEFAULT_N_QUESTIONS,
                "n_cv_questions": prep.DEFAULT_N_CV_QUESTIONS,
                # #2373: the type-mix inputs' pre-fill (percent) and the four types, in order
                "kind_ratio": dict(prep.DEFAULT_KIND_RATIO),
                # W6b (#2380, D18/D30): the consent forms' "Who informed the candidate" starts
                # from the Settings page's interviewer name when empty (the page never
                # overwrites what was typed; a recorded consent is never changed)
                "interviewer_name": settings.interviewer_name,
            },
            "question_kinds": list(QUESTION_KINDS),
            "disclosure": disclosure(settings),
            # D12 amendment 11-26: the "Draft with" picker (+ #2048: is the local model there?)
            "prep": await prep_payload(),
            "languages": languages.languages_view(),  # #2061: the one list, for the dropdowns
            "max_upload_mb": max_upload_bytes // 1_048_576,
            "task": (board.running().view(_lang_of(request)) if board.running() else None),
        }

    @app.post("/api/jobs/{slug}/meta")
    async def job_meta(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        spec = ws.load_job(folder)
        spec.title = _text(payload, "title", required=True)
        spec.languages = parse_languages(
            payload.get("primary"), payload.get("secondary"), payload.get("assess_language")
        )
        ws.save_job(folder, spec)
        return {"ok": True, "spec": to_dict(spec)}

    @app.put("/api/jobs/{slug}/offer")
    async def upload_offer(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        name = safe_upload_name(request.headers.get("x-filename"))
        data = await read_body(request, name, max_upload_bytes)
        with staged(folder, name, data) as path:
            docs = ws.add_offer_docs(folder, [path])
        # #2375: a CV dropped here is stored like any offer document — the page WARNS (never moves)
        return {
            "ok": True,
            "docs": [to_dict(d) for d in docs],
            "cv_warnings": cv_flags(folder, docs),
        }

    @app.post("/api/jobs/{slug}/paste")
    async def paste_offer(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        text = payload.get("text")
        if not isinstance(text, str):
            raise Refused("text must be a string", 422)
        docs = ws.add_offer_docs(folder, pasted_text=text)
        return {
            "ok": True,
            "docs": [to_dict(d) for d in docs],
            "cv_warnings": cv_flags(folder, docs),
        }

    @app.delete("/api/jobs/{slug}/offer/{doc}")
    async def offer_remove(slug: str, doc: str) -> Any:
        """#2375: remove one offer document (file + text + ``job.json`` entry). The job is not a
        served bundle (no cockpit holds it), and interviews keep their own copy of the job text."""
        folder = job_dir(slug)
        removed = ws.remove_offer_doc(folder, unquote(doc))
        spec = ws.load_job(folder)
        return {"ok": True, "removed": removed.name, "offer_docs": len(spec.offer_docs)}

    # ── the job's info pack (D26 answers, D28 note 11-25): never candidate data ──
    @app.put("/api/jobs/{slug}/info")
    async def info_upload(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        name = safe_upload_name(request.headers.get("x-filename"))
        data = await read_body(request, name, max_upload_bytes)
        with staged(folder, name, data) as path:
            text = ws.set_job_info(folder, src=path)
        return {"ok": True, "info": info_view(text)}

    @app.post("/api/jobs/{slug}/info")
    async def info_paste(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        text = payload.get("text")
        if not isinstance(text, str):
            raise Refused("text must be a string", 422)
        return {"ok": True, "info": info_view(ws.set_job_info(folder, pasted_text=text))}

    @app.delete("/api/jobs/{slug}/info")
    async def info_remove(slug: str) -> Any:
        folder = job_dir(slug)
        if not ws.remove_job_info(folder):
            raise Refused("this job has no info pack", 404)
        return {"ok": True}

    @app.post("/api/jobs/{slug}/generate")
    async def generate(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        minutes = _int(payload, "target_minutes", prep.DEFAULT_TARGET_MINUTES, 6, MAX_MINUTES)
        n = _int(payload, "n_questions", prep.DEFAULT_N_QUESTIONS, 1, MAX_QUESTIONS)
        ratio = kind_ratio_from(payload)  # #2373: refused before any model call
        if not ws.offer_text(folder).strip():
            raise Refused("add the offer documents first — the draft is made from them", 422)
        choice = prep_choice(payload, settings)  # job documents only: no candidate data here

        def work(task: Task) -> dict[str, Any]:
            chats = prep_chats(task, choice)
            draft = prep.draft_job_prep(
                folder,
                chats.job(),
                target_minutes=minutes,
                n_questions=n,
                ratio=ratio,
                register=settings.pl_register,  # W4b
                reviewer=chats.reviewer(),
            )
            return {"stats": to_dict(draft.stats), "ungrounded": draft.ungrounded}

        egress = egress_of(choice, job_part=True, cv_part=False, langs=job_langs(folder))
        return board.start("generate", slug, work, egress=egress).view(_lang_of(request))

    @app.get("/api/tasks/{task_id}")
    async def task_view(task_id: str, request: Request) -> Any:
        return board.get(task_id).view(_lang_of(request))

    @app.get("/api/jobs/{slug}/draft")
    async def draft_view(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        out = to_dict(prep.load_draft(folder))
        # the notes are for the recruiter: shown in the page's language (#2062; stored in English)
        out["warnings"] = ui_i18n.localize_all(out.get("warnings") or [], _lang_of(request))
        return out

    @app.delete("/api/jobs/{slug}/draft")
    async def draft_discard(slug: str) -> Any:
        folder = job_dir(slug)
        path = folder / prep.DRAFT_FILE
        if not path.is_file():
            raise Refused("no pending draft", 404)
        path.unlink()
        return {"ok": True}

    @app.post("/api/jobs/{slug}/draft/accept")
    async def draft_accept(slug: str, request: Request) -> Any:
        """The recruiter's Accept (D29): the EDITED draft, re-validated; nothing saved on error."""
        folder = job_dir(slug)
        payload = await read_json(request)
        spec = ws.load_job(folder)
        v, target = validate_editor(payload, spec.languages, ws.offer_text(folder))
        assert v.plan is not None
        # #2067: a pending "regenerate" draft replaces the bank — from this editor too
        replaces = (folder / prep.DRAFT_FILE).is_file() and prep.load_draft(folder).replaces_bank
        draft = prep.PrepDraft(
            job_title=spec.title,
            languages=prep.session_languages(spec.languages),
            target_minutes=target,
            requirements=v.requirements,
            questions=v.questions,
            plan=v.plan,
            ungrounded=v.ungrounded,
            created_at=ws.now_iso(),
            replaces_bank=replaces,
        )
        before = len(spec.questions)
        offer = ws.offer_text(folder)
        accepted = prep.accept_draft(folder, draft)
        if (folder / prep.DRAFT_FILE).is_file():
            prep.archive_draft(folder / prep.DRAFT_FILE)  # same rule as `job accept`
        return {
            "ok": True,
            "accepted": accepted,
            "already_in_bank": 0 if replaces else before,
            "replaced": before if replaces else 0,  # #2067
            "rescaled": v.rescaled,
            "ungrounded": v.ungrounded,
            # notes on the edited content (never blocking): accepted as arranged, shown after
            "warnings": ui_i18n.localize_all(
                prep.draft_warnings(v.requirements, v.questions, v.plan, offer), _lang_of(request)
            ),
        }

    @app.post("/api/jobs/{slug}/bank")
    async def bank_save(slug: str, request: Request) -> Any:
        """Save an edited, already-accepted bank: same validator; the bank is REPLACED."""
        folder = job_dir(slug)
        payload = await read_json(request)
        spec = ws.load_job(folder)
        offer = ws.offer_text(folder)
        v, _target = validate_editor(payload, spec.languages, offer)
        spec.requirements = v.requirements
        spec.questions = [ws.fresh_question(q) for q in v.questions]
        spec.plan = v.plan
        ws.save_job(folder, spec)
        return {
            "ok": True,
            "rescaled": v.rescaled,
            "ungrounded": v.ungrounded,
            "warnings": ui_i18n.localize_all(
                prep.draft_warnings(v.requirements, v.questions, v.plan, offer), _lang_of(request)
            ),
        }

    # ── templates ──
    @app.get("/api/templates/{name}")
    async def template_show(name: str) -> Any:
        return to_dict(tpl.load_template(root, name))

    @app.delete("/api/templates/{name}")
    async def template_delete(name: str) -> Any:
        path = tpl.delete_template(root, name)
        return {"ok": True, "deleted": path.name}

    @app.post("/api/jobs/{slug}/template")
    async def template_save_job(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        name = _text(payload, "name", required=True, limit=80)
        overwrite = payload.get("overwrite") is True
        path, left_out = tpl.save_job_as_template(root, folder, name, overwrite=overwrite)
        return {"ok": True, "slug": path.stem, "left_out": left_out}

    @app.post("/api/jobs/{slug}/apply-template")
    async def template_apply(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        name = _text(payload, "name", required=True, limit=80)
        added = tpl.apply_template(folder, name, root=root)
        return {"ok": True, "added": added}

    # ── interviews ──
    def start_interview(
        folder: Path,
        slug: str,
        payload: dict[str, Any],
        cv: Path | None = None,
        docs: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        candidate = _text(payload, "candidate", required=True)
        day = _text(payload, "date") or None
        consent = consent_from(payload.get("consent"))  # validated BEFORE any folder exists
        hint = cv_hint_from(payload)
        # create_interview reads the CV and the other documents (type, size, text) BEFORE it
        # makes the bundle folder: a refused document creates nothing (#2043, #2052).
        bundle = ws.create_interview(
            folder, candidate, day, cv_file=cv, candidate_docs=docs, cv_hint=hint
        )
        if consent is not None:
            session = _raw_session(bundle)
            session.consent = consent
            save_session(session, bundle)
        return {
            "ok": True,
            "name": bundle.name,
            "consent_recorded": consent is not None,
            "interview": interview_view(slug, bundle, None),
        }

    @app.post("/api/jobs/{slug}/interviews")
    async def interview_new(slug: str, request: Request) -> Any:
        folder = job_dir(slug)
        payload = await read_json(request)
        return start_interview(folder, slug, payload)

    @app.put("/api/jobs/{slug}/interviews")
    async def interview_new_with_cv(slug: str, request: Request) -> Any:
        """Start an interview WITH its CV in one request (#2043): the body is the CV (raw, like
        every upload), ``X-Filename`` its name, ``X-Interview`` the form as URI-encoded JSON. The
        form and the CV are checked before any interview folder exists, so a refused CV leaves
        nothing behind. The CV is staged inside ``interviews/`` (candidate data stays there, D28)
        and the stage is removed when the request ends."""
        folder = job_dir(slug)
        payload = interview_header(request.headers.get("x-interview"))
        _text(payload, "candidate", required=True)
        consent_from(payload.get("consent"))
        try:
            fname = safe_upload_name(request.headers.get("x-filename"))
            data = await read_body(request, fname, max_upload_bytes)
            with staged(folder / ws.INTERVIEWS_DIR, fname, data) as path:
                return start_interview(folder, slug, payload, cv=path)
        except IntakeError as e:  # the CV itself was refused — the page says so beside the field
            return _error(422, str(e), request, field="cv")

    # ── one pass: prepare an interview on the job page (D29 note 11-25, #2052) ──
    def prepare_files(payload: dict[str, Any]) -> list[tuple[str, str, int]]:
        """``files`` of the prepare form: [{kind, name, bytes}] in body order. A bad name or size
        is an ``IntakeError`` carrying the kind (the page shows it beside that field)."""
        raw = payload.get("files", [])
        if not isinstance(raw, list) or not all(isinstance(f, dict) for f in raw):
            raise Refused("the documents list must be a list of objects (kind, name, bytes)", 400)
        out: list[tuple[str, str, int]] = []
        for f in raw:
            kind = f.get("kind")
            if kind not in PREPARE_DOC_KINDS or any(k == kind for k, _n, _s in out):
                raise Refused(
                    f"document kind {kind!r}: use cv, cover_letter or previous_summary, each at "
                    "most once",
                    422,
                )
            size = f.get("bytes")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise Refused("each document needs its size in bytes", 400)
            try:
                name = safe_upload_name(f.get("name"))
                check_size(size, name, max_upload_bytes)
            except IntakeError as e:
                raise _DocRefused(kind, e) from e
            out.append((kind, name, size))
        return out

    def prepare_task(
        job: Path,
        slug: str,
        bundle: Path,
        need_job: bool,
        with_cv: bool,
        opts: dict[str, int],
        choice: PrepChoice,
        replace_bank: bool = False,
        ratio: dict[str, int] | None = None,
    ) -> Task:
        """ONE background run, two model calls (each with its own repair): the job questions
        (when needed), then the CV questions against them. A failure in one part keeps the other
        part's draft; the task fails only when every part it tried failed. On an api run the job
        part goes to the API and the CV part only when ``choice.send_docs`` (else it is local).
        ``replace_bank`` (#2067, "regenerate"): the job draft replaces the bank on Accept."""

        def work(task: Task) -> dict[str, Any]:
            chats = prep_chats(task, choice)
            failures: list[Exception] = []
            if need_job:
                failures += _run_part(
                    task,
                    "job",
                    lambda: prep.draft_job_prep(
                        job,
                        chats.job(),
                        target_minutes=opts["minutes"],
                        n_questions=opts["n"],
                        replace_bank=replace_bank,
                        ratio=ratio,
                        register=settings.pl_register,  # W4b
                        reviewer=chats.reviewer(),
                    ),
                )
            if with_cv:

                def cv_part() -> None:
                    view = prep.prepared_set(job, bundle)  # bank + this run's job draft
                    planned = [q for q in view.questions if not q.cv_tailored]
                    chats.cv(
                        lambda chat: prep.draft_cv_questions(
                            bundle,
                            chat,
                            n=opts["n_cv"],
                            requirements=view.requirements,
                            existing=planned,
                            register=settings.pl_register,  # W4b
                            reviewer=chats.reviewer(cv=True),  # candidate data: the tick rule
                        )
                    )

                failures += _run_part(task, "cv", cv_part)
            task.phase = ""
            if failures and len(failures) == int(need_job) + int(with_cv):
                raise failures[0]
            return {"interview": bundle.name, "parts": {k: p.state for k, p in task.parts.items()}}

        parts = {
            "job": "pending" if need_job else "skipped",
            "cv": "pending" if with_cv else "skipped",
        }
        egress = egress_of(choice, job_part=need_job, cv_part=with_cv, langs=job_langs(job))
        return board.start("prepare", f"{slug}/{bundle.name}", work, parts, egress)

    @app.put("/api/jobs/{slug}/prepare")
    async def prepare_new(slug: str, request: Request) -> Any:
        """Prepare an interview (D29 note 11-25): the body is the candidate's documents back to
        back (CV, cover letter, previous summary — raw, like every upload); ``X-Interview`` the
        form (candidate, date, consent, options, ``files`` = [{kind, name, bytes}] in body order).
        Everything is checked — the form, the model being free, every document read — BEFORE the
        candidate's interview folder exists: a refused document creates nothing. Then ONE
        background run drafts the job questions (no accepted bank, or ``regenerate_job``) and the
        CV questions together."""
        folder = job_dir(slug)
        payload = interview_header(request.headers.get("x-interview"))
        _text(payload, "candidate", required=True)
        consent_from(payload.get("consent"))
        regenerate = payload.get("regenerate_job", False)
        if not isinstance(regenerate, bool):
            raise Refused("regenerate_job must be true or false", 422)
        generate_now = payload.get("generate", True)  # False = "Create interview only"
        if not isinstance(generate_now, bool):
            raise Refused("generate must be true or false", 422)
        opts = {
            "minutes": _int(payload, "target_minutes", prep.DEFAULT_TARGET_MINUTES, 6, MAX_MINUTES),
            "n": _int(payload, "n_questions", prep.DEFAULT_N_QUESTIONS, 1, MAX_QUESTIONS),
            "n_cv": _int(payload, "n_cv", prep.DEFAULT_N_CV_QUESTIONS, 1, 10),
        }
        ratio = kind_ratio_from(payload)  # #2373: checked before the interview folder exists
        choice = prep_choice(payload, settings) if generate_now else PrepChoice(False, False)
        try:
            files = prepare_files(payload)
        except _DocRefused as e:
            return _error(422, str(e.cause), request, field=e.kind)
        spec = ws.load_job(folder)
        need_job = generate_now and (regenerate or not spec.questions)
        with_cv = generate_now and any(kind == "cv" for kind, _n, _s in files)
        if need_job and not ws.offer_text(folder).strip():
            raise Refused("add the offer documents first — the draft is made from them", 422)
        if generate_now and not need_job and not with_cv:
            raise Refused(
                "nothing to generate — add the CV for CV questions, or tick 'regenerate job "
                "questions'",
                422,
            )
        if generate_now:
            board.check_free()
        total = sum(size for _k, _n, size in files)
        try:
            data = await read_body(request, "the documents", max(total, 1))
        except IntakeError as e:
            return _error(422, str(e), request, field=files[0][0] if files else "cv")
        if len(data) != total:
            raise Refused("the documents do not add up to their declared sizes", 400)
        stage = folder / ws.INTERVIEWS_DIR / f"{UPLOAD_STAGE_PREFIX}{secrets.token_hex(6)}"
        try:
            paths: dict[str, Path] = {}
            offset = 0
            for kind, name, size in files:
                (stage / kind).mkdir(parents=True)
                paths[kind] = stage / kind / name
                paths[kind].write_bytes(data[offset : offset + size])
                offset += size
            for kind, path in paths.items():  # every document read before anything exists
                try:
                    extract_text(path)
                except IntakeError as e:
                    return _error(422, str(e), request, field=kind)
            others = {k: p for k, p in paths.items() if k != "cv"}
            created = start_interview(folder, slug, payload, cv=paths.get("cv"), docs=others)
        finally:
            shutil.rmtree(stage, ignore_errors=True)  # only the stage created above
        bundle = inside(root, folder / ws.INTERVIEWS_DIR / created["name"])
        if not generate_now:
            return {**created, "task": None, "need_job": False}
        try:
            task = prepare_task(
                folder,
                slug,
                bundle,
                need_job,
                with_cv,
                opts,
                choice,
                replace_bank=regenerate,
                ratio=ratio,
            )
        except Refused as e:  # another run started in between: the interview stays, say so
            return {
                **created,
                "task": None,
                "task_error": ui_i18n.localize(str(e), _lang_of(request)),
            }
        return {**created, "task": task.view(_lang_of(request)), "need_job": need_job}

    @app.get("/api/interviews/{slug}/{name}/prepare")
    async def prepare_view(slug: str, name: str, request: Request) -> Any:
        """The one editor's content: job questions (bank + pending job draft) and this
        interview's CV questions (badged "this interview only"), one plan, one warnings list."""
        job = job_dir(slug)
        folder = interview_dir(slug, name)
        s = prep.prepared_set(job, folder)
        session = _raw_session(folder)
        spec = ws.load_job(job)
        notes = [n for n in dict.fromkeys(s.notes) if n.startswith(CODE_NOTE_HEADS)]
        notes += prep.draft_warnings(s.requirements, s.questions, s.plan, ws.offer_text(job))
        # #2373: the type counts the pending job draft asked for (the editor's "by type" view)
        requested = prep.load_draft(job).kind_counts if s.job_source == "draft" else {}
        return {
            "job_source": s.job_source,
            "pending": s.pending,
            "kind_counts": requested,
            "replaces_bank": s.replaces_bank,  # #2067: Accept replaces this many bank questions
            "candidate": session.candidate.display_name,
            "target_minutes": s.target_minutes,
            "requirements": [to_dict(r) for r in s.requirements],
            "questions": [to_dict(q) for q in s.questions],
            "plan": to_dict(s.plan) if s.plan is not None else None,
            "cv_ids": s.cv_ids,
            "cv_quotes": s.cv_quotes,
            "cv_ungrounded": s.cv_ungrounded,
            "ungrounded": s.job_ungrounded,
            "stats": {
                "job": to_dict(s.job_stats) if s.job_stats else None,
                "cv": to_dict(s.cv_stats) if s.cv_stats else None,
            },
            # W4b (#2374): the pending drafts' PL review records (the editor's review line)
            "pl_register": s.pl_register,
            "pl_review": {
                "job": to_dict(s.job_review) if s.job_review else None,
                "cv": to_dict(s.cv_review) if s.cv_review else None,
            },
            "languages": prep.session_languages(spec.languages),
            "assess_language": spec.languages.assess_language,
            "warnings": ui_i18n.localize_all(notes, _lang_of(request)),
        }

    @app.post("/api/interviews/{slug}/{name}/prepare/accept")
    async def prepare_accept(slug: str, name: str, request: Request) -> Any:
        """Accept the one editor (D29 note 11-25): validated as one set (nothing written on an
        error), then split — job questions → ``job.json`` (only when drafted or edited in this
        pass), the whole set + plan → this interview's ``session.json``."""
        job = job_dir(slug)
        folder = interview_dir(slug, name)
        refuse_if_served(folder, "accept")
        payload = await read_json(request)
        target = _int(payload, "target_minutes", prep.DEFAULT_TARGET_MINUTES, 1, MAX_MINUTES)
        cv_ids = payload.get("cv_ids", [])
        if not isinstance(cv_ids, list) or not all(isinstance(x, str) for x in cv_ids):
            raise Refused("cv_ids must be a list of question ids", 422)
        res = prep.accept_prepared(
            job, folder, editor_reply(payload), target_minutes=target, cv_ids=frozenset(cv_ids)
        )
        return {
            "ok": True,
            "job_written": res.job_written,
            "job_questions": res.job_questions,
            "interview_questions": res.interview_questions,
            "cv_questions": res.cv_questions,
            "rescaled": res.rescaled,
            "ungrounded": res.ungrounded,
            "warnings": ui_i18n.localize_all(res.warnings, _lang_of(request)),
        }

    # ── the interview's other documents + the info pack copy (D28 note 11-25) ──
    @app.put("/api/interviews/{slug}/{name}/docs/{kind}")
    async def interview_doc(slug: str, name: str, kind: str, request: Request) -> Any:
        folder = interview_dir(slug, name)
        if kind not in ws.CANDIDATE_DOC_STEMS:
            raise Refused(f"unknown document kind {kind!r}", 404)
        refuse_if_served(folder, "replace a document")
        fname = safe_upload_name(request.headers.get("x-filename"))
        data = await read_body(request, fname, max_upload_bytes)
        with staged(folder, fname, data) as path:  # candidate data stays in its interview (D28)
            doc = ws.set_candidate_doc(folder, kind, path)
        return {"ok": True, "kind": kind, "doc": to_dict(doc)}

    @app.post("/api/interviews/{slug}/{name}/info/refresh")
    async def interview_info_refresh(slug: str, name: str) -> Any:
        job = job_dir(slug)
        folder = interview_dir(slug, name)
        refuse_if_served(folder, "refresh the info pack")
        return {"ok": True, "has_info": ws.copy_job_info(job, folder)}

    @app.put("/api/interviews/{slug}/{name}/cv")
    async def interview_cv(slug: str, name: str, request: Request) -> Any:
        folder = interview_dir(slug, name)
        if has_cv(folder):
            raise Refused("this interview already has a CV (docs/cv.*) — remove it first", 409)
        fname = safe_upload_name(request.headers.get("x-filename"))
        data = await read_body(request, fname, max_upload_bytes)
        with staged(folder, fname, data) as path:  # candidate data stays in its interview (D28)
            doc = ws.store_document(folder / DOCS_DIR, path, stem="cv")
        profile = cv_profile(ws.interview_cv_text(folder))  # #2376: the rules, no model
        ws.save_cv_profile(folder, profile)
        return {"ok": True, "doc": to_dict(doc), "profile": profile.as_dict()}

    # ── #2375: every candidate document can be removed (with the page's confirm) ──
    @app.delete("/api/interviews/{slug}/{name}/docs/{kind}")
    async def interview_doc_remove(slug: str, name: str, kind: str) -> Any:
        folder = interview_dir(slug, name)
        if kind not in ws.CANDIDATE_KINDS:
            raise Refused(f"unknown document kind {kind!r}", 404)
        refuse_if_served(folder, "remove a document")
        removed = ws.remove_candidate_doc(folder, kind)
        return {"ok": True, "kind": kind, "removed": removed}

    # ── #2376: the candidate's name / current title from the CV ──
    def profile_fallback(
        target: str, text: str, choice: PrepChoice, on_done: Callable[[CvProfile], None]
    ) -> Task:
        """The model fallback (the rules found nothing) as a background task: the run's prep
        profile, the CV on the API only with the per-run tick (else the local model, D12
        amendment 11-26 / SI1). One short call; the reply is grounded in the CV text."""

        def work(task: Task) -> dict[str, Any]:
            found = prep_chats(task, choice).cv(lambda chat: prep.cv_profile_from_model(chat, text))
            on_done(found)
            return {"profile": found.as_dict()}

        egress = egress_of(choice, job_part=False, cv_part=True)
        return board.start("profile", target, work, egress=egress)

    def fallback_reply(
        request: Request, target: str, text: str, payload: dict[str, Any], save: Callable
    ) -> dict[str, Any]:
        found = cv_profile(text)
        if found.found:
            save(found)
            return {"ok": True, "profile": found.as_dict(), "task": None}
        choice = prep_choice(payload, settings)
        if board.running() is not None:  # the model is busy: no fallback now, never a queue
            return {"ok": True, "profile": found.as_dict(), "task": None, "fallback": "busy"}
        task = profile_fallback(target, text, choice, save)
        return {"ok": True, "profile": found.as_dict(), "task": task.view(_lang_of(request))}

    @app.put("/api/jobs/{slug}/cv-profile")
    async def cv_profile_new(slug: str, request: Request) -> Any:
        """The start-interview form's CV, read for the name / title BEFORE any interview exists:
        staged inside ``interviews/`` (D28), its text kept in memory only, nothing stored. The
        rules first; nothing found → a model fallback task (``X-Prep`` = the run's draft choice)."""
        folder = job_dir(slug)
        raw = request.headers.get("x-prep")
        payload = interview_header(raw) if raw else {}
        fname = safe_upload_name(request.headers.get("x-filename"))
        data = await read_body(request, fname, max_upload_bytes)
        with staged(folder / ws.INTERVIEWS_DIR, fname, data) as path:
            text = extract_text(path)
        return fallback_reply(request, f"{slug}/new", text, payload, lambda _p: None)

    @app.post("/api/interviews/{slug}/{name}/cv-profile")
    async def cv_profile_row(slug: str, name: str, request: Request) -> Any:
        """An interview row's CV: the rules again, then the model fallback; what is found is
        kept in ``cv_profile.json`` (inside the interview, so purge removes it, D18)."""
        folder = interview_dir(slug, name)
        payload = await read_json(request)
        text = ws.interview_cv_text(folder)
        if not text:
            raise Refused("this interview has no CV", 404)
        return fallback_reply(
            request, f"{slug}/{name}", text, payload, lambda p: ws.save_cv_profile(folder, p)
        )

    @app.post("/api/interviews/{slug}/{name}/consent")
    async def interview_consent(slug: str, name: str, request: Request) -> Any:
        folder = interview_dir(slug, name)
        refuse_if_served(folder, "record consent")
        payload = await read_json(request)
        consent = consent_from(payload)
        if consent is None:
            raise Refused(
                "tick 'candidate agreed' — only the candidate's yes completes consent", 422
            )
        session = _raw_session(folder)
        session.consent = consent
        save_session(session, folder)
        return {"ok": True, "consent": to_dict(consent)}

    @app.delete("/api/interviews/{slug}/{name}")
    async def interview_purge(slug: str, name: str) -> Any:
        folder = interview_dir(slug, name)
        deleted = purge_bundle(folder)  # refuses (409) while a live cockpit holds .serve.lock
        return {"ok": True, "deleted_files": len(deleted), "folder": str(folder)}

    @app.post("/api/interviews/{slug}/{name}/rename")
    async def interview_rename(slug: str, name: str, request: Request) -> Any:
        """W6a (#2371): ``{"candidate": "<new display name>"}`` → the display name AND the folder
        (``workspace.rename_interview``: one atomic rename; 409 while a cockpit holds
        ``.serve.lock`` or when the new folder name is taken). The consent record is untouched
        (D18). Refused too while a model task writes into this interview."""
        folder = interview_dir(slug, name)
        payload = await read_json(request)
        candidate = _text(payload, "candidate", required=True)
        busy = board.running()
        if busy is not None and busy.target == f"{slug}/{name}":
            raise Refused(
                f"the model is busy with a {busy.kind} for {busy.target} — wait for it", 409
            )
        new = ws.rename_interview(folder, candidate)
        logger.info("interview %s/%s renamed → %s", slug, name, new.name)
        return {
            "ok": True,
            "name": new.name,
            "old_name": name,
            "moved": new.name != name,
            "interview": interview_view(slug, new, kids.url_for(new)),
        }

    @app.post("/api/interviews/{slug}/{name}/template")
    async def interview_template(slug: str, name: str, request: Request) -> Any:
        folder = interview_dir(slug, name)
        payload = await read_json(request)
        tname = _text(payload, "name", required=True, limit=80)
        overwrite = payload.get("overwrite") is True
        session = _raw_session(folder)
        path, left_out = tpl.save_session_as_template(root, folder, tname, overwrite=overwrite)
        words = {q.id: q.wording(session.languages.primary) for q in session.questions}
        return {
            "ok": True,
            "slug": path.stem,
            "left_out": [{"id": qid, "text": words.get(qid, "")} for qid in left_out],
        }

    @app.post("/api/interviews/{slug}/{name}/tailor")
    async def interview_tailor(slug: str, name: str, request: Request) -> Any:
        folder = interview_dir(slug, name)
        payload = await read_json(request)
        n = _int(payload, "n", prep.DEFAULT_N_CV_QUESTIONS, 1, 10)
        if not has_cv(folder):
            raise Refused("add the candidate's CV first", 422)
        # a CV-only run: on the API only with the per-run tick, otherwise on the local model
        choice = prep_choice(payload, settings)

        def work(task: Task) -> dict[str, Any]:
            chats = prep_chats(task, choice)
            qs = chats.cv(
                lambda chat: prep.draft_cv_questions(
                    folder,
                    chat,
                    n=n,
                    register=settings.pl_register,  # W4b
                    reviewer=chats.reviewer(cv=True),  # candidate data: the tick rule
                )
            )
            return {"questions": [q.id for q in qs]}

        langs = prep.session_languages(_raw_session(folder).languages)
        egress = egress_of(choice, job_part=False, cv_part=True, langs=langs)
        return board.start("tailor", f"{slug}/{name}", work, egress=egress).view(_lang_of(request))

    @app.get("/api/interviews/{slug}/{name}/cv-draft")
    async def cv_draft_view(slug: str, name: str) -> Any:
        folder = interview_dir(slug, name)
        session = _raw_session(folder)
        return {
            "draft": to_dict(prep.load_cv_draft(folder)),
            "requirements": [to_dict(r) for r in session.job.requirements],
            "languages": prep.session_languages(session.languages),
            # the editor's "Ask in" default for a language-check question (D15 note 11-25)
            "assess_language": session.languages.assess_language,
        }

    @app.delete("/api/interviews/{slug}/{name}/cv-draft")
    async def cv_draft_discard(slug: str, name: str) -> Any:
        folder = interview_dir(slug, name)
        path = folder / prep.CV_DRAFT_FILE
        if not path.is_file():
            raise Refused("no pending CV draft", 404)
        path.unlink()
        return {"ok": True}

    @app.post("/api/interviews/{slug}/{name}/cv-draft/accept")
    async def cv_draft_accept(slug: str, name: str, request: Request) -> Any:
        """Accept the edited CV-tailored questions into THIS interview only (never job.json)."""
        folder = interview_dir(slug, name)
        refuse_if_served(folder, "accept")
        payload = await read_json(request)
        raw = payload.get("questions")
        if not isinstance(raw, list) or not raw:
            raise Refused("no questions to accept — discard the draft instead", 422)
        session = _raw_session(folder)
        languages = prep.session_languages(session.languages)
        errors: list[str] = []
        questions: list[Question] = []
        for i, q in enumerate(raw):
            parsed = prep.parse_question(q, f"questions[{i}]", languages, errors)
            parsed.cv_tailored = True
            questions.append(parsed)
        if errors:
            raise prep.PrepError(errors)
        pending = prep.load_cv_draft(folder)
        draft = prep.CvDraft(
            questions=questions,
            cv_quotes={q.id: pending.cv_quotes.get(q.id, "") for q in questions},
            languages=languages,
            created_at=pending.created_at,
        )
        added = prep.accept_cv_draft(folder, draft)
        if (folder / prep.CV_DRAFT_FILE).is_file():
            prep.archive_draft(folder / prep.CV_DRAFT_FILE)
        return {"ok": True, "added": added}

    @app.post("/api/interviews/{slug}/{name}/cockpit")
    async def cockpit_open(slug: str, name: str) -> Any:
        folder = interview_dir(slug, name)
        child = kids.spawn(folder)  # on the event-loop thread: PDEATHSIG follows this thread
        if not await asyncio.to_thread(kids.wait_listening, child):
            code = kids.stop(folder)
            raise Refused(f"the cockpit did not start (exit {code}) — see the terminal", 502)
        return {"ok": True, "url": child.url, "port": child.port, "pid": child.proc.pid}

    @app.post("/api/interviews/{slug}/{name}/cockpit/stop")
    async def cockpit_stop(slug: str, name: str) -> Any:
        folder = interview_dir(slug, name)
        if kids.url_for(folder) is None:
            raise Refused("no cockpit started from here for this interview", 404)
        code = await asyncio.to_thread(kids.stop, folder)
        return {"ok": True, "exit_code": code}

    # ── reports (read-only, from inside the workspace) ──
    @app.get("/report/{slug}/{name}/{file}")
    async def report(slug: str, name: str, file: str) -> Response:
        folder = interview_dir(slug, name)
        if not _REPORT_NAME.match(file):
            return _error(404, "not a report file")
        path = folder / file
        if not path.is_file():
            return _error(404, "no such report")
        real = inside(root, path)
        if real.parent != folder:
            return _error(403, "that path is outside the interview folder")
        if real.suffix == ".html":
            return HTMLResponse(
                real.read_text(encoding="utf-8"), headers={"Content-Security-Policy": REPORT_CSP}
            )
        return Response(
            real.read_text(encoding="utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Security-Policy": REPORT_CSP},
        )

    return app


def serve_workspace(
    settings: Settings,
    root: Path | None = None,
    chat_factory: Callable[[], object] | None = None,
    prep_chat_factory: Callable[[bool], object] | None = None,
    model_probe: Callable[[], tuple[list[dict[str, Any]] | None, int | None]] | None = None,
    review_chat_factory: Callable[[str], object] | None = None,
) -> None:
    """Launch uvicorn on the loopback host/port (D14). One SIGINT stops it: uvicorn's graceful
    shutdown runs the lifespan, which sends each cockpit child ONE SIGINT and waits (bounded).
    ``chat_factory`` / ``prep_chat_factory`` / ``model_probe`` / ``review_chat_factory`` (W4b)
    are for stub smoke runs only. W6b: the server is ``home_server`` (writes / clears the root's
    run file around listening), run as ``uvicorn.run`` would run one process."""
    from .server import _trap_sigterm, _Terminated  # noqa: PLC0415 — the same SIGTERM rule

    previous = _trap_sigterm()
    home_root: Path | None = None
    try:
        kids = CockpitChildren(settings, own_port=settings.port)
        app = create_workspace_app(
            settings,
            root,
            children=kids,
            chat_factory=chat_factory,
            prep_chat_factory=prep_chat_factory,
            model_probe=model_probe,
            review_chat_factory=review_chat_factory,
        )
        home_root = app.state.root
        server = home_server(app, settings, home_root)
        try:
            server.run()  # what uvicorn.run does for one process, with the run-file hooks
        except KeyboardInterrupt:
            pass
        finally:
            kids.stop_all()  # a startup failure or a forced exit still stops the children
        if not server.started:
            sys.exit(UVICORN_STARTUP_FAILURE)  # as uvicorn.run: the port could not be bound
    except _Terminated:
        pass
    finally:
        if home_root is not None:
            procs.clear_home_run_file(home_root)  # any exit path; only OUR file (pid match)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def home_server(app: FastAPI, settings: Settings, root: Path) -> Any:
    """W6b (#2382, D28): a ``uvicorn.Server`` that writes the workspace root's run file once it
    LISTENS (after the bind — a launcher that reads it can connect) and clears it first thing on
    shutdown (stop advertising, then drain). Only this process's file is ever removed."""
    import uvicorn  # noqa: PLC0415

    class HomeServer(uvicorn.Server):
        async def startup(self, sockets: list | None = None) -> None:
            await super().startup(sockets=sockets)
            if self.started and not self.should_exit:
                port = (
                    self.servers[0].sockets[0].getsockname()[1] if self.servers else settings.port
                )
                path = procs.write_home_run_file(root, port, host=settings.host)
                logger.info("workspace home run file %s (port %d)", path, port)

        async def shutdown(self, sockets: list | None = None) -> None:
            procs.clear_home_run_file(root)
            await super().shutdown(sockets=sockets)

    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level="warning",
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_S,
    )
    return HomeServer(config)

"""Generated interview prep (D29): the chat model DRAFTS, code VALIDATES, the recruiter ACCEPTS.

Two drafts, both setup-time help, never a live path (D16) and never a judgement of a candidate
(D11/SI2 — only the fields below are kept from a reply, so no score, rank or verdict can reach a
file):

- ``draft_job_prep(job_dir, chat)`` — from the job's offer text (``workspace.offer_text``), title
  and session languages: requirements (must|nice, weight, ``source_quote``), questions (wording in
  EVERY session language, intent, expected signals, requirement ids, ``assesses_language``) and a
  timed plan. Written to ``jobs/<job>/draft.json`` as PENDING — ``job.json`` is untouched until
  ``accept_draft`` (the recruiter's click) validates the (optionally edited) draft again and merges
  it in.
- ``draft_cv_questions(interview_dir, chat)`` — questions probing the claims in ONE candidate's CV,
  marked ``cv_tailored=True`` and written to that interview bundle's ``draft_cv.json``; candidate
  data, so never job.json and never a template (D28/D29). ``accept_cv_draft`` merges them into the
  bundle's ``session.json``.

The validator is deterministic and does the real work (D29; D17 spirit — grounding is checked by
code, not trusted): JSON parse after think-stripping, required keys and types, unique ids, every
``requirement_ids`` entry resolves, a non-empty wording in every session language, ``kind`` in
must|nice, weight in (0, 3], plan section names from ``PLAN_SECTIONS`` (all of them; "language
check" may be left out only when no question ``assesses_language``), every question in exactly one
section, positive minutes summing to the target — when ONLY the sum is off, the minutes are
rescaled in code (largest remainder), no model call. Grounding: a requirement's ``source_quote``
must appear in the offer (whitespace/case/typographic quotes normalised, Polish diacritics kept);
an ungrounded requirement is KEPT with ``grounded=False`` and listed — the recruiter decides.

On a structural failure the model gets ONE repair call carrying the validator's error list; still
invalid → ``PrepError`` with the reasons and nothing is written. The provider's ``ChatError``
propagates unchanged. Cold-cache resets (D23) are the caller's job (CLI / eval script).

#2042 (measured with ``scripts/eval_prep.py``): on a MODEL draft, a question in "language check"
without ``assesses_language`` is moved in code to the section that fits, minutes following
(``enforce_language_check``, no model call); an edited draft keeps the recruiter's arrangement and
only gets a warning (``draft_warnings``). 'must' requirements no question links are listed in
``PrepDraft.unprobed_musts`` / ``warnings``. The repair prompt is kept inside the loaded context
window (``fit_repair_prompt``: compact echo → shorter echo → shorter document excerpt, logged).

#2059 (D15 note 11-25): a question may carry ``ask_language`` — the session language it is ASKED
in. The validator accepts it (absent/empty = default rule; anything else must be a session
language); both drafts write the default rule out in code after parsing
(``set_default_ask_languages``: assessed language for ``assesses_language``, else primary). The
prompts do not ask the model for it.

#2052 (D29 note 11-25): one pass on the job page. ``prepared_set`` is the ONE editor's content
(the job bank merged with a pending job draft via ``merge_draft`` — the rule ``accept_draft``
applies — then the interview's CV questions); ``accept_prepared`` validates the whole edited set as
one and splits it: job questions → ``job.json`` (only when drafted or edited in this pass), every
question + the plan → the interview's ``session.json``. CV questions never become job questions.

#2373 (W4a): every question has a ``kind`` (experience | technical | knowledge | behavioural).
The recruiter sets the type mix in percent per run (``DEFAULT_KIND_RATIO`` 40/25/20/15); the
job-prep prompt asks for ``kind_counts`` (largest remainder) with per-type rules (only
"experience" must be past-behaviour); a MODEL job draft must give every question a kind and stay
within ±``KIND_TOLERANCE`` of the counts (``kind_mix_errors``, else the usual repair call). CV
questions get a kind too (prompted; missing → "experience") but do NOT count toward the ratio:
the ratio shapes the job's shared bank, CV questions are a fixed per-candidate add-on drafted
claim by claim. Edits and accepts take any mix (a missing kind reads as the default).
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from . import languages, ui_i18n
from .analysis import _extract_json, strip_think_blocks
from .config import route_backend
from .intake import MAX_PROFILE_CHARS, CvProfile
from .llm import TRUNCATION_CONTEXT_MARGIN_TOKENS, ChatError
from .models import (
    DEFAULT_QUESTION_KIND,
    QUESTION_KINDS,
    InterviewPlan,
    JobSpec,
    Languages,
    PlanSection,
    Question,
    Requirement,
    RequirementKind,
    Session,
    load_json,
    save_json,
    to_dict,
)
from .session_lock import SessionLocked, live_owner
from .store import SESSION_FILE, load_session, save_session
from .workspace import WorkspaceError, fresh_question, load_job, now_iso, offer_text, save_job

logger = logging.getLogger("recruiter_copilot.prep")

DRAFT_FILE = "draft.json"  # jobs/<job>/draft.json — pending job prep
CV_DRAFT_FILE = "draft_cv.json"  # interviews/<…>/draft_cv.json — pending CV-tailored questions

# D29: the plan's section names, in interview order.
LANGUAGE_CHECK = "language check"
PLAN_SECTIONS = ("intro", "experience", "technical", LANGUAGE_CHECK, "candidate questions", "close")
CV_SECTION = "experience"  # where accepted CV-tailored questions go in an existing plan

MAX_WEIGHT = 3.0
# #2373 (W4a): the default question-type mix in percent (user decision 12-01), set per run on the
# generate / prepare forms; a model draft's kind counts must be within ``KIND_TOLERANCE`` of the
# counts this ratio gives (``kind_counts``).
DEFAULT_KIND_RATIO: dict[str, int] = {
    "experience": 40,
    "technical": 25,
    "knowledge": 20,
    "behavioural": 15,
}
KIND_TOLERANCE = 1
DEFAULT_TARGET_MINUTES = 45
DEFAULT_N_QUESTIONS = 8
DEFAULT_N_CV_QUESTIONS = 3
# Prompt budget: the offer/CV text is cut here (logged) so one huge document cannot crowd out the
# answer. ``max_tokens`` is a real cap on the api profile only (Ollama drops it, #2019).
MAX_DOC_CHARS = 12_000
PREP_MAX_TOKENS = 6_000
CV_MAX_TOKENS = 3_000
MAX_REPORTED_ERRORS = 30
MAX_ECHOED_REPLY_CHARS = 8_000
# Repair context guard (#2042): when the repair prompt is estimated to cross the loaded window −
# the D23 truncation margin, the echoed reply and then the offer/CV excerpt are cut, never below
# these floors (the validator always reads the FULL offer/CV, so grounding is unaffected).
MIN_ECHOED_REPLY_CHARS = 1_500
MIN_DOC_CHARS = 2_000

# W4b (#2374): the editable Polish term list (calque → the usual term), next to this module.
PL_TERMS_FILE = Path(__file__).with_name("pl_terms.json")
DEFAULT_PL_REGISTER = "formal"  # user decision 12-01 (Settings.pl_register)
# The PL review pass (the ``pl_wording`` row): one call, no repair; a reply that does not keep
# the same ids, count and kinds falls back to the unreviewed draft with a note.
PL_REVIEW_MAX_TOKENS = 3_000
PL_REVIEW_SYSTEM = (
    "You edit the Polish wording of interview questions a recruiter reads aloud. You change "
    "wording only — never what a question asks. Never judge, score or rank any candidate. Reply "
    "with ONE JSON object and nothing else."
)

# #2061: the one list of supported languages lives in ``languages`` (English names here).
LANGUAGE_NAMES = languages.LANGUAGE_NAMES

PREP_SYSTEM = (
    "You help a recruiter PREPARE a job interview. You only draft; the recruiter reviews, edits "
    "and accepts. Never judge, score, rank or give a verdict about any candidate. Reply with ONE "
    "JSON object and nothing else."
)


class PrepError(WorkspaceError):
    """The draft could not be made valid (after the one repair call); nothing was written."""

    def __init__(self, reasons: list[str], stats: PrepStats | None = None) -> None:
        self.reasons = list(reasons)
        self.stats = stats
        shown = "; ".join(self.reasons[:8]) + (" …" if len(self.reasons) > 8 else "")
        super().__init__(f"interview prep draft invalid ({len(self.reasons)} problem(s)): {shown}")


# ── draft shapes (on disk as JSON via models.save_json) ─────────────────────────────────────


@dataclass
class PrepStats:
    """How the draft was obtained — for the recruiter's info and the measurement (no candidate
    data). ``first_try_errors`` are the validator's reasons that triggered the repair call;
    ``call_input_tokens`` the prompt tokens of each call (first, repair); ``language_moves`` the
    code moves out of "language check" (``enforce_language_check``); ``repair_cuts`` what the
    repair context guard cut from the repair prompt. ``provider`` + ``model`` name who drafted it
    (D12 amendment 11-26: ``ollama`` = on this machine; ``openai-compatible`` / ``anthropic`` =
    sent to that API) — never a key."""

    model: str = ""
    provider: str = ""
    # W3b: the route record — ``feature`` (``prep``) and ``backend`` (``local`` = this machine,
    # ``cloud`` = sent to ``provider``; ``""`` = a provider this code does not know, e.g. a stub)
    feature: str = "prep"
    backend: str = ""
    calls: int = 0
    first_try_valid: bool = False
    repair_used: bool = False
    rescaled: bool = False
    wall_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    truncation: list[str] = field(default_factory=list)
    first_try_errors: list[str] = field(default_factory=list)
    call_input_tokens: list[int] = field(default_factory=list)
    language_moves: list[str] = field(default_factory=list)
    repair_cuts: list[str] = field(default_factory=list)
    added_nice: list[str] = field(default_factory=list)  # ids added from offer nice-to-haves
    linked_questions: list[str] = field(default_factory=list)  # "q6 → r2" links made in code
    placed_questions: list[str] = field(default_factory=list)  # W4b: "q3 → technical" in code


@dataclass
class PlReview:
    """W4b (#2374): the PL review pass's record on a draft (no candidate data, never a key).
    ``ran`` = the call was made; ``fell_back`` = its reply was not used (``note`` says why: the
    draft keeps the unreviewed Polish); ``skipped`` = why it did not run (``off`` |
    ``no_polish``); ``changed`` = ids whose Polish wording the pass rewrote. ``backend`` / ``provider``
    / ``model`` = the ``pl_wording`` route it ran on (``local`` = this machine)."""

    ran: bool = False
    fell_back: bool = False
    skipped: str = ""
    note: str = ""
    feature: str = "pl_wording"
    backend: str = ""
    provider: str = ""
    model: str = ""
    wall_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reviewed: int = 0  # how many Polish wordings were sent
    changed: list[str] = field(default_factory=list)


@dataclass
class PrepDraft:
    """``jobs/<job>/draft.json``: pending until ``accept_draft`` (D29: never used before).
    ``warnings`` are for the recruiter (never errors, never about a candidate): see
    ``draft_warnings``."""

    job_title: str
    languages: list[str] = field(default_factory=list)
    target_minutes: int = DEFAULT_TARGET_MINUTES
    requirements: list[Requirement] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    plan: InterviewPlan = field(default_factory=InterviewPlan)
    ungrounded: list[str] = field(default_factory=list)  # requirement ids, grounded=False
    unprobed_musts: list[str] = field(default_factory=list)  # must ids no question links
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    status: str = "pending"
    stats: PrepStats = field(default_factory=PrepStats)
    # #2067: drafted by "regenerate job questions" on a job that has a bank — Accept REPLACES the
    # bank's requirements, questions and plan instead of appending (False: the D29 merge rule)
    replaces_bank: bool = False
    # #2373: the type mix this draft was asked for — ``kind_ratio`` in percent (the form's four
    # inputs) and ``kind_counts`` the question counts the prompt asked for (``kind_counts`` of the
    # ratio and n_questions). Empty = a draft older than #2373 (or an edited one built in code).
    kind_ratio: dict[str, int] = field(default_factory=dict)
    kind_counts: dict[str, int] = field(default_factory=dict)
    # W4b (#2374): the Polish register the draft was asked for ("" = no Polish, or older than
    # W4b) and the PL review pass's record.
    pl_register: str = ""
    pl_review: PlReview = field(default_factory=PlReview)


@dataclass
class CvDraft:
    """``interviews/<…>/draft_cv.json``: CV-tailored questions (candidate data, D28) pending
    ``accept_cv_draft``. ``cv_quotes`` maps question id → the CV words it probes."""

    questions: list[Question] = field(default_factory=list)
    cv_quotes: dict[str, str] = field(default_factory=dict)
    ungrounded: list[str] = field(default_factory=list)  # question ids, cv_quote not in the CV
    languages: list[str] = field(default_factory=list)
    created_at: str = ""
    status: str = "pending"
    stats: PrepStats = field(default_factory=PrepStats)
    pl_register: str = ""  # W4b, as on PrepDraft
    pl_review: PlReview = field(default_factory=PlReview)
    warnings: list[str] = field(default_factory=list)  # W4b: term-list hits, review fallback


@dataclass
class PrepValidation:
    errors: list[str] = field(default_factory=list)
    requirements: list[Requirement] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    plan: InterviewPlan | None = None
    ungrounded: list[str] = field(default_factory=list)
    rescaled: bool = False
    cv_quotes: dict[str, str] = field(default_factory=dict)
    placed: list[str] = field(default_factory=list)  # W4b: "q3 → technical" placed in code


# ── helpers ─────────────────────────────────────────────────────────────────────────────────


def session_languages(languages: Languages) -> list[str]:
    """The languages every question needs a wording in: primary, then secondary (if different)."""
    return languages.codes()


def set_default_ask_languages(questions: list[Question], languages: Languages) -> list[str]:
    """D15 note 11-25 (#2059): a GENERATED question without ``ask_language`` gets the default rule
    written out (assessed language for ``assesses_language``, else primary), in code after
    parsing — the prompt is not asked for it. Returns ``<id>→<lang>`` for each one set."""
    out: list[str] = []
    for q in questions:
        if not q.ask_language:
            q.ask_language = q.default_ask_language(languages)
            out.append(f"{q.id}→{q.ask_language}")
    return out


_TYPO = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        " ": " ",
        "…": "...",
    }
)
_QUOTE_EDGES = " \"'.,;:!?-*•()[]"


def normalise_text(text: str) -> str:
    """Grounding form: NFC, typographic quotes/dashes → ASCII, casefold, whitespace collapsed.
    Polish diacritics are KEPT (``ł`` never matches ``l``)."""
    t = unicodedata.normalize("NFC", text).translate(_TYPO).casefold()
    return " ".join(t.split())


def quote_in_text(quote: str, haystack_normalised: str) -> bool:
    """Does ``quote`` appear in the (normalised) text? An elision (``...``/``…``) splits the quote
    into parts that must all appear, in order. An empty quote is never grounded."""
    parts = [p.strip(_QUOTE_EDGES) for p in normalise_text(quote).split("...")]
    parts = [p for p in parts if p]
    if not parts:
        return False
    pos = 0
    for part in parts:
        i = haystack_normalised.find(part, pos)
        if i < 0:
            return False
        pos = i + len(part)
    return True


def normalise_section_name(name: str) -> str:
    return " ".join(name.replace("_", " ").replace("-", " ").casefold().split())


def rescale_minutes(minutes: list[float], target: int) -> list[int]:
    """Positive integer minutes proportional to ``minutes`` that sum to exactly ``target``
    (largest-remainder, each section ≥ 1, ties to the earlier section). Deterministic."""
    n = len(minutes)
    if n == 0 or target < n or any(m <= 0 for m in minutes):
        raise ValueError(f"cannot fit {n} section(s) into {target} minute(s)")
    total = float(sum(minutes))
    raw = [m * target / total for m in minutes]
    out = [max(1, math.floor(r)) for r in raw]
    diff = target - sum(out)
    order = sorted(range(n), key=lambda i: (-(raw[i] - math.floor(raw[i])), i))
    k = 0
    while diff > 0:
        out[order[k % n]] += 1
        diff -= 1
        k += 1
    while diff < 0:
        i = max((j for j in range(n) if out[j] > 1), key=lambda j: (out[j], -j))
        out[i] -= 1
        diff += 1
    return out


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _as_id(v: object) -> str:
    if isinstance(v, bool):
        return ""
    if isinstance(v, int):
        return str(v)
    return v.strip() if isinstance(v, str) else ""


def _str_list(v: object, where: str, errors: list[str]) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        errors.append(f"{where}: must be a list of strings")
        return []
    return [x.strip() for x in v if x.strip()]


def _cap(text: str, limit: int, what: str) -> str:
    if len(text) <= limit:
        return text
    logger.warning("%s is %d chars; the prompt carries the first %d", what, len(text), limit)
    return text[:limit] + "\n[… cut for length]"


# ── question types and the type mix (#2373, W4a) ──────────────────────────────────────────


_KIND_LIST = ", ".join(QUESTION_KINDS)
_KIND_ALIASES = {"behavioral": "behavioural"}  # the US spelling a model may write


def kind_ratio_errors(raw: object) -> list[str]:
    """Problems with a type mix from a form or the CLI: an object with a whole-number share from
    0 to 100 for each of ``QUESTION_KINDS`` (no other key) that add up to 100. ``[]`` = valid."""
    if not isinstance(raw, dict) or set(raw) != set(QUESTION_KINDS):
        return [f"kind_ratio must give a share for each of {_KIND_LIST}"]
    errors = [
        f"kind_ratio.{k} must be a whole number from 0 to 100"
        for k in QUESTION_KINDS
        if not _is_number(raw[k]) or int(raw[k]) != raw[k] or not 0 <= raw[k] <= 100
    ]
    if not errors:
        total = sum(int(raw[k]) for k in QUESTION_KINDS)
        if total != 100:
            errors.append(f"kind_ratio must add up to 100, got {total}")
    return errors


def kind_ratio(raw: object = None) -> dict[str, int]:
    """A checked type mix in ``QUESTION_KINDS`` order; ``None`` = ``DEFAULT_KIND_RATIO``. Raises
    ``PrepError`` with ``kind_ratio_errors`` when it is not valid."""
    if raw is None:
        return dict(DEFAULT_KIND_RATIO)
    errors = kind_ratio_errors(raw)
    if errors:
        raise PrepError(errors)
    assert isinstance(raw, dict)
    return {k: int(raw[k]) for k in QUESTION_KINDS}


def kind_counts(ratio: dict[str, int], n: int) -> dict[str, int]:
    """Question counts per type for ``n`` questions: the largest-remainder (Hamilton) rounding of
    ``n × share / 100``, so they always sum to ``n``; a remainder tie goes to the earlier type in
    ``QUESTION_KINDS`` order; a 0 % type always gets 0. 8 at 40/25/20/15 → 3/2/2/1."""
    raw = [ratio.get(k, 0) * n / 100 for k in QUESTION_KINDS]
    out = [math.floor(r) for r in raw]
    left = n - sum(out)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - out[i]), i))
    for i in order[:left]:
        out[i] += 1
    return dict(zip(QUESTION_KINDS, out))


def _kind_list(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {counts.get(k, 0)}" for k in QUESTION_KINDS)


def count_kinds(questions: list[Question]) -> dict[str, int]:
    """How many questions of each type (an unknown ``kind`` counts as the default)."""
    got = dict.fromkeys(QUESTION_KINDS, 0)
    for q in questions:
        got[q.kind_or_default()] += 1
    return got


def kind_mix_errors(
    questions: list[Question], ratio: dict[str, int], tolerance: int = KIND_TOLERANCE
) -> list[str]:
    """MODEL drafts only (the recruiter may arrange an edit as they like): every type's count
    must be within ``tolerance`` of ``kind_counts(ratio, len(questions))``. The ratio is applied
    to the number of questions the draft HAS (the prompt asks for n; n itself has never been a
    validator rule), so a draft one question short is judged on its mix, not its length."""
    want = kind_counts(ratio, len(questions))
    got = count_kinds(questions)
    if all(abs(got[k] - want[k]) <= tolerance for k in QUESTION_KINDS):
        return []
    return [
        f"questions: kind counts {_kind_list(got)} are not within ±{tolerance} of the requested "
        f"{_kind_list(want)}"
    ]


# ── validation (deterministic) ──────────────────────────────────────────────────────────────


def _parse_requirements(
    raw: object, offer_norm: str, errors: list[str]
) -> tuple[list[Requirement], list[str]]:
    if not isinstance(raw, list) or not raw:
        errors.append("requirements: must be a non-empty list")
        return [], []
    out: list[Requirement] = []
    ungrounded: list[str] = []
    seen: set[str] = set()
    for i, r in enumerate(raw):
        where = f"requirements[{i}]"
        if not isinstance(r, dict):
            errors.append(f"{where}: must be an object")
            continue
        rid = _as_id(r.get("id"))
        if not rid:
            errors.append(f"{where}: id must be a non-empty string")
        elif rid in seen:
            errors.append(f"{where}: duplicate requirement id {rid!r}")
        seen.add(rid)
        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{where} ({rid}): text must be a non-empty string")
            text = ""
        kind = str(r.get("kind", "")).strip().casefold()
        if kind not in {k.value for k in RequirementKind}:
            errors.append(f"{where} ({rid}): kind must be 'must' or 'nice', got {r.get('kind')!r}")
            kind = RequirementKind.MUST.value
        weight = r.get("weight")
        if not _is_number(weight) or not 0 < float(weight) <= MAX_WEIGHT:
            errors.append(f"{where} ({rid}): weight must be a number in (0, 3], got {weight!r}")
            weight = 1.0
        quote = r.get("source_quote", "")
        quote = quote.strip() if isinstance(quote, str) else ""
        grounded = quote_in_text(quote, offer_norm)
        if not grounded and rid:
            ungrounded.append(rid)
        out.append(
            Requirement(
                id=rid,
                text=text.strip(),
                kind=RequirementKind(kind),
                weight=float(weight),
                source_quote=quote,
                grounded=grounded,
            )
        )
    return out, ungrounded


def parse_question(
    q: object, where: str, languages: list[str], errors: list[str], *, require_kind: bool = False
) -> Question:
    """One question object → ``Question`` under the validator's field rules (D29).

    Problems are APPENDED to ``errors`` (machine form, ``questions[i] (id): …``) instead of raised,
    so a caller can collect every reason before refusing; the returned question is then partial.
    Used by ``validate_prep`` / the CV-draft validator and by the workspace app's CV accept.

    #2373: ``kind`` must be one of ``QUESTION_KINDS`` when given; absent/empty = the default
    (an older file or an edit without it) unless ``require_kind`` (a model's job draft)."""
    if not isinstance(q, dict):
        errors.append(f"{where}: must be an object")
        return Question(id="", text={})
    qid = _as_id(q.get("id"))
    label = f"{where} ({qid})" if qid else where
    raw_text = q.get("text")
    wording: dict[str, str] = {}
    if not isinstance(raw_text, dict):
        errors.append(f"{label}: text must be an object mapping language → wording")
    else:
        for lang in languages:
            value = raw_text.get(lang)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{label}: no wording in session language {lang!r}")
            else:
                wording[lang] = value.strip()
    intent = q.get("intent", "")
    if not isinstance(intent, str):
        errors.append(f"{label}: intent must be a string")
        intent = ""
    assesses = q.get("assesses_language", False)
    if not isinstance(assesses, bool):
        errors.append(f"{label}: assesses_language must be true or false")
        assesses = False
    return Question(
        id=qid,
        text=wording,
        intent=intent.strip(),
        expected_signals=_str_list(q.get("expected_signals"), f"{label}.expected_signals", errors),
        requirement_ids=_str_list(q.get("requirement_ids"), f"{label}.requirement_ids", errors),
        assesses_language=assesses,
        ask_language=_parse_ask_language(q.get("ask_language"), label, languages, errors),
        kind=_parse_kind(q.get("kind"), label, errors, require_kind),
    )


def _parse_kind(raw: object, label: str, errors: list[str], required: bool) -> str:
    """Optional ``kind`` (#2373): one of ``QUESTION_KINDS`` (case/space tolerant, "behavioral"
    read as "behavioural"); absent/empty → ``DEFAULT_QUESTION_KIND``, an error when ``required``."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if required:
            errors.append(f"{label}: question kind is missing — use one of {_KIND_LIST}")
        return DEFAULT_QUESTION_KIND
    code = raw.strip().casefold() if isinstance(raw, str) else ""
    code = _KIND_ALIASES.get(code, code)
    if code not in QUESTION_KINDS:
        errors.append(f"{label}: question kind {raw!r} is not one of {_KIND_LIST}")
        return DEFAULT_QUESTION_KIND
    return code


def _parse_ask_language(raw: object, label: str, languages: list[str], errors: list[str]) -> str:
    """Optional ``ask_language`` (D15 note 11-25): absent/empty = the default rule; otherwise it
    must be one of the session languages."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        errors.append(f"{label}: ask_language must be a language code")
        return ""
    code = raw.strip().lower()
    if code and languages and code not in languages:
        errors.append(f"{label}: ask_language {code!r} is not a session language")
        return ""
    return code


def check_questions(
    questions: list[Question],
    languages: list[str],
    requirement_ids: set[str],
    taken: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Rules shared by every question set: ids present and unique (and not in ``taken``), a
    wording in every session language, ``ask_language`` (when set) is a session language, every
    requirement id resolves."""
    errors: list[str] = []
    seen: set[str] = set()
    for i, q in enumerate(questions):
        label = f"questions[{i}] ({q.id})" if q.id else f"questions[{i}]"
        if not q.id:
            errors.append(f"{label}: id must be a non-empty string")
        elif q.id in seen or q.id in taken:
            errors.append(f"{label}: duplicate question id {q.id!r}")
        seen.add(q.id)
        for lang in languages:
            if not (q.text.get(lang) or "").strip():
                errors.append(f"{label}: no wording in session language {lang!r}")
        if languages and q.ask_language and q.ask_language not in languages:
            errors.append(f"{label}: ask_language {q.ask_language!r} is not a session language")
        if q.kind not in QUESTION_KINDS:  # #2373
            errors.append(f"{label}: question kind {q.kind!r} is not one of {_KIND_LIST}")
        for rid in q.requirement_ids:
            if rid not in requirement_ids:
                errors.append(f"{label}: requirement id {rid!r} does not resolve")
    return errors


def _parse_plan(
    raw: object,
    question_ids: list[str],
    any_assesses: bool,
    target_minutes: int,
    errors: list[str],
    require_all_sections: bool,
) -> tuple[InterviewPlan | None, bool]:
    if not isinstance(raw, dict) or not isinstance(raw.get("sections"), list):
        errors.append("plan: must be an object with a 'sections' list")
        return None, False
    sections: list[PlanSection] = []
    minutes: list[float] = []
    placed: dict[str, int] = {qid: 0 for qid in question_ids}
    names: list[str] = []
    for i, s in enumerate(raw["sections"]):
        where = f"plan.sections[{i}]"
        if not isinstance(s, dict):
            errors.append(f"{where}: must be an object")
            continue
        name = normalise_section_name(str(s.get("name", "")))
        if name not in PLAN_SECTIONS:
            errors.append(
                f"{where}: name {s.get('name')!r} is not one of {', '.join(PLAN_SECTIONS)}"
            )
        elif name in names:
            errors.append(f"{where}: duplicate section {name!r}")
        names.append(name)
        m = s.get("minutes")
        if not _is_number(m) or float(m) <= 0:
            errors.append(f"{where} ({name}): minutes must be a positive number, got {m!r}")
            m = 1
        ids = _str_list(s.get("question_ids"), f"{where}.question_ids", errors)
        for qid in ids:
            if qid not in placed:
                errors.append(f"{where} ({name}): question id {qid!r} does not resolve")
            else:
                placed[qid] += 1
        sections.append(PlanSection(name=name, minutes=0, question_ids=ids))
        minutes.append(float(m))
    if not sections:
        errors.append("plan.sections: must not be empty")
    if require_all_sections:
        missing = [n for n in PLAN_SECTIONS if n not in names]
        if LANGUAGE_CHECK in missing and not any_assesses:
            missing.remove(LANGUAGE_CHECK)
        for n in missing:
            hint = " (a question assesses language)" if n == LANGUAGE_CHECK else ""
            errors.append(f"plan: missing section {n!r}{hint}")
    for qid, count in placed.items():
        if count != 1:
            errors.append(
                f"plan: question {qid!r} must appear in exactly one section, found {count}"
            )
    if sections and len(sections) > target_minutes:
        errors.append(f"plan: {len(sections)} sections cannot fit in {target_minutes} minute(s)")
    if errors:
        return None, False
    ints = [int(m) for m in minutes]
    rescaled = any(m != int(m) for m in minutes) or sum(ints) != target_minutes
    final = rescale_minutes(minutes, target_minutes) if rescaled else ints
    for section, mins in zip(sections, final):
        section.minutes = mins
    if rescaled:
        logger.info(
            "plan minutes %s summed to %s, not %d — rescaled in code to %s",
            minutes,
            sum(minutes),
            target_minutes,
            final,
        )
    return InterviewPlan(sections=sections, target_minutes=target_minutes), rescaled


# W4b carry-over (#2374): the plan's sections are not the question types — there is no
# "knowledge" or "behavioural" section, so a model draft may leave those questions out of every
# section (measured 12-07: q3/q6, both knowledge, on mixed_support and the 12-01 offer). The type's
# natural home; "language check" only for a question that assesses language.
KIND_SECTION = {
    "experience": "experience",
    "behavioural": "experience",
    "technical": "technical",
    "knowledge": "technical",
}


def place_unplaced_questions(
    raw_plan: object, questions: list[Question]
) -> tuple[object, list[str]]:
    """MODEL drafts only (like ``enforce_language_check``, no model call): a question id no
    section lists is appended to the section that fits — the section of another question sharing
    a requirement id with it, else its kind's section (``KIND_SECTION``), else "technical" /
    "experience", else the first section; "language check" only when it assesses language.
    Minutes are untouched. A malformed plan (or a question listed twice) is left for the
    validator. Returns ``(plan, ["q3 → technical", …])`` — the plan a copy when changed."""
    if not isinstance(raw_plan, dict) or not isinstance(raw_plan.get("sections"), list):
        return raw_plan, []
    sections = [s for s in raw_plan["sections"] if isinstance(s, dict)]
    if len(sections) != len(raw_plan["sections"]) or not sections:
        return raw_plan, []
    listed: dict[str, int] = {}
    for s in sections:
        ids = s.get("question_ids")
        if not isinstance(ids, list):
            return raw_plan, []
        for qid in ids:
            listed[str(qid)] = listed.get(str(qid), 0) + 1
    missing = [q for q in questions if q.id and q.id not in listed]
    if not missing:
        return raw_plan, []
    plan = copy.deepcopy(raw_plan)
    by_name = {normalise_section_name(str(s.get("name", ""))): s for s in plan["sections"]}
    where = {str(qid): s for s in plan["sections"] for qid in s["question_ids"]}
    placed: list[str] = []
    for q in missing:
        target = None
        if q.assesses_language:
            target = by_name.get(LANGUAGE_CHECK)
        for other in questions:
            if target is not None:
                break
            shared = set(q.requirement_ids) & set(other.requirement_ids)
            home = where.get(other.id)
            if other.id != q.id and shared and home is not None:
                if normalise_section_name(str(home.get("name", ""))) != LANGUAGE_CHECK:
                    target = home
        for name in (KIND_SECTION.get(q.kind), "technical", "experience"):
            if target is None and name:
                target = by_name.get(name)
        target = target if target is not None else plan["sections"][0]
        target["question_ids"].append(q.id)
        where[q.id] = target
        placed.append(f"{q.id} → {normalise_section_name(str(target.get('name', '')))}")
    logger.info("placed question(s) the plan left out: %s", placed)
    return plan, placed


def validate_prep(
    obj: object,
    *,
    languages: list[str],
    offer: str,
    target_minutes: int,
    require_all_sections: bool = True,
    kind_ratio: dict[str, int] | None = None,
) -> PrepValidation:
    """The D29 validator for a job-prep reply (or an edited draft, ``require_all_sections=False``
    — the recruiter may remove plan sections). Structural problems go to ``errors``; ungrounded
    requirements and a rescaled plan are NOT errors (flagged / fixed in code).

    #2373: ``kind_ratio`` (a MODEL draft's requested type mix) makes ``kind`` required on every
    question and adds the ±``KIND_TOLERANCE`` mix rule (``kind_mix_errors``); without it (an
    edit, an accept) a missing kind reads as the default and any mix is accepted."""
    v = PrepValidation()
    if not isinstance(obj, dict) or not obj:
        v.errors.append("the reply is not a JSON object")
        return v
    offer_norm = normalise_text(offer)
    v.requirements, v.ungrounded = _parse_requirements(
        obj.get("requirements"), offer_norm, v.errors
    )
    raw_qs = obj.get("questions")
    if not isinstance(raw_qs, list) or not raw_qs:
        v.errors.append("questions: must be a non-empty list")
        raw_qs = []
    model = kind_ratio is not None
    v.questions = [
        parse_question(q, f"questions[{i}]", languages, v.errors, require_kind=model)
        for i, q in enumerate(raw_qs)
    ]
    req_ids = {r.id for r in v.requirements if r.id}
    for e in check_questions(v.questions, [], req_ids):  # languages already checked in parsing
        if e not in v.errors:
            v.errors.append(e)
    if kind_ratio is not None and v.questions and not any("question kind" in e for e in v.errors):
        v.errors.extend(kind_mix_errors(v.questions, kind_ratio))
    ids = [q.id for q in v.questions if q.id]
    plan_errors: list[str] = []
    raw_plan = obj.get("plan")
    if model:  # W4b carry-over: a MODEL draft's question left out of every section is placed
        raw_plan, v.placed = place_unplaced_questions(raw_plan, v.questions)
    v.plan, v.rescaled = _parse_plan(
        raw_plan,
        list(dict.fromkeys(ids)),
        any(q.assesses_language for q in v.questions),
        target_minutes,
        plan_errors,
        require_all_sections,
    )
    v.errors.extend(plan_errors)
    return v


# ── validator reasons in plain words (#2043) ────────────────────────────────────────────────
# The machine form (``questions[0] (q2): no wording in session language 'en'``) stays in the API
# (``errors``) and the logs — the editor uses it to place each reason next to its field. The
# recruiter reads ``plain_reason`` of it there. Deterministic; an unknown reason passes through.

_REASON_HEAD = re.compile(
    r"^(?P<kind>requirements|questions|plan\.sections)\[(?P<i>\d+)\]"
    r"(?: \((?P<id>[^)]*)\))?(?P<sub>\.[a-z_]+)?: (?P<detail>.*)$",
    re.S,
)


def _wording_in(code: str) -> str:
    name = LANGUAGE_NAMES.get(code)
    if name is None:
        return f"a wording in “{code}”"
    return f"{'an' if name[0] in 'AEIOU' else 'a'} {name} wording"


def _numbered(noun: str, ident: str, prefix: str) -> str:
    m = re.fullmatch(rf"{prefix}(\d+)", ident)
    return f"{noun} {m.group(1)}" if m else f"{noun} {ident}"


def _subject(kind: str, index: int, ident: str, lang: str = "en") -> str:
    if lang == "pl":
        if kind == "requirements":
            return _numbered("Wymaganie", ident, "r") if ident else f"Wymaganie nr {index + 1}"
        if kind == "questions":
            return _numbered("Pytanie", ident, "q") if ident else f"Pytanie nr {index + 1}"
        return (
            f"Sekcja „{ui_i18n.section_name(ident, 'pl')}”"
            if ident
            else f"Sekcja planu nr {index + 1}"
        )
    if kind == "requirements":
        return _numbered("Requirement", ident, "r") if ident else f"Requirement #{index + 1}"
    if kind == "questions":
        return _numbered("Question", ident, "q") if ident else f"Question #{index + 1}"
    return f"The “{ident}” section" if ident else f"Plan section #{index + 1}"


def _plain_item_pl(subject: str, sub: str, detail: str) -> str | None:
    """Polish twin of ``_plain_item`` (#2062). "<subject>: …" keeps clear of gender agreement."""
    sections = ", ".join(ui_i18n.section_name(s, "pl") for s in PLAN_SECTIONS)
    if m := re.fullmatch(r"no wording in session language '([^']*)'", detail):
        return f"{subject}: brakuje sformułowania {ui_i18n.adverb_pl(m.group(1))}."
    if detail.startswith("text must be an object mapping"):
        return f"{subject}: potrzebne jest sformułowanie w każdym języku rozmowy."
    if m := re.fullmatch(r"duplicate (question|requirement) id '([^']*)'", detail):
        what = "pytania" if m.group(1) == "question" else "wymagania"
        return f"Dwa {what} mają ten sam identyfikator {m.group(2)} — nadaj każdemu własny."
    if m := re.fullmatch(r"requirement id '([^']*)' does not resolve", detail):
        return f"{subject}: powiązanie z wymaganiem {m.group(1)}, którego nie ma na liście."
    if m := re.fullmatch(r"question id '([^']*)' does not resolve", detail):
        return f"{subject}: na liście jest pytanie {m.group(1)}, które nie istnieje."
    if m := re.fullmatch(r"name '([^']*)' is not one of .*", detail, re.S):
        return f"{subject}: nieznana nazwa „{m.group(1)}” — użyj jednej z: {sections}."
    if m := re.fullmatch(r"duplicate section '([^']*)'", detail):
        name = ui_i18n.section_name(m.group(1), "pl")
        return f"Sekcja „{name}” występuje dwa razy — zostaw jedną."
    if m := re.fullmatch(r"ask_language '([^']*)' is not a session language", detail):
        return (
            f"{subject}: ma być zadane {ui_i18n.adverb_pl(m.group(1))}, a to nie jest język "
            "rozmowy."
        )
    if detail.startswith("question kind is missing"):
        return f"{subject}: wybierz rodzaj pytania — {_kinds_or('pl')}."
    if m := re.fullmatch(r"question kind (.*) is not one of .*", detail, re.S):
        return f"{subject}: nieznany rodzaj {m.group(1)} — wybierz: {_kinds_or('pl')}."
    fixed = {
        "ask_language must be a language code": (
            f"{subject}: „język pytania” musi być jednym z języków rozmowy."
        ),
        "id must be a non-empty string": f"{subject}: brakuje identyfikatora.",
        "intent must be a string": f"{subject}: cel musi być zwykłym tekstem.",
        "assesses_language must be true or false": (
            f"{subject}: „sprawdza język” musi być zaznaczone albo nie."
        ),
        "text must be a non-empty string": f"{subject}: brakuje treści.",
        "must be an object": f"{subject}: nie da się odczytać — usuń i dodaj ponownie.",
    }
    if detail in fixed:
        return fixed[detail]
    if detail.startswith("kind must be"):
        return f"{subject}: wybierz „obowiązkowe” albo „mile widziane”."
    if detail.startswith("weight must be"):
        return f"{subject}: waga musi być liczbą większą od 0 i nie większą niż {MAX_WEIGHT:g}."
    if detail.startswith("minutes must be"):
        return f"{subject}: podaj liczbę minut większą od 0."
    if detail == "must be a list of strings":
        what = {
            ".expected_signals": "oczekiwanych sygnałów",
            ".requirement_ids": "powiązań z wymaganiami",
            ".question_ids": "listy pytań",
        }.get(sub, "listy")
        return f"{subject}: nie da się odczytać {what} — jeden element w wierszu."
    return None


def _plain_item(subject: str, sub: str, detail: str) -> str | None:
    if m := re.fullmatch(r"no wording in session language '([^']*)'", detail):
        return f"{subject} needs {_wording_in(m.group(1))}."
    if detail.startswith("text must be an object mapping"):
        return f"{subject} needs a wording in each interview language."
    if m := re.fullmatch(r"duplicate (question|requirement) id '([^']*)'", detail):
        return f"Two {m.group(1)}s use the id {m.group(2)} — give each its own."
    if m := re.fullmatch(r"requirement id '([^']*)' does not resolve", detail):
        return f"{subject} is linked to requirement {m.group(1)}, which is not in the list."
    if m := re.fullmatch(r"question id '([^']*)' does not resolve", detail):
        return f"{subject} lists question {m.group(1)}, which does not exist."
    if m := re.fullmatch(r"name '([^']*)' is not one of .*", detail, re.S):
        return f"{subject} has an unknown name “{m.group(1)}” — use one of: " + (
            ", ".join(PLAN_SECTIONS) + "."
        )
    if m := re.fullmatch(r"duplicate section '([^']*)'", detail):
        return f"The “{m.group(1)}” section appears twice — keep one."
    if m := re.fullmatch(r"ask_language '([^']*)' is not a session language", detail):
        name = LANGUAGE_NAMES.get(m.group(1), f"“{m.group(1)}”")
        return f"{subject} is set to be asked in {name}, which is not an interview language."
    if detail.startswith("question kind is missing"):
        return f"{subject} needs a type: {_kinds_or('en')}."
    if m := re.fullmatch(r"question kind (.*) is not one of .*", detail, re.S):
        return f"{subject} has an unknown type {m.group(1)} — use {_kinds_or('en')}."
    fixed = {
        "ask_language must be a language code": (
            f"{subject}: “ask in” must be one of the interview languages."
        ),
        "id must be a non-empty string": f"{subject} needs an id.",
        "intent must be a string": f"{subject}: the intent must be plain text.",
        "assesses_language must be true or false": (
            f"{subject}: “assesses language” must be ticked or not."
        ),
        "text must be a non-empty string": f"{subject} needs its text.",
        "must be an object": f"{subject} could not be read — remove it and add it again.",
    }
    if detail in fixed:
        return fixed[detail]
    if detail.startswith("kind must be"):
        return f"{subject}: choose “must” or “nice to have”."
    if detail.startswith("weight must be"):
        return f"{subject}: the weight must be a number above 0 and at most {MAX_WEIGHT:g}."
    if detail.startswith("minutes must be"):
        return f"{subject} needs a number of minutes above 0."
    if detail == "must be a list of strings":
        what = {
            ".expected_signals": "its expected signals",
            ".requirement_ids": "its requirement links",
            ".question_ids": "its list of questions",
        }.get(sub, "a list")
        return f"{subject}: {what} could not be read — one item per line."
    return None


def _kind_label(kind: str, lang: str) -> str:
    """A question type's name in the interface language (the catalogue's ``qkind.*``), lower case."""
    return ui_i18n.text(f"qkind.{kind}", lang).lower()


def _kinds_or(lang: str) -> str:
    names = [_kind_label(k, lang) for k in QUESTION_KINDS]
    return ", ".join(names[:-1]) + (" albo " if lang == "pl" else " or ") + names[-1]


_KIND_MIX = re.compile(
    r"questions: kind counts (?P<got>.+) are not within ±(?P<tol>\d+) of the requested (?P<want>.+)"
)


def _kind_counts_plain(listed: str, lang: str) -> str:
    """``experience 5, technical 1`` with each type named in ``lang``."""
    out = []
    for part in listed.split(", "):
        kind, _, n = part.rpartition(" ")
        out.append(f"{_kind_label(kind, lang) if kind in QUESTION_KINDS else kind} {n}")
    return ", ".join(out)


def _kind_mix_plain(m: re.Match[str], lang: str) -> str:
    got, want = _kind_counts_plain(m["got"], lang), _kind_counts_plain(m["want"], lang)
    if lang == "pl":
        return (
            f"Rodzaje pytań nie pasują do zadanych proporcji: w szkicu {got}; proporcje dają "
            f"{want} (każdy rodzaj może różnić się o {m['tol']})."
        )
    return (
        f"The question types do not follow the requested mix: the draft has {got}; the mix asks "
        f"for {want} (each type may be off by {m['tol']})."
    )


def _plain_reason_pl(reason: str) -> str:
    """Polish twin of ``plain_reason`` (#2062, D14 note 11-25); unknown → machine form."""
    text = reason.strip()
    if m := _REASON_HEAD.match(text):
        subject = _subject(m["kind"], int(m["i"]), (m["id"] or "").strip(), "pl")
        plain = _plain_item_pl(subject, m["sub"] or "", m["detail"].strip())
        return plain if plain is not None else reason
    if m := _KIND_MIX.fullmatch(text):
        return _kind_mix_plain(m, "pl")
    if m := re.fullmatch(
        r"plan: missing section '([^']*)'( \(a question assesses language\))?", text
    ):
        why = ", bo jedno z pytań sprawdza język" if m.group(2) else ""
        return f"Plan potrzebuje sekcji „{ui_i18n.section_name(m.group(1), 'pl')}”{why}."
    if m := re.fullmatch(
        r"plan: question '([^']*)' must appear in exactly one section, found (\d+)", text
    ):
        q = _numbered("Pytanie", m.group(1), "q")
        n = int(m.group(2))
        return (
            f"{q} nie jest w żadnej sekcji planu — przenieś je do jednej."
            if n == 0
            else f"{q} jest w {n} sekcjach planu — zostaw je w jednej."
        )
    if m := re.fullmatch(r"plan: (\d+) sections cannot fit in (\d+) minute\(s\)", text):
        n, mins = int(m.group(1)), int(m.group(2))
        sections = ui_i18n.plural_pl(n, "sekcja", "sekcje", "sekcji")
        verb = ui_i18n.plural_pl(n, "nie zmieści się", "nie zmieszczą się", "nie zmieści się")
        where = "minucie" if mins == 1 else "minutach"
        return (
            f"{n} {sections} {verb} w {mins} {where} — zwiększ docelową liczbę minut albo usuń "
            "sekcję."
        )
    whole = {
        "requirements: must be a non-empty list": "Dodaj co najmniej jedno wymaganie.",
        "questions: must be a non-empty list": "Dodaj co najmniej jedno pytanie.",
        "plan: must be an object with a 'sections' list": "Nie da się odczytać planu.",
        "plan.sections: must not be empty": "Plan potrzebuje co najmniej jednej sekcji.",
        "no questions to accept": "Nie ma pytań do przyjęcia.",
    }
    if text in whole:
        return whole[text]
    if text.startswith("the reply is not a JSON object"):
        return "Nie da się odczytać szkicu."
    return reason


def plain_reason(reason: str, lang: str = "en") -> str:
    """One validator reason as a sentence for the recruiter, in the interface language
    (``en`` / ``pl``, #2062).

    ``questions[0] (q2): no wording in session language 'en'`` → ``Question 2 needs an English
    wording.``. A reason this does not recognise is returned unchanged."""
    if lang == "pl":
        return _plain_reason_pl(reason)
    text = reason.strip()
    if m := _REASON_HEAD.match(text):
        subject = _subject(m["kind"], int(m["i"]), (m["id"] or "").strip())
        plain = _plain_item(subject, m["sub"] or "", m["detail"].strip())
        return plain if plain is not None else reason
    if m := _KIND_MIX.fullmatch(text):
        return _kind_mix_plain(m, "en")
    if m := re.fullmatch(
        r"plan: missing section '([^']*)'( \(a question assesses language\))?", text
    ):
        why = " because a question assesses language" if m.group(2) else ""
        return f"The plan needs a “{m.group(1)}” section{why}."
    if m := re.fullmatch(
        r"plan: question '([^']*)' must appear in exactly one section, found (\d+)", text
    ):
        q = _numbered("Question", m.group(1), "q")
        n = int(m.group(2))
        return (
            f"{q} is in no plan section — move it into one."
            if n == 0
            else f"{q} is in {n} plan sections — keep it in one."
        )
    if m := re.fullmatch(r"plan: (\d+) sections cannot fit in (\d+) minute\(s\)", text):
        return (
            f"{m.group(1)} sections do not fit in {m.group(2)} minutes — raise the target "
            "minutes or remove a section."
        )
    whole = {
        "requirements: must be a non-empty list": "Add at least one requirement.",
        "questions: must be a non-empty list": "Add at least one question.",
        "plan: must be an object with a 'sections' list": "The plan could not be read.",
        "plan.sections: must not be empty": "The plan needs at least one section.",
        "no questions to accept": "There are no questions to accept.",
    }
    if text in whole:
        return whole[text]
    if text.startswith("the reply is not a JSON object"):
        return "The draft could not be read."
    return reason


def plain_reasons(reasons: list[str], lang: str = "en") -> list[str]:
    """``plain_reason`` of each, same order (index i explains ``reasons[i]``)."""
    return [plain_reason(r, lang) for r in reasons]


# ── deterministic post-parse fixes and recruiter warnings (#2042) ───────────────────────────


def unprobed_must_requirements(
    requirements: list[Requirement], questions: list[Question]
) -> list[str]:
    """Ids of 'must' requirements that no question lists in ``requirement_ids``."""
    linked = {rid for q in questions for rid in q.requirement_ids}
    return [r.id for r in requirements if r.kind is RequirementKind.MUST and r.id not in linked]


def _fitting_section(
    question: Question, questions: list[Question], others: list[PlanSection]
) -> PlanSection:
    """Where a non-language question leaving "language check" goes: the section of the first
    other question that shares a requirement id with it; else "technical"; else "experience";
    else the first remaining section."""
    where = {qid: s for s in others for qid in s.question_ids}
    wanted = set(question.requirement_ids)
    for other in questions:
        if other.id != question.id and other.id in where and wanted & set(other.requirement_ids):
            return where[other.id]
    by_name = {s.name: s for s in others}
    return by_name.get("technical") or by_name.get("experience") or others[0]


def enforce_language_check(questions: list[Question], plan: InterviewPlan) -> list[str]:
    """MODEL drafts only (like ``rescale_minutes``, no model call): "language check" holds only
    questions with ``assesses_language``. Each other question there moves to
    ``_fitting_section``; the minutes move with them (the section's share per moved question;
    the whole section when it is left empty and no question assesses language — then it is
    removed), so the plan still sums to its target and every section keeps ≥ 1 minute. Mutates
    ``plan``; returns the moves as ``"q8: language check → technical"``."""
    lc = next((s for s in plan.sections if s.name == LANGUAGE_CHECK), None)
    others = [s for s in plan.sections if s is not lc]
    if lc is None or not others:
        return []
    by_id = {q.id: q for q in questions}
    stray = [qid for qid in lc.question_ids if qid in by_id and not by_id[qid].assesses_language]
    if not stray:
        return []
    n_before = len(lc.question_ids)
    receivers: list[PlanSection] = []
    moves: list[str] = []
    for qid in stray:
        target = _fitting_section(by_id[qid], questions, others)
        lc.question_ids.remove(qid)
        target.question_ids.append(qid)
        receivers.append(target)
        moves.append(f"{qid}: {LANGUAGE_CHECK} → {target.name}")
    if not lc.question_ids and not any(q.assesses_language for q in questions):
        give = lc.minutes
        plan.sections.remove(lc)
    else:
        give = min(lc.minutes - 1, lc.minutes * len(stray) // n_before)
        lc.minutes -= give
    share, extra = divmod(give, len(receivers))
    for i, section in enumerate(receivers):
        section.minutes += share + (1 if i < extra else 0)
    logger.info("moved non-language question(s) out of %r: %s", LANGUAGE_CHECK, moves)
    return moves


_NICE_HEADING = re.compile(
    r"nice[\s-]*to[\s-]*have|mile\s+widziane|atut|\bplus\b|\bbonus\b", re.IGNORECASE
)
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+(.*\S)")
_BULLET = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+(.*\S)")


def offer_nice_lines(offer: str) -> list[str]:
    """The bullet lines listed under a nice-to-have heading of the offer ("Nice to have",
    "Mile widziane", "… atut", "plus", "bonus"; a markdown heading or a short line ending in
    ':'). A heading that does not match ends the list. Deterministic, no model."""
    out: list[str] = []
    in_nice = False
    for line in offer.splitlines():
        heading = _MD_HEADING.match(line)
        text = heading.group(1) if heading else None
        if text is None and not _BULLET.match(line) and line.strip().endswith(":"):
            text = line.strip() if len(line.strip()) <= 60 else None
        if text is not None:
            in_nice = bool(_NICE_HEADING.search(text))
            continue
        bullet = _BULLET.match(line)
        if in_nice and bullet:
            out.append(bullet.group(1).strip())
    return out


def _covers(requirement: Requirement, line: str) -> bool:
    """Does this requirement quote (part of) the offer line, or the line sit inside its quote?"""
    quote = requirement.source_quote
    return quote_in_text(quote, normalise_text(line)) or quote_in_text(line, normalise_text(quote))


def unquoted_nice_lines(requirements: list[Requirement], offer: str) -> list[str]:
    """Offer nice-to-have lines no requirement's ``source_quote`` covers."""
    return [ln for ln in offer_nice_lines(offer) if not any(_covers(r, ln) for r in requirements)]


def add_missing_nice_requirements(requirements: list[Requirement], offer: str) -> list[str]:
    """MODEL drafts only (no model call): every offer nice-to-have line no requirement quotes
    becomes a 'nice' requirement (next free ``r<n>`` id, weight 1, text = source_quote = the
    line, grounded by the usual check). Mutates ``requirements``; returns the added ids."""
    offer_norm = normalise_text(offer)
    taken = {r.id for r in requirements}
    added: list[str] = []
    for line in unquoted_nice_lines(requirements, offer):
        rid = _next_id("r", taken)
        taken.add(rid)
        requirements.append(
            Requirement(
                id=rid,
                text=line,
                kind=RequirementKind.NICE,
                weight=1.0,
                source_quote=line,
                grounded=quote_in_text(line, offer_norm),
            )
        )
        added.append(rid)
    if added:
        logger.info("added nice-to-have requirement(s) from the offer: %s", added)
    return added


# ── Polish wording: the term list (W4b #2374, data in ``pl_terms.json``) ───────────────────


@dataclass(frozen=True)
class PlTerm:
    """One term-list entry: ``avoid`` (what the prompt names), ``pattern`` (case-insensitive,
    matched at a word start in a Polish wording), ``use`` (the usual Polish term)."""

    avoid: str
    use: str
    pattern: re.Pattern[str]


def load_pl_terms(path: Path | None = None) -> tuple[PlTerm, ...]:
    """The term list (``PL_TERMS_FILE``; ``path`` for tests). A missing or broken file logs a
    WARNING and gives an empty list — the draft still works, just without the list."""
    path = Path(path) if path is not None else PL_TERMS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        out = tuple(
            PlTerm(
                avoid=str(t["avoid"]).strip(),
                use=str(t["use"]).strip(),
                pattern=re.compile(rf"(?<!\w)(?:{t['pattern']})", re.IGNORECASE),
            )
            for t in data["terms"]
        )
    except (OSError, ValueError, KeyError, TypeError, re.error) as e:
        logger.warning("Polish term list %s not read (%s): drafting without it", path, e)
        return ()
    return out


@lru_cache(maxsize=1)
def pl_terms() -> tuple[PlTerm, ...]:
    """The packaged term list, read once per process."""
    return load_pl_terms()


def pl_term_hits(text: str, terms: tuple[PlTerm, ...] | None = None) -> list[tuple[str, PlTerm]]:
    """``(word found, entry)`` for every term-list hit in one Polish wording (deterministic)."""
    out: list[tuple[str, PlTerm]] = []
    for term in pl_terms() if terms is None else terms:
        for m in term.pattern.finditer(text or ""):
            out.append((m.group(0), term))
    return out


# W4b: forms the register rule forbids, found by code (never rewritten in code): they are listed
# for the review pass and, when still there, for the recruiter. Kept apart from the eval rubric's
# own patterns (scripts/eval_prep.py) so the scorer does not grade the code with itself.
_PL_LETTER = "a-ząćęłńóśźż"
_PL_INFORMAL = re.compile(
    r"(?<!\w)(?:opowiedz|opisz|wyjaśnij|wytłumacz|podaj|przedstaw|wymień|powiedz|omów|porównaj"
    r"|pokaż|przybliż|zdefiniuj|daj|podziel|wskaż|określ|uzasadnij|zaproponuj|wyobraź"
    r"|\w+(?:łeś|łaś|łbyś|łabyś)|jesteś|ty|ciebie|tobie|tobą|cię|tw(?:ój|oj\w*|ym|ych|e|ej))(?!\w)",
    re.IGNORECASE,
)
_PL_FORMAL = re.compile(r"(?<!\w)(?:Pan(?:a|u|em|ie|i|ią)?|Państw\w*)(?!\w)")
_PL_SLASH = re.compile(
    rf"(?<!\w)\w*[{_PL_LETTER}](?:/[{_PL_LETTER}]\w*|\([{_PL_LETTER}]{{1,4}}\))(?!\w)"
)
_PL_GENDERED = re.compile(
    r"(?<!\w)(?:\w+(?:łeś|łaś|łbyś|łabyś)|\w+ł(?:a)?(?:by)?\s+(?:Pan|Pani)(?:/Pani)?"
    r"|(?:Pan|Pani)(?:/Pani)?\s+(?:\w+\s+)?\w+ł(?:a)?(?:by)?)(?!\w)"
)


# nouns ending like a past l-form ("Jaki był Pana/Pani udział") — never a gendered verb
PL_L_NOUNS = frozenset(
    {
        "udział",
        "dział",
        "rozdział",
        "zespół",
        "materiał",
        "kanał",
        "sygnał",
        "artykuł",
        "potencjał",
        "pomysł",
        "przemysł",
        "zmysł",
        "kapitał",
        "interwał",
        "ideał",
    }
)


def _is_gender_slash(word: str) -> bool:
    """``opisał/a``, ``zrobił(a)``, ``kolegą/koleżanką`` — a short ending, or two words sharing
    a stem; never ``i/lub``, ``frontend/backend``, ``CI/CD``."""
    if "(" in word:
        return True
    left, _, right = word.partition("/")
    if len(right) <= 4:
        return word not in ("i/lub", "lub/i")
    return len(os.path.commonprefix([left.casefold(), right.casefold()])) >= 3


def pl_form_problems(text: str, register: str = DEFAULT_PL_REGISTER) -> list[tuple[str, str]]:
    """``(words, problem)`` in one Polish wording: ``informal`` (a 'ty' form under the formal
    register), ``formal`` (Pan/Pani under the informal one), ``slash`` (a gender split written
    out) and ``gendered`` (a gendered past form about the candidate). Deterministic."""
    out: list[tuple[str, str]] = []
    if register == "informal":
        out += [(m.group(0), "formal") for m in _PL_FORMAL.finditer(text or "")]
    else:
        out += [(m.group(0), "informal") for m in _PL_INFORMAL.finditer(text or "")]
    out += [
        (m.group(0), "slash")
        for m in _PL_SLASH.finditer(text or "")
        if _is_gender_slash(m.group(0))
    ]
    out += [
        (m.group(0), "gendered")
        for m in _PL_GENDERED.finditer(text or "")
        if not PL_L_NOUNS & set(re.findall(r"\w+", m.group(0).casefold()))
    ]
    return out


PL_PROBLEM_NAMES = {
    "informal": "the informal 'ty' form",
    "formal": "Pan/Pani in the informal register",
    "slash": "a slash form",
    "gendered": "a gendered past form",
}


def pl_form_warnings(questions: list[Question], register: str) -> list[str]:
    """W4b: one draft note listing the register / gender problems left in the Polish wordings
    (``q7 'Opisz' (the informal 'ty' form)``) — after the review pass, or with it off."""
    found = [
        f"{q.id} '{words}' ({PL_PROBLEM_NAMES[problem]})"
        for q in questions
        for words, problem in pl_form_problems(q.text.get("pl", ""), register)
    ]
    if not found:
        return []
    return [f"Polish wording to check: {'; '.join(found)} — edit the Polish wording"]


def pl_term_warnings(
    questions: list[Question], terms: tuple[PlTerm, ...] | None = None
) -> list[str]:
    """W4b: one draft warning listing the term-list hits left in the Polish wordings (``q3
    'tickety' → zgłoszenie (system zgłoszeń)``). Code never rewrites the text: the recruiter
    edits it (or the review pass already did)."""
    found = [
        f"{q.id} '{word}' → {term.use}"
        for q in questions
        for word, term in pl_term_hits(q.text.get("pl", ""), terms)
    ]
    if not found:
        return []
    return [f"Polish wording with a term to replace: {'; '.join(found)} — edit the Polish wording"]


def _mentions(term: str, text_norm: str) -> bool:
    t = normalise_text(term).strip(_QUOTE_EDGES)
    return bool(t) and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text_norm) is not None


def link_unlinked_questions(
    questions: list[Question], requirements: list[Requirement]
) -> list[str]:
    """MODEL drafts only (no model call): a question with no ``requirement_ids`` is linked when
    its wordings/intent name exactly ONE requirement (its full ``source_quote`` or ``text``, as
    whole words). Ambiguous or no match → left alone (``draft_warnings`` lists it). Returns the
    links made as ``"q6 → r2"``."""
    links: list[str] = []
    for q in questions:
        if q.requirement_ids:
            continue
        text = normalise_text(" ".join([*q.text.values(), q.intent]))
        hits = [
            r.id
            for r in requirements
            if r.id and (_mentions(r.source_quote, text) or _mentions(r.text, text))
        ]
        if len(hits) == 1:
            q.requirement_ids = hits
            links.append(f"{q.id} → {hits[0]}")
    return links


def draft_warnings(
    requirements: list[Requirement],
    questions: list[Question],
    plan: InterviewPlan | None,
    offer: str | None = None,
) -> list[str]:
    """Warnings for the recruiter — never errors, so a draft the recruiter arranged on purpose is
    still accepted: questions in "language check" that do not assess language, 'must'
    requirements no question probes, questions linked to no requirement and (with ``offer``)
    offer nice-to-have lines no requirement quotes (no extra model call), and (W4b) term-list
    hits left in the Polish wordings. #2048: plain words — what is wrong, the ids, then (after
    " — ") what the recruiter can do about it."""
    out: list[str] = []
    by_id = {q.id: q for q in questions}
    for s in plan.sections if plan else []:
        if s.name == LANGUAGE_CHECK:
            stray = [i for i in s.question_ids if i in by_id and not by_id[i].assesses_language]
            if stray:
                out.append(
                    f"In '{LANGUAGE_CHECK}' but not assessing language: {', '.join(stray)} — "
                    "move them to another section, or mark them as assessing language"
                )
    unprobed = unprobed_must_requirements(requirements, questions)
    if unprobed:
        out.append(
            f"Must requirements that no question checks: {', '.join(unprobed)} — tick them under "
            "'Requirements it probes' on a question, or add a question for them"
        )
    unlinked = [q.id for q in questions if not q.requirement_ids]
    if unlinked:
        out.append(
            f"Questions linked to no requirement: {', '.join(unlinked)} — tick what each one "
            "checks under 'Requirements it probes', or remove a question you do not need"
        )
    if offer is not None:
        missing = unquoted_nice_lines(requirements, offer)
        if missing:
            out.append(
                f"Nice-to-have lines in the offer no requirement covers: {'; '.join(missing)} — "
                "add a 'nice to have' requirement for each one you want checked"
            )
    out += pl_term_warnings(questions)  # W4b: term-list hits left in the Polish wordings
    return out


def validate_cv_questions(
    obj: object,
    *,
    languages: list[str],
    requirement_ids: set[str],
    cv: str,
    taken: set[str],
    n: int,
) -> PrepValidation:
    """Validator for a CV-tailoring reply. Ids are assigned in code (``cv1``, ``cv2`` … skipping
    ids the bundle already uses); every question is marked ``cv_tailored``; at most ``n`` kept; a
    ``cv_quote`` not found in the CV is flagged (question id in ``ungrounded``), not an error."""
    v = PrepValidation()
    if not isinstance(obj, dict) or not isinstance(obj.get("questions"), list):
        v.errors.append("the reply is not a JSON object with a 'questions' list")
        return v
    raw = obj["questions"][:n]
    if not raw:
        v.errors.append("questions: must be a non-empty list")
        return v
    cv_norm = normalise_text(cv)
    used = set(taken)
    for i, q in enumerate(raw):
        parsed = parse_question(
            {**q, "id": "_"} if isinstance(q, dict) else q, f"questions[{i}]", languages, v.errors
        )
        n_id = 1
        while f"cv{n_id}" in used:
            n_id += 1
        parsed.id = f"cv{n_id}"
        used.add(parsed.id)
        parsed.cv_tailored = True
        quote = q.get("cv_quote", "") if isinstance(q, dict) else ""
        quote = quote.strip() if isinstance(quote, str) else ""
        v.cv_quotes[parsed.id] = quote
        if not quote_in_text(quote, cv_norm):
            v.ungrounded.append(parsed.id)
        v.questions.append(parsed)
    for e in check_questions(v.questions, [], requirement_ids, frozenset(taken)):
        if e not in v.errors:
            v.errors.append(e)
    return v


# ── prompts ─────────────────────────────────────────────────────────────────────────────────


def _lang_list(languages: list[str]) -> str:
    return ", ".join(f"{code} ({LANGUAGE_NAMES.get(code, code)})" for code in languages)


def _text_shape(languages: list[str]) -> str:
    return "{" + ", ".join(f'"{code}": "..."' for code in languages) + "}"


def polish_rule(register: str = DEFAULT_PL_REGISTER) -> str:
    """W4b (#2374): the Polish-wording rule of the job, CV and review prompts, by register.
    ``formal`` (the default, user decision 12-01) = Pan/Pani; ``informal`` = ty. Both prefer
    gender-neutral forms and forbid slash forms (F3)."""
    neutral = (
        "The candidate's gender is unknown: never a past-tense verb about the candidate (it shows "
        "a gender); for past experience use impersonal forms ('Proszę opowiedzieć o sytuacji, w "
        "której trzeba było…', 'Co udało się osiągnąć…', 'Jak wyglądało…') or a noun phrase. "
        "Never a slash or bracket form: not 'opisał/a', 'zrobił(a)', 'kolegą/koleżanką' (write "
        "'osobą z zespołu'). "
    )
    if register == "informal":
        return (
            "Polish wording: natural spoken Polish, addressing the candidate as 'ty' (Opowiedz…, "
            "Opisz…, Jak podchodzisz…), never 'Pan/Pani' and never the plural 'wy'. "
            + neutral.replace("(it shows", "('musiałeś', 'zrobiłaś' — it shows")
        )
    return (
        "Polish wording: natural spoken Polish in the FORMAL register a Polish recruiter uses "
        "aloud: 'Proszę opowiedzieć…', 'Proszę opisać…', 'Proszę wyjaśnić…', 'Na czym polega…', "
        "or 'Pan/Pani' with a PRESENT-tense verb only ('Jak Pan/Pani ocenia…'). Never the "
        "informal 'ty' (no 'Opowiedz', 'Opisz', 'Wyjaśnij', '-łeś/-łaś', 'twój') and never the "
        "plural 'wy'. "
        + neutral.replace("(it shows", "('pracował Pan', 'Pan/Pani musiał' — it shows")
    )


def polish_terms_rule(terms: tuple[PlTerm, ...] | None = None) -> str:
    """W4b: the term list as one prompt line ("" when the list is empty)."""
    listed = "; ".join(f"{t.avoid} → {t.use}" for t in (pl_terms() if terms is None else terms))
    if not listed:
        return ""
    return f"Polish terms: never these calques, write the Polish term instead: {listed}. "


def _kind_mix_text(counts: dict[str, int]) -> str:
    """``draft exactly 3 experience, 2 technical, 2 knowledge and 1 behavioural question(s)``
    (+ the types the mix leaves out) — the prompt's count line (#2373)."""
    parts = [f"{counts[k]} {k}" for k in QUESTION_KINDS if counts.get(k)]
    zero = [k for k in QUESTION_KINDS if not counts.get(k)]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    total = sum(counts.get(k, 0) for k in QUESTION_KINDS)
    out = f"draft exactly {listed} question{'s' if total != 1 else ''}"
    if zero:
        out += f" (no {' or '.join(zero)} question)"
    return out


def build_prep_prompt(
    title: str,
    offer: str,
    languages: list[str],
    target_minutes: int,
    n_questions: int,
    assess_language: str | None = None,
    max_doc_chars: int = MAX_DOC_CHARS,
    counts: dict[str, int] | None = None,
    register: str = DEFAULT_PL_REGISTER,
) -> str:
    """The job-prep prompt. ``counts`` (#2373) = the question count per type the draft must have
    (``kind_counts``; default: ``DEFAULT_KIND_RATIO`` over ``n_questions``). ``register`` (W4b)
    = the Polish register (``polish_rule``), used only when Polish is a session language."""
    text = _text_shape(languages)
    counts = counts if counts is not None else kind_counts(DEFAULT_KIND_RATIO, n_questions)
    shape = (
        "{\n"
        '  "requirements": [{"id": "r1", "text": "...", "kind": "must", "weight": 2, '
        '"source_quote": "exact words copied from the offer"}],\n'
        f'  "questions": [{{"id": "q1", "kind": "...", "text": {text}, "intent": "...", '
        '"expected_signals": ["...", "..."], "requirement_ids": ["r1"], '
        '"assesses_language": false}],\n'
        f'  "plan": {{"target_minutes": {target_minutes}, "sections": ['
        '{"name": "intro", "minutes": 5, "question_ids": []}, ...]}\n'
        "}"
    )
    if assess_language:
        sections = ", ".join(PLAN_SECTIONS)
        lang_rule = (
            f"The role needs {LANGUAGE_NAMES.get(assess_language, assess_language)}: include at "
            "least one question with assesses_language=true. 'language check' holds ONLY the "
            "questions with assesses_language=true."
        )
    else:
        sections = ", ".join(s for s in PLAN_SECTIONS if s != LANGUAGE_CHECK)
        lang_rule = "No language is assessed in this interview: assesses_language=false everywhere."
    # W4b (#2374): register-driven (was: always 'ty'), + the term list
    polish = polish_rule(register) + polish_terms_rule() if "pl" in languages else ""
    return (
        f"Job title: {title}\n"
        f"Session languages: {_lang_list(languages)}\n"
        f"Interview length: {target_minutes} minutes. Draft exactly {n_questions} questions.\n\n"
        f"Job offer documents:\n<<<\n{_cap(offer, max_doc_chars, 'offer text')}\n>>>\n\n"
        f"Return JSON with exactly this shape:\n{shape}\n\n"
        "Rules:\n"
        "1. requirements: what the offer asks of a candidate, ids r1, r2, ... kind is 'must' "
        "(required) or 'nice' (nice to have); weight is a number from 0.5 to 3 (3 = most "
        "important); source_quote is a short phrase copied character for character from the "
        "offer text above that states the requirement.\n"
        f"2. questions: ids q1, q2, ... text has a non-empty wording in EVERY session language "
        f"({', '.join(languages)}), same meaning in each. {polish}kind is the question type, one "
        f"of {_KIND_LIST}: {_kind_mix_text(counts)}. Per kind: experience = the candidate's "
        "PAST experience (e.g. 'Tell me about a time you…', 'Opowiedz o sytuacji, gdy…'), never "
        "a hypothetical ('How would you…'); technical = how a tool or technology the offer "
        "names works or is used, and may ask 'Explain how…', 'Walk me through…' or 'What is the "
        "difference between…'; knowledge = a concept, method or standard the role needs, in the "
        "same 'Explain how… / Walk me through… / What is the difference between…' forms; "
        "behavioural = character and teamwork (working with others, disagreement, feedback, "
        "ownership). Open questions only, every kind: never start with a yes/no opener "
        "('Do you', 'Have you', 'Czy'). Specific to THIS offer, no two alike. Every 'must' "
        "requirement is probed by at least one question. intent = what the question finds "
        "out; expected_signals = 2-3 short things a strong answer mentions; requirement_ids = "
        "only the ids of requirements this question directly asks about; assesses_language = "
        "true only for a question asked to hear the candidate use a required language.\n"
        f"3. plan.sections, in this order: {sections}. {lang_rule} Every question id "
        f"(q1 to q{n_questions}) appears in exactly one section's question_ids. minutes are "
        f"positive whole numbers that add up to {target_minutes}.\n"
        "4. Keep every string short. No scores, ranks or verdicts about any candidate.\n"
    )


def build_cv_prompt(
    cv: str,
    requirements: list[Requirement],
    existing: list[Question],
    languages: list[str],
    n: int,
    max_doc_chars: int = MAX_DOC_CHARS,
    register: str = DEFAULT_PL_REGISTER,
) -> str:
    """The CV-tailoring prompt; ``register`` (W4b) as in ``build_prep_prompt``."""
    text = _text_shape(languages)
    polish = polish_rule(register) + polish_terms_rule() if "pl" in languages else ""
    reqs = "\n".join(f"- {r.id} [{r.kind.value}] {r.text}" for r in requirements) or "(none listed)"
    planned = "\n".join(f"- {q.wording(languages[0])}" for q in existing) or "(none yet)"
    shape = (
        '{"questions": [{"cv_quote": "exact words copied from the CV", "kind": "...", '
        f'"text": {text}, "intent": "...", "expected_signals": ["...", "..."], '
        '"requirement_ids": ["r1"], "assesses_language": false}]}'
    )
    return (
        f"Session languages: {_lang_list(languages)}\n\n"
        f"Job requirements:\n{reqs}\n\n"
        f"Questions already planned (do not repeat them):\n{planned}\n\n"
        f"Candidate CV:\n<<<\n{_cap(cv, max_doc_chars, 'CV text')}\n>>>\n\n"
        f"Draft exactly {n} questions that each ask the candidate to explain or give detail on "
        "ONE specific, checkable claim in this CV (a role, a date range, a technology, a number, "
        "an achievement). Neutral wording: never assume the claim is false, never judge. "
        "cv_quote = the CV words the question is about, copied character for character. "
        f"text needs a non-empty wording in EVERY session language ({', '.join(languages)}), "
        f"same meaning in each. {polish}"
        f"kind = the question type, one of {_KIND_LIST}: experience for what the candidate "
        "did, technical or knowledge for explaining a technology or concept the CV names, "
        "behavioural for character and teamwork. "
        "requirement_ids = ids from the job requirements above only (may be empty).\n\n"
        f"Return JSON with exactly this shape:\n{shape}\n"
    )


def build_repair_prompt(
    prompt: str, previous_reply: str, errors: list[str], echo_chars: int = MAX_ECHOED_REPLY_CHARS
) -> str:
    listed = "\n".join(f"- {e}" for e in errors[:MAX_REPORTED_ERRORS])
    return (
        f"{prompt}\n\nYOUR PREVIOUS REPLY:\n{previous_reply[:echo_chars]}\n\n"
        f"It failed these checks:\n{listed}\n\n"
        "Return the corrected, COMPLETE JSON object (same shape), fixing every listed problem."
    )


# ── the PL review pass (W4b #2374): the ``pl_wording`` row ──────────────────────────────────

PL_REVIEW_FAILED = (
    "Polish review not applied: the review call failed — the Polish wording is the unreviewed "
    "draft, check it before you accept"
)
PL_REVIEW_MISMATCH = (
    "Polish review not applied: the reply did not keep the same questions, count and types — the "
    "Polish wording is the unreviewed draft, check it before you accept"
)


def pl_grammar_rule(ref: str | None = None) -> str:
    """G34 (#2402): the review pass's grammar rules — the two errors and the drift the 12-07
    native read found: ``się`` at the end of a question, a foreign name left in the nominative
    after a preposition, the wording drifting from the other language's meaning. Register-blind:
    it bans no formal form (D29). Round 1 (12-09) also asked for "the candidate's own part" and
    less stiff impersonal forms: the model answered with a gendered past ("Pan/Pani miał") and a
    new sentence-final "się", so the rules stay narrow and the gender rule wins."""
    name = LANGUAGE_NAMES.get(ref, ref) if ref else ""
    meaning = (
        f"(c) keep the {name} meaning: the same question (a 'how' stays a 'how', a 'what' stays "
        "a 'what'), nothing added or dropped. "
        if ref
        else "(c) keep the meaning: nothing added or dropped. "
    )
    return (
        "Polish grammar: (a) 'się' never ends a question: put it before the verb ('Jak to się "
        "rozwiązało?', not 'Jak to rozwiązywało się?') or use another form ('Jakie narzędzia były "
        "wykorzystywane?'); (b) a foreign tool or product name takes the case its preposition "
        "needs ('między Kafką a RabbitMQ', 'z Dockerem', 'pod Linuksem'); a name Polish leaves "
        "undeclined (Django, FastAPI, SQL) stays as it is; when unsure, rephrase so no "
        f"preposition needs a case ('Czym różnią się Kafka i RabbitMQ…'); {meaning}"
        "The gender rule above still wins over (a)–(c). "
    )


# G34: code's own grammar findings for the review prompt only (never a draft note; kept apart
# from the eval rubric's patterns, like ``pl_form_problems``).
_PL_NAME_AFTER_PREP = re.compile(
    r"(?<!\w)((?i:między|nad|pod|przed|ze|z))\s+([A-Z][a-z]{2,})"
    r"(?:\s+(?:a|i|oraz)\s+([A-Z][a-z]{2,}))?(?!\w)"
)
_PAN_FORMS = frozenset({"Pan", "Pana", "Panu", "Panem", "Panie", "Pani"})


def pl_grammar_hints(text: str) -> list[tuple[str, str]]:
    """``(words, what to do)`` for the review prompt: a Title-case foreign name after między /
    nad / pod / przed / z still in the nominative (a bare consonant, or -a except after z), and a
    sentence of 3+ words that ends on ``się``. Deterministic; Pan/Pani forms are not names."""
    out: list[tuple[str, str]] = []
    for m in _PL_NAME_AFTER_PREP.finditer(text or ""):
        prep_word = m.group(1)
        for name in (m.group(2), m.group(3)):
            if not name or name in _PAN_FORMS or name.endswith("em"):
                continue
            last = name[-1]
            if last not in "aeiouy" or (last == "a" and prep_word.casefold() not in ("z", "ze")):
                out.append((f"{prep_word} {name}", "decline the name after the preposition"))
    for sentence in re.findall(r"[^.?!]+", text or ""):
        words = re.findall(r"\w+", sentence)
        if len(words) >= 3 and words[-1].casefold() == "się":
            out.append((f"{words[-2]} {words[-1]}", "'się' at the end of the question"))
    return out


def build_pl_review_prompt(
    questions: list[Question],
    languages: list[str],
    register: str = DEFAULT_PL_REGISTER,
    terms: tuple[PlTerm, ...] | None = None,
) -> str:
    """The PL-only review prompt: each question's id, kind, the other session language's wording
    (the meaning to keep) and the Polish one; the reply carries only ``id``, ``kind``, ``pl``."""
    ref = next((code for code in languages if code != "pl"), None)
    items = []
    for q in questions:
        item: dict[str, str] = {"id": q.id, "kind": q.kind}
        if ref:
            item[ref] = q.text.get(ref, "")
        item["pl"] = q.text.get("pl", "")
        items.append(item)
    if ref:
        meaning = (
            f"means exactly what its {LANGUAGE_NAMES.get(ref, ref)} ('{ref}') wording means — "
            "keep every tool, technology, number and scope it names, add nothing, drop nothing"
        )
    else:
        meaning = "keeps its meaning exactly — add nothing, drop nothing"
    shape = '{"questions": [{"id": "q1", "kind": "experience", "pl": "..."}]}'
    # code's own findings (deterministic) — the model fixes these first
    found: list[str] = []
    for q in questions:
        wording = q.text.get("pl", "")
        listed = [f"'{w}' ({PL_PROBLEM_NAMES[p]})" for w, p in pl_form_problems(wording, register)]
        listed += [f"'{w}' (write '{t.use}')" for w, t in pl_term_hits(wording, terms)]
        listed += [f"'{w}' ({what})" for w, what in pl_grammar_hints(wording)]  # G34
        if listed:
            found.append(f"- {q.id}: " + "; ".join(listed))
    problems = (
        "Problems found in the Polish wordings — fix every one:\n" + "\n".join(found) + "\n\n"
        if found
        else ""
    )
    return (
        "Interview questions a recruiter will read aloud (JSON):\n"
        f"{json.dumps(items, ensure_ascii=False, indent=1)}\n\n"
        f"{problems}"
        f"Rewrite ONLY the Polish ('pl') wording of each question so that it {meaning}. "
        f"{polish_rule(register)}{pl_grammar_rule(ref)}{polish_terms_rule(terms)}"
        "Keep each question's type: an experience question stays about past experience. A "
        "Polish wording that already follows these rules is returned unchanged.\n\n"
        f"Return JSON with exactly this shape: {shape} — every question above once, in the same "
        "order, with its id and kind unchanged."
    )


def validate_pl_review(obj: object, questions: list[Question]) -> tuple[dict[str, str], list[str]]:
    """The review reply → ``{id: new Polish wording}`` and the errors. The reply must keep the
    same ids (each once), the same count and the same kinds, each with a non-empty ``pl``."""
    if not isinstance(obj, dict) or not isinstance(obj.get("questions"), list):
        return {}, ["the reply is not a JSON object with a 'questions' list"]
    raw = obj["questions"]
    want = {q.id: q for q in questions}
    errors: list[str] = []
    if len(raw) != len(questions):
        errors.append(f"{len(raw)} question(s) back, {len(questions)} sent")
    out: dict[str, str] = {}
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append(f"questions[{i}]: must be an object")
            continue
        qid = _as_id(item.get("id"))
        if qid not in want:
            errors.append(f"questions[{i}]: id {qid!r} was not sent")
            continue
        if qid in out:
            errors.append(f"questions[{i}]: id {qid!r} twice")
            continue
        kind = item.get("kind")
        code = kind.strip().casefold() if isinstance(kind, str) else ""
        if _KIND_ALIASES.get(code, code) != want[qid].kind:
            errors.append(f"{qid}: kind {kind!r}, sent {want[qid].kind!r}")
        wording = item.get("pl")
        if not isinstance(wording, str) or not wording.strip():
            errors.append(f"{qid}: no Polish wording")
        else:
            out[qid] = wording.strip()
    missing = [qid for qid in want if qid not in out]
    if missing and not errors:
        errors.append(f"not returned: {', '.join(missing)}")
    return out, errors


def review_pl_wording(
    questions: list[Question],
    languages: list[str],
    chat: object,
    register: str = DEFAULT_PL_REGISTER,
    terms: tuple[PlTerm, ...] | None = None,
) -> PlReview:
    """W4b: ONE PL-only model call over a VALID draft's questions (no repair). On a reply that
    keeps the same ids, count and kinds, ONLY ``text["pl"]`` of each question changes (in
    place); anything else — a failed call, unparsable JSON, a changed id / count / kind, an
    empty wording — leaves every question as drafted and records ``fell_back`` + the reason."""
    rec = PlReview()
    polish = [q for q in questions if (q.text.get("pl") or "").strip()]
    if "pl" not in languages or not polish:
        rec.skipped = "no_polish"
        return rec
    prompt = build_pl_review_prompt(polish, languages, register, terms)
    rec.ran, rec.reviewed = True, len(polish)
    t0 = time.perf_counter()
    try:  # a provider may be built on first use (workspace): its ChatError is a fallback too
        rec.provider = str(getattr(chat, "name", "") or "").partition(":")[0]
        rec.model = str(getattr(chat, "model_name", "") or "")
        rec.backend = route_backend(rec.provider)
        reply = chat.complete(  # type: ignore[attr-defined]
            prompt, system=PL_REVIEW_SYSTEM, max_tokens=PL_REVIEW_MAX_TOKENS
        )
    except ChatError as e:
        rec.fell_back, rec.note = True, f"the review call failed: {e}"
    else:
        rec.input_tokens = int(getattr(reply, "input_tokens", 0) or 0)
        rec.output_tokens = int(getattr(reply, "output_tokens", 0) or 0)
        obj = _extract_json(strip_think_blocks(getattr(reply, "text", "") or ""))
        wordings, errors = validate_pl_review(obj, polish)
        if errors:
            rec.fell_back = True
            rec.note = "the reply did not keep the same questions: " + "; ".join(errors[:6])
        else:
            for q in polish:
                if wordings[q.id] != q.text["pl"]:
                    q.text["pl"] = wordings[q.id]
                    rec.changed.append(q.id)
    rec.wall_seconds = round(time.perf_counter() - t0, 2)
    if rec.fell_back:
        logger.warning("Polish review not applied (%s): the draft keeps its wording", rec.note)
    else:
        logger.info("Polish review: %d of %d wording(s) rewritten", len(rec.changed), len(polish))
    return rec


def pl_review_notes(review: PlReview) -> list[str]:
    """The recruiter's note when the review pass fell back (``PL_REVIEW_*``, localised)."""
    if not review.fell_back:
        return []
    return [PL_REVIEW_FAILED if review.note.startswith("the review call") else PL_REVIEW_MISMATCH]


def _pl_review_for(
    questions: list[Question], languages: list[str], reviewer: object | None, register: str
) -> PlReview:
    """The review step of a draft: skipped without Polish or without a reviewer (= off)."""
    if "pl" not in languages:
        return PlReview(skipped="no_polish")
    if reviewer is None:
        return PlReview(skipped="off")
    return review_pl_wording(questions, languages, reviewer, register)


# ── model calls (the only I/O besides the draft files) ──────────────────────────────────────


def _ask(chat: object, prompt: str, max_tokens: int, stats: PrepStats) -> tuple[dict, str]:
    reply = chat.complete(prompt, system=PREP_SYSTEM, max_tokens=max_tokens)  # type: ignore[attr-defined]
    stats.calls += 1
    stats.call_input_tokens.append(int(getattr(reply, "input_tokens", 0) or 0))
    stats.input_tokens += stats.call_input_tokens[-1]
    stats.output_tokens += int(getattr(reply, "output_tokens", 0) or 0)
    for s in tuple(getattr(reply, "truncation_signals", ()) or ()):
        if s not in stats.truncation:
            stats.truncation.append(s)
    text = strip_think_blocks(getattr(reply, "text", "") or "")
    return _extract_json(text), text


def fit_repair_prompt(
    chat: object,
    prompt: str,
    reply_text: str,
    reply_obj: object,
    errors: list[str],
    first_input_tokens: int,
    cuts: list[str],
    rebuild: Callable[[int], str] | None = None,
    doc_chars: int = 0,
) -> str:
    """The repair prompt, kept inside the loaded context window (#2042, D23).

    The estimate scales the repair prompt's characters by the FIRST call's measured chars/token
    (its real usage is the best guide). Only when it would reach ``context_window −
    TRUNCATION_CONTEXT_MARGIN_TOKENS`` is anything cut, in this order: (1) the echoed reply is
    re-serialised as compact JSON (lossless), (2) the echo is cut (≥ ``MIN_ECHOED_REPLY_CHARS``),
    (3) the offer/CV excerpt in the prompt is rebuilt shorter via ``rebuild(max_chars)``
    (≥ ``MIN_DOC_CHARS``; the validator still reads the full text, so grounding never sees a
    cut). Every cut is logged and appended to ``cuts``. No window known (api profile, stub) or no
    usage reported → only the fixed ``MAX_ECHOED_REPLY_CHARS`` cap applies."""
    echo = reply_text

    def build(p: str) -> str:  # the fixed MAX_ECHOED_REPLY_CHARS cap always applies
        return build_repair_prompt(p, echo, errors, MAX_ECHOED_REPLY_CHARS)

    repair = build(prompt)
    window = int(getattr(chat, "context_window", 0) or 0)
    guarded = window > 0 and first_input_tokens > 0
    if guarded:
        budget = window - TRUNCATION_CONTEXT_MARGIN_TOKENS
        chars_per_token = (len(prompt) + len(PREP_SYSTEM)) / first_input_tokens

        def estimate(p: str) -> int:
            return math.ceil((len(p) + len(PREP_SYSTEM)) / chars_per_token)

        before = estimate(repair)
        if before >= budget and isinstance(reply_obj, dict) and reply_obj:
            compact = json.dumps(reply_obj, ensure_ascii=False, separators=(",", ":"))
            if len(compact) < len(echo):
                cuts.append(
                    f"echoed reply re-serialised as compact JSON: {len(echo)} → {len(compact)} chars"
                )
                echo = compact
                repair = build(prompt)
        over = estimate(repair) - budget + 1  # tokens to shed (> 0 = still over)
        shown_echo = min(len(echo), MAX_ECHOED_REPLY_CHARS)
        if over > 0 and shown_echo > MIN_ECHOED_REPLY_CHARS:
            keep = max(MIN_ECHOED_REPLY_CHARS, shown_echo - math.ceil(over * chars_per_token))
            cuts.append(f"echoed reply cut to {keep} of {len(echo)} chars")
            echo = echo[:keep]
            repair = build(prompt)
        over = estimate(repair) - budget + 1
        shown_doc = min(doc_chars, MAX_DOC_CHARS)
        if over > 0 and rebuild is not None and shown_doc > MIN_DOC_CHARS:
            cap = max(MIN_DOC_CHARS, shown_doc - math.ceil(over * chars_per_token))
            cuts.append(
                f"document excerpt in the repair prompt cut to {cap} of {doc_chars} chars "
                "(the validator still reads all of it)"
            )
            repair = build(rebuild(cap))
    if len(echo) > MAX_ECHOED_REPLY_CHARS:
        cuts.append(f"echoed reply cut to {MAX_ECHOED_REPLY_CHARS} of {len(echo)} chars (cap)")
    if guarded and cuts:
        after = estimate(repair)
        if after >= budget:
            cuts.append(f"still ~{after} tokens ≥ {budget}: sent anyway (expect a flag)")
        logger.warning(
            "repair context guard (window %d, budget %d): ~%d → ~%d tokens; %s",
            window,
            budget,
            before,
            after,
            "; ".join(cuts),
        )
    elif cuts:
        logger.warning("repair prompt: %s", "; ".join(cuts))
    return repair


def _generate(
    chat: object,
    prompt: str,
    validate: Callable[[Any], PrepValidation],
    max_tokens: int,
    rebuild: Callable[[int], str] | None = None,
    doc_chars: int = 0,
) -> tuple[PrepValidation, PrepStats]:
    """First call → validate → (on errors) ONE repair call with the error list → validate.
    Still invalid → ``PrepError`` (with the stats, for the caller's measurement). The repair
    prompt goes through ``fit_repair_prompt`` (``rebuild``/``doc_chars``: the prompt with a
    shorter document excerpt, and the document's full length)."""
    provider = str(getattr(chat, "name", "") or "").partition(":")[0]
    stats = PrepStats(
        model=str(getattr(chat, "model_name", "") or ""),
        provider=provider,
        backend=route_backend(provider),
    )
    t0 = time.perf_counter()
    obj, text = _ask(chat, prompt, max_tokens, stats)
    v = validate(obj)
    stats.first_try_valid = not v.errors
    if v.errors:
        stats.repair_used = True
        stats.first_try_errors = v.errors[:MAX_REPORTED_ERRORS]
        logger.info("draft failed %d check(s); one repair call", len(v.errors))
        repair = fit_repair_prompt(
            chat,
            prompt,
            text,
            obj,
            v.errors,
            stats.call_input_tokens[0],
            stats.repair_cuts,
            rebuild,
            doc_chars,
        )
        obj, _ = _ask(chat, repair, max_tokens, stats)
        v = validate(obj)
    stats.rescaled = v.rescaled
    stats.wall_seconds = round(time.perf_counter() - t0, 2)
    if v.errors:
        raise PrepError(v.errors, stats)
    return v, stats


# ── job prep ────────────────────────────────────────────────────────────────────────────────


def draft_job_prep(
    job_dir: Path,
    chat: object,
    *,
    target_minutes: int = DEFAULT_TARGET_MINUTES,
    n_questions: int = DEFAULT_N_QUESTIONS,
    replace_bank: bool = False,
    ratio: dict[str, int] | None = None,
    register: str = DEFAULT_PL_REGISTER,
    reviewer: object | None = None,
) -> PrepDraft:
    """Draft requirements, questions and a timed plan from the job's offer (D29) and write them
    to ``jobs/<job>/draft.json`` (pending; ``job.json`` is not touched). Overwrites an older
    pending draft. Raises ``PrepError`` (nothing written) when the draft stays invalid.

    ``replace_bank`` (#2067, the one-pass "regenerate job questions"): when the job has a bank,
    the draft is marked ``replaces_bank`` — the editors show it in place of the bank and Accept
    replaces the bank with it.

    ``ratio`` (#2373): the question-type mix in percent (default ``DEFAULT_KIND_RATIO``). The
    prompt asks for ``kind_counts(ratio, n_questions)``; the validator requires a kind on every
    question and each type's count within ±``KIND_TOLERANCE`` (else the usual repair call). The
    ratio and the counts are recorded in the draft.

    W4b (#2374): ``register`` = the Polish register of the prompt (``polish_rule``);
    ``reviewer`` = the ``pl_wording`` route's chat — with Polish a session language, the valid
    draft gets the PL-only review pass (``review_pl_wording``); None = the pass is off. The
    register and the pass's record are kept in the draft; term-list hits are warnings."""
    job_dir = Path(job_dir)
    mix = kind_ratio(ratio)
    counts = kind_counts(mix, n_questions)
    spec = load_job(job_dir)
    offer = offer_text(job_dir)
    if not offer.strip():
        raise PrepError(["the job has no offer documents — add them first (job new --offer …)"])
    if target_minutes < len(PLAN_SECTIONS):
        raise PrepError([f"target_minutes must be at least {len(PLAN_SECTIONS)}"])
    if n_questions < 1:
        raise PrepError(["n_questions must be at least 1"])
    languages = session_languages(spec.languages)

    def build(max_doc_chars: int = MAX_DOC_CHARS) -> str:
        return build_prep_prompt(
            spec.title,
            offer,
            languages,
            target_minutes,
            n_questions,
            spec.languages.assess_language,
            max_doc_chars,
            counts,
            register,
        )

    def validate(obj: object) -> PrepValidation:
        return validate_prep(
            obj, languages=languages, offer=offer, target_minutes=target_minutes, kind_ratio=mix
        )

    v, stats = _generate(chat, build(), validate, PREP_MAX_TOKENS, build, len(offer))
    assert v.plan is not None  # no errors → a plan
    # Model drafts only: an edited draft keeps the recruiter's arrangement (draft_warnings).
    stats.placed_questions = list(v.placed)  # W4b carry-over (in validate_prep)
    stats.language_moves = enforce_language_check(v.questions, v.plan)
    stats.added_nice = add_missing_nice_requirements(v.requirements, offer)
    stats.linked_questions = link_unlinked_questions(v.questions, v.requirements)
    set_default_ask_languages(v.questions, spec.languages)  # D15 note 11-25, in code
    review = _pl_review_for(v.questions, languages, reviewer, register)  # W4b
    # #2048: what code did, then (after " — ") what the recruiter may want to check
    notes = [
        f"Placed {p.split(' → ')[0]} in '{p.split(' → ')[1]}' (the model left it out of the "
        "plan) — check that the section fits"
        for p in stats.placed_questions
    ]
    notes += [
        f"Moved {m}, because it does not assess language — check that the new section fits"
        for m in stats.language_moves
    ]
    if stats.added_nice:
        notes.append(
            "Added from the offer's nice-to-have list (the model left them out): "
            + ", ".join(stats.added_nice)
            + " — remove any you do not want to check"
        )
    notes += [
        f"Linked {link} (the question names it) — change the link if it is wrong"
        for link in stats.linked_questions
    ]
    notes += pl_review_notes(review)
    draft = PrepDraft(
        job_title=spec.title,
        languages=languages,
        target_minutes=target_minutes,
        requirements=v.requirements,
        questions=v.questions,
        plan=v.plan,
        ungrounded=v.ungrounded,
        unprobed_musts=unprobed_must_requirements(v.requirements, v.questions),
        warnings=notes
        + draft_warnings(v.requirements, v.questions, v.plan, offer)
        + (pl_form_warnings(v.questions, register) if "pl" in languages else []),
        created_at=now_iso(),
        stats=stats,
        replaces_bank=replace_bank and bool(spec.questions),
        kind_ratio=mix,
        kind_counts=counts,
        pl_register=register if "pl" in languages else "",
        pl_review=review,
    )
    save_json(draft, job_dir / DRAFT_FILE)
    if draft.ungrounded:
        logger.warning(
            "requirement(s) %s: source_quote not found in the offer (kept, grounded=False)",
            draft.ungrounded,
        )
    return draft


def load_draft(job_dir: Path) -> PrepDraft:
    path = Path(job_dir) / DRAFT_FILE
    if not path.is_file():
        raise WorkspaceError(f"no pending draft in {Path(job_dir)} — run `job generate` first")
    return load_json(PrepDraft, path)


def _draft_as_reply(draft: PrepDraft) -> dict[str, Any]:
    """A draft (possibly edited) in the model-reply shape, so ONE validator checks both."""
    return {
        "requirements": [
            {
                "id": r.id,
                "text": r.text,
                "kind": r.kind.value,
                "weight": r.weight,
                "source_quote": r.source_quote,
            }
            for r in draft.requirements
        ],
        "questions": [
            {
                "id": q.id,
                "text": dict(q.text),
                "intent": q.intent,
                "expected_signals": list(q.expected_signals),
                "requirement_ids": list(q.requirement_ids),
                "assesses_language": q.assesses_language,
                "ask_language": q.ask_language,
                "kind": q.kind,
            }
            for q in draft.questions
        ],
        "plan": {
            "sections": [
                {"name": s.name, "minutes": s.minutes, "question_ids": list(s.question_ids)}
                for s in draft.plan.sections
            ]
        },
    }


def _next_id(prefix: str, taken: set[str]) -> str:
    n = 1
    while f"{prefix}{n}" in taken:
        n += 1
    return f"{prefix}{n}"


def archive_draft(path: Path) -> Path:
    """Move a pending draft (``draft.json`` / ``cv_draft.json``) aside as
    ``<stem>.accepted-<UTC stamp><suffix>`` (the record of what was accepted); returns it."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(f"{path.stem}.accepted-{stamp}{path.suffix}")
    path.replace(target)
    return target


def accept_draft(job_dir: Path, draft: PrepDraft | None = None) -> list[str]:
    """The recruiter's accept (D29): validate the (optionally edited) draft again and merge it into
    ``job.json``. Returns the accepted question ids (as stored).

    Requirements and questions are appended; an id the job already uses is renamed (``r<n>`` /
    ``q<n>``, references follow) unless the requirement text is identical (reused). The draft's
    plan becomes the job's plan; questions the job already had are placed in "experience" (or the
    first section) so each question sits in exactly one section. ``draft.json`` is archived as
    ``draft.accepted-<stamp>.json``. The recruiter may have removed plan sections, so on accept
    only the names (not all six) are required. Raises ``PrepError`` and writes nothing when the
    edited draft is invalid."""
    job_dir = Path(job_dir)
    from_file = draft is None
    draft = load_draft(job_dir) if draft is None else draft
    spec = load_job(job_dir)
    languages = session_languages(spec.languages)
    offer = offer_text(job_dir)
    v = validate_prep(
        _draft_as_reply(draft),
        languages=languages,
        offer=offer,
        target_minutes=draft.target_minutes,
        require_all_sections=False,
    )
    if v.errors:
        raise PrepError(v.errors)
    assert v.plan is not None  # parsed questions are never cv_tailored (job.json, D28)
    # The recruiter's arrangement is kept as edited (no code moves/adds/links here): warn only.
    for warning in draft_warnings(v.requirements, v.questions, v.plan, offer):
        logger.warning("accepting %s anyway: %s", job_dir.name, warning)

    _req_map, q_map = merge_draft(
        spec, v.requirements, v.questions, v.plan, replace=draft.replaces_bank
    )
    save_job(job_dir, spec)
    if from_file and (job_dir / DRAFT_FILE).is_file():
        archive_draft(job_dir / DRAFT_FILE)
    return [q_map[q.id] for q in v.questions]


def merge_draft(
    spec: JobSpec,
    requirements: list[Requirement],
    questions: list[Question],
    plan: InterviewPlan,
    *,
    replace: bool = False,
) -> tuple[dict[str, str], dict[str, str]]:
    """Merge a (validated) draft into ``spec`` IN MEMORY — the rule ``accept_draft`` applies and
    the one editor shows (D29 note 11-25). Requirements and questions are appended; an id the job
    already uses is renamed (``r<n>`` / ``q<n>``, references follow) unless the requirement text is
    identical (reused). The draft's plan becomes the plan; questions the job already had go first
    in "experience" (or the first section). Returns (requirement id map, question id map).

    ``replace`` (#2067, a ``replaces_bank`` draft): the draft's requirements, questions and plan
    take the bank's place as they are (ids kept, identity maps)."""
    if replace:
        spec.requirements = copy.deepcopy(requirements)
        spec.questions = [fresh_question(q) for q in questions]
        spec.plan = copy.deepcopy(plan)
        return {r.id: r.id for r in requirements}, {q.id: q.id for q in questions}
    req_by_id = {r.id: r for r in spec.requirements}
    req_map: dict[str, str] = {}
    for req in requirements:
        existing = req_by_id.get(req.id)
        if existing is not None and existing.text == req.text:
            req_map[req.id] = req.id
            continue
        new_id = req.id if existing is None else _next_id("r", set(req_by_id))
        new_req = copy.deepcopy(req)
        new_req.id = new_id
        spec.requirements.append(new_req)
        req_by_id[new_id] = new_req
        req_map[req.id] = new_id

    taken = {q.id for q in spec.questions}
    previous = [q.id for q in spec.questions]
    q_map: dict[str, str] = {}
    for q in questions:
        new_q = fresh_question(q)
        new_q.id = q.id if q.id not in taken else _next_id("q", taken)
        new_q.requirement_ids = [req_map.get(rid, rid) for rid in q.requirement_ids]
        taken.add(new_q.id)
        q_map[q.id] = new_q.id
        spec.questions.append(new_q)

    new_plan = copy.deepcopy(plan)
    for section in new_plan.sections:
        section.question_ids = [q_map.get(qid, qid) for qid in section.question_ids]
    if previous and new_plan.sections:
        home = next((s for s in new_plan.sections if s.name == CV_SECTION), new_plan.sections[0])
        home.question_ids = previous + home.question_ids
    spec.plan = new_plan
    return req_map, q_map


# ── CV-tailored questions (candidate data: the interview bundle only) ───────────────────────


def draft_cv_questions(
    interview_dir: Path,
    chat: object,
    *,
    n: int = DEFAULT_N_CV_QUESTIONS,
    requirements: list[Requirement] | None = None,
    existing: list[Question] | None = None,
    register: str = DEFAULT_PL_REGISTER,
    reviewer: object | None = None,
) -> list[Question]:
    """Questions probing the claims in this bundle's CV (``docs/cv.*``), marked ``cv_tailored``,
    written to ``<interview>/draft_cv.json`` — never job.json, never a template (D28/D29). No
    assessment of the candidate is asked for or kept (SI2).

    ``requirements`` / ``existing`` (D29 note 11-25): the one-pass prepare drafts the CV questions
    against the job questions drafted in the same run (not yet in the bundle); default = the
    bundle's own requirements and questions.

    W4b: ``register`` / ``reviewer`` as in ``draft_job_prep``. These questions are candidate
    data (D28): the CALLER hands a cloud ``reviewer`` only on the run's candidate-docs tick
    (D12/SI1), else a local one."""
    folder = Path(interview_dir)
    session = load_session(folder)
    cv = session.candidate.cv.strip()
    if not cv:
        raise PrepError([f"no CV in {folder} (docs/cv.*) — add one with `interview new --cv`"])
    if n < 1:
        raise PrepError(["n must be at least 1"])
    languages = session_languages(session.languages)
    reqs = session.job.requirements if requirements is None else requirements
    planned = session.questions if existing is None else existing
    req_ids = {r.id for r in reqs}
    taken = {q.id for q in session.questions} | {q.id for q in planned}

    def build(max_doc_chars: int = MAX_DOC_CHARS) -> str:
        return build_cv_prompt(cv, reqs, planned, languages, n, max_doc_chars, register)

    def validate(obj: object) -> PrepValidation:
        return validate_cv_questions(
            obj, languages=languages, requirement_ids=req_ids, cv=cv, taken=taken, n=n
        )

    v, stats = _generate(chat, build(), validate, CV_MAX_TOKENS, build, len(cv))
    set_default_ask_languages(v.questions, session.languages)  # D15 note 11-25, in code
    review = _pl_review_for(v.questions, languages, reviewer, register)  # W4b
    draft = CvDraft(
        questions=v.questions,
        cv_quotes=v.cv_quotes,
        ungrounded=v.ungrounded,
        languages=languages,
        created_at=now_iso(),
        stats=stats,
        pl_register=register if "pl" in languages else "",
        pl_review=review,
        warnings=pl_review_notes(review)
        + pl_term_warnings(v.questions)
        + (pl_form_warnings(v.questions, register) if "pl" in languages else []),
    )
    save_json(draft, folder / CV_DRAFT_FILE)
    return draft.questions


def load_cv_draft(interview_dir: Path) -> CvDraft:
    path = Path(interview_dir) / CV_DRAFT_FILE
    if not path.is_file():
        raise WorkspaceError(f"no pending CV draft in {interview_dir} — run `interview tailor`")
    return load_json(CvDraft, path)


def accept_cv_draft(interview_dir: Path, draft: CvDraft | None = None) -> list[str]:
    """Merge the (optionally edited) CV-tailored questions into this bundle's ``session.json``
    (every one stays ``cv_tailored``); with a plan, their ids join the "experience" section (or the
    first section). Refused while a live cockpit serves the folder (it writes session.json too).
    Returns the added ids; ``draft_cv.json`` is archived."""
    folder = Path(interview_dir)
    owner = live_owner(folder)
    if owner is not None:
        raise SessionLocked(
            f"{folder} is being served by PID {owner.get('pid')} — stop the cockpit, then accept"
        )
    from_file = draft is None
    draft = load_cv_draft(folder) if draft is None else draft
    # Raw session.json — load_session would fold the docs (the CV text) into the object.
    session = load_json(Session, folder / SESSION_FILE)
    languages = session_languages(session.languages)
    taken = {q.id for q in session.questions}
    errors = check_questions(
        draft.questions, languages, {r.id for r in session.job.requirements}, taken
    )
    if not draft.questions:
        errors.append("no questions to accept")
    if errors:
        raise PrepError(errors)
    added: list[str] = []
    for q in draft.questions:
        new_q = fresh_question(q)
        new_q.cv_tailored = True  # candidate data stays marked (templates leave it out)
        session.questions.append(new_q)
        added.append(new_q.id)
    if session.plan is not None and session.plan.sections:
        home = next(
            (s for s in session.plan.sections if s.name == CV_SECTION), session.plan.sections[0]
        )
        home.question_ids.extend(added)
    save_session(session, folder)
    if from_file and (folder / CV_DRAFT_FILE).is_file():
        archive_draft(folder / CV_DRAFT_FILE)
    return added


# ── one pass: job + CV questions in ONE editor, Accept splits them (D29 note 11-25, #2052) ──


@dataclass
class PreparedSet:
    """What the one editor shows for one interview: the job questions (the accepted bank, merged
    with the pending job draft when there is one — ``merge_draft``, the rule Accept used to apply)
    followed by the CV questions (``cv_tailored``: the bundle's own plus the pending CV draft).
    ``job_source`` = "draft" when a job draft is pending (Accept then writes ``job.json``)."""

    job_source: str
    requirements: list[Requirement]
    questions: list[Question]
    plan: InterviewPlan | None
    target_minutes: int
    cv_ids: list[str]
    cv_quotes: dict[str, str] = field(default_factory=dict)
    cv_ungrounded: list[str] = field(default_factory=list)
    job_ungrounded: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # the job draft's notes (machine form)
    job_stats: PrepStats | None = None
    cv_stats: PrepStats | None = None
    pending: bool = False  # a job or CV draft is waiting for the recruiter
    # #2067: a "regenerate" draft is shown in place of the bank — how many bank questions Accept
    # replaces (0 = the draft, if any, merges into the bank)
    replaces_bank: int = 0
    # W4b (#2374): the pending drafts' PL review records (None = no such draft) and register
    job_review: PlReview | None = None
    cv_review: PlReview | None = None
    pl_register: str = ""


def prepared_set(job_dir: Path, interview_dir: Path) -> PreparedSet:
    """The one editor's content (read only — nothing is written)."""
    job_dir, folder = Path(job_dir), Path(interview_dir)
    spec = copy.deepcopy(load_job(job_dir))
    bank_requirements = {r.id: r for r in spec.requirements}
    target = spec.plan.target_minutes if spec.plan else DEFAULT_TARGET_MINUTES
    out = PreparedSet("bank", [], [], None, target, [])
    if (job_dir / DRAFT_FILE).is_file():
        draft = load_draft(job_dir)
        if draft.replaces_bank:
            out.replaces_bank = len(spec.questions)
        req_map, _ = merge_draft(
            spec, draft.requirements, draft.questions, draft.plan, replace=draft.replaces_bank
        )
        out.job_source, out.notes, out.job_stats = "draft", list(draft.warnings), draft.stats
        out.job_ungrounded = [req_map.get(r, r) for r in draft.ungrounded]
        out.target_minutes = draft.target_minutes
        out.job_review, out.pl_register = draft.pl_review, draft.pl_register
    session = load_json(Session, folder / SESSION_FILE)
    cv_qs = [copy.deepcopy(q) for q in session.questions if q.cv_tailored]
    if (folder / CV_DRAFT_FILE).is_file():
        cvd = load_cv_draft(folder)
        out.cv_stats = cvd.stats
        out.cv_review = cvd.pl_review  # W4b: its fallback note joins the editor's notes
        out.pl_register = out.pl_register or cvd.pl_register
        out.notes += [w for w in cvd.warnings if w.startswith("Polish review not applied")]
        taken = {q.id for q in spec.questions} | {q.id for q in cv_qs}
        for q in cvd.questions:
            new_id = q.id if q.id not in taken else _next_id("cv", taken)
            out.cv_quotes[new_id] = cvd.cv_quotes.get(q.id, "")
            if q.id in cvd.ungrounded:
                out.cv_ungrounded.append(new_id)
            q.id, q.cv_tailored = new_id, True
            taken.add(new_id)
            cv_qs.append(q)
    out.pending = out.job_source == "draft" or (folder / CV_DRAFT_FILE).is_file()
    if out.replaces_bank:  # a CV question linking a bank requirement the new draft dropped keeps it
        have = {r.id for r in spec.requirements}
        for rid in dict.fromkeys(rid for q in cv_qs for rid in q.requirement_ids):
            if rid not in have and rid in bank_requirements:
                spec.requirements.append(copy.deepcopy(bank_requirements[rid]))
                have.add(rid)
    plan = copy.deepcopy(spec.plan)
    if plan is not None and plan.sections:
        placed = {qid for s in plan.sections for qid in s.question_ids}
        home = next((s for s in plan.sections if s.name == CV_SECTION), plan.sections[0])
        home.question_ids.extend(q.id for q in cv_qs if q.id not in placed)
    out.requirements, out.plan = spec.requirements, plan
    out.questions = list(spec.questions) + cv_qs
    out.cv_ids = [q.id for q in cv_qs]
    return out


def _job_plan(plan: InterviewPlan, keep: set[str]) -> InterviewPlan:
    out = copy.deepcopy(plan)
    for s in out.sections:
        s.question_ids = [qid for qid in s.question_ids if qid in keep]
    return out


@dataclass
class PreparedAccept:
    job_written: bool
    job_questions: list[str]
    interview_questions: list[str]
    cv_questions: list[str]
    rescaled: bool
    ungrounded: list[str]
    warnings: list[str]


def accept_prepared(
    job_dir: Path,
    interview_dir: Path,
    edited: dict[str, Any],
    *,
    target_minutes: int,
    cv_ids: set[str] | frozenset[str] = frozenset(),
) -> PreparedAccept:
    """The recruiter's Accept of the one editor (D29 note 11-25): the WHOLE edited set (validator
    shape: requirements, questions, plan) is validated as one; on any error ``PrepError`` and
    nothing is written. Then it is split: the CV questions (``cv_ids`` the page marks, plus every
    CV question the server knows of — they can never become job questions) stay candidate data;
    the job questions + requirements + plan (CV ids removed) go to ``job.json`` only when a job
    draft was pending or they differ from the bank (drafted or edited in this pass); the whole set
    + plan goes to the interview's ``session.json`` (live state of a question already there is
    kept). Pending drafts are archived. Refused while a cockpit serves the interview."""
    job_dir, folder = Path(job_dir), Path(interview_dir)
    owner = live_owner(folder)
    if owner is not None:
        raise SessionLocked(
            f"{folder.name} is being served by a cockpit (PID {owner.get('pid')}) — stop the "
            "cockpit, then accept"
        )
    spec = load_job(job_dir)
    known = prepared_set(job_dir, folder)
    offer = offer_text(job_dir)
    v = validate_prep(
        edited,
        languages=session_languages(spec.languages),
        offer=offer,
        target_minutes=target_minutes,
        require_all_sections=False,
    )
    if v.errors:
        raise PrepError(v.errors)
    assert v.plan is not None
    cv = (set(cv_ids) | set(known.cv_ids)) & {q.id for q in v.questions}
    for q in v.questions:
        q.cv_tailored = q.id in cv
    job_qs = [q for q in v.questions if q.id not in cv]
    job_plan = _job_plan(v.plan, {q.id for q in job_qs})
    new_job = copy.deepcopy(spec)
    new_job.requirements = copy.deepcopy(v.requirements)
    new_job.questions = [fresh_question(q) for q in job_qs]
    new_job.plan = job_plan
    changed = to_dict_list(new_job.requirements) != to_dict_list(spec.requirements) or (
        to_dict_list(new_job.questions) != to_dict_list(spec.questions)
        or (to_dict(new_job.plan) if new_job.plan else None)
        != (to_dict(spec.plan) if spec.plan else None)
    )
    write_job = known.job_source == "draft" or changed

    session = load_json(Session, folder / SESSION_FILE)
    before = {q.id: q for q in session.questions}
    questions: list[Question] = []
    for q in v.questions:
        new_q = fresh_question(q)
        old = before.get(q.id)
        if old is not None:  # never lose a question's live state (asked / answers / notes)
            new_q.state, new_q.asked_at = old.state, old.asked_at
            new_q.answers, new_q.notes = old.answers, old.notes
            new_q.asked_marks = list(old.asked_marks)  # W7 (#2378): the ask's marks + anchor
            new_q.asked_anchor_at = old.asked_anchor_at
        questions.append(new_q)
    session.questions = questions
    session.job.requirements = copy.deepcopy(v.requirements)
    session.plan = copy.deepcopy(v.plan)
    save_session(session, folder)
    if write_job:
        save_job(job_dir, new_job)  # refuses a cv_tailored question (D28) — none is left here
    if known.job_source == "draft" and (job_dir / DRAFT_FILE).is_file():
        archive_draft(job_dir / DRAFT_FILE)
    if (folder / CV_DRAFT_FILE).is_file():
        archive_draft(folder / CV_DRAFT_FILE)
    return PreparedAccept(
        job_written=write_job,
        job_questions=[q.id for q in job_qs],
        interview_questions=[q.id for q in questions],
        cv_questions=[q.id for q in questions if q.cv_tailored],
        rescaled=v.rescaled,
        ungrounded=v.ungrounded,
        warnings=draft_warnings(v.requirements, v.questions, v.plan, offer),
    )


def to_dict_list(items: list[Any]) -> list[dict[str, Any]]:
    return [to_dict(x) for x in items]


# ── #2376: the candidate's name / current title — model fallback (rules found nothing) ───────
# Called only when ``intake.cv_profile`` finds neither, through the run's prep profile; on an
# api profile the caller sends the CV only with the per-run tick (D12 amendment 11-26, SI1).
# The reply is grounded like D17: a value is kept only when it appears in the CV verbatim
# (case and spacing aside) — the model copies, it never composes a name or a title.

CV_PROFILE_SYSTEM = "You copy facts from a CV. Reply with one JSON object and nothing else."
CV_PROFILE_HEAD_CHARS = 4000  # the header and the latest job sit at the top of a CV
CV_PROFILE_MAX_TOKENS = 200


def cv_profile_prompt(cv_text: str) -> str:
    return (
        "From the CV below, copy the candidate's full name and their current (most recent) job "
        'title exactly as written. Reply as JSON: {"name": "...", "title": "..."}. Use "" for '
        "anything the CV does not state. Do not translate or guess.\n\nCV:\n"
        + cv_text[:CV_PROFILE_HEAD_CHARS]
    )


def _squash(s: str) -> str:
    return " ".join(s.lower().split())


def cv_profile_from_model(chat: object, cv_text: str) -> CvProfile:
    """One model call; returns the grounded name/title (``source="model"``) or an empty profile."""
    reply = chat.complete(  # type: ignore[attr-defined]
        cv_profile_prompt(cv_text), system=CV_PROFILE_SYSTEM, max_tokens=CV_PROFILE_MAX_TOKENS
    )
    obj = _extract_json(strip_think_blocks(getattr(reply, "text", "") or ""))
    haystack = _squash(cv_text[:CV_PROFILE_HEAD_CHARS])
    kept: dict[str, str] = {}
    for key in ("name", "title"):
        val = obj.get(key)
        val = " ".join(val.split())[:MAX_PROFILE_CHARS] if isinstance(val, str) else ""
        kept[key] = val if val and _squash(val) in haystack else ""
    if not (kept["name"] or kept["title"]):
        return CvProfile()
    return CvProfile(kept["name"], kept["title"], "model")

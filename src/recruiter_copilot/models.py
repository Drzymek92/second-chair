"""Domain contract for recruiter_copilot (design/DECISIONS.md D15, D16, D17, D20; D28/D29 add the
workspace ``JobSpec`` and the optional ``plan`` / ``template_ref`` / ``cv_tailored`` fields; the D15
note 11-25 adds the optional per-question ``ask_language``; #2373 adds the optional per-question
``kind``, the question type).

Every other module reads and writes these shapes. Stdlib only: dataclasses + json, so a session
bundle stays inspectable and hand-editable on disk (`sessions/<id>/session.json`).

Conventions
- Times are seconds from the start of the recording (float). Wall-clock stamps are ISO-8601 strings.
- Language codes are ISO-639-1 (``"pl"``, ``"en"``).
- ``to_dict`` / ``from_dict`` round-trip losslessly; ``from_dict`` tolerates missing optional keys
  so an older ``session.json`` still loads.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

SCHEMA_VERSION = 1

# #2373 (W4a): question types, in display / rounding order. ``DEFAULT_QUESTION_KIND`` is what a
# question without the key (an older file) is read as.
QUESTION_KINDS = ("experience", "technical", "knowledge", "behavioural")
DEFAULT_QUESTION_KIND = "experience"

LANGUAGE_DISCLAIMER = (
    "Indicative estimate from an interview transcript only. Not a certified language test; "
    "speech-to-text errors and topic difficulty affect it. Use as a prompt for a proper "
    "assessment, not as a result."
)


# ── enums ─────────────────────────────────────────────────────────────────────────────────


class Profile(str, Enum):
    """Runtime profile (D12). One switch selects both STT and chat providers."""

    LOCAL = "local"
    API = "api"


class RequirementKind(str, Enum):
    MUST = "must"
    NICE = "nice"


class QuestionState(str, Enum):
    """Question lifecycle (D16). Transitions happen only on interviewer click."""

    PENDING = "pending"
    ASKED = "asked"
    ANSWERED = "answered"
    SKIPPED = "skipped"


class Speaker(str, Enum):
    INTERVIEWER = "interviewer"
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"


class Coverage(str, Enum):
    """How well the interview evidenced one job requirement (D17)."""

    MET = "met"
    PARTIAL = "partial"
    UNMET = "unmet"
    NOT_PROBED = "not_probed"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# D16: the only legal transitions. Re-asking an already-asked or answered question is allowed.
ALLOWED_TRANSITIONS: dict[QuestionState, frozenset[QuestionState]] = {
    QuestionState.PENDING: frozenset({QuestionState.ASKED, QuestionState.SKIPPED}),
    QuestionState.ASKED: frozenset(
        {QuestionState.ASKED, QuestionState.ANSWERED, QuestionState.SKIPPED}
    ),
    QuestionState.ANSWERED: frozenset({QuestionState.ASKED}),
    QuestionState.SKIPPED: frozenset({QuestionState.ASKED, QuestionState.PENDING}),
}


def can_transition(current: QuestionState, target: QuestionState) -> bool:
    return target in ALLOWED_TRANSITIONS[current]


# ── session bundle (D15) ──────────────────────────────────────────────────────────────────


@dataclass
class Languages:
    """D20: a session names a primary and a secondary language; STT is biased to the primary."""

    primary: str = "en"
    secondary: str | None = None
    assess_language: str | None = None  # language to assess (D17), or None = no assessment
    report_language: str | None = None  # None = primary

    def codes(self) -> list[str]:
        """The session languages: primary, then secondary (when set and different)."""
        out = [self.primary]
        if self.secondary and self.secondary != self.primary:
            out.append(self.secondary)
        return out


@dataclass
class Requirement:
    id: str
    text: str
    kind: RequirementKind = RequirementKind.MUST
    weight: float = 1.0
    # D15 note (D29, 11-24): optional grounding of a GENERATED requirement (prep.py) — the offer
    # phrase the model drafted it from, and whether CODE found that phrase in the offer text (D17
    # spirit: grounding is checked, not trusted). ``grounded=None`` = never checked (hand-written,
    # or a file older than the field). Optional and additive: older files load, schema stays v1.
    source_quote: str = ""
    grounded: bool | None = None


@dataclass
class Job:
    """``info_pack`` (D15 amendment 11-23, D26) is the recruiter's optional answer sheet for the
    CANDIDATE's questions — ``docs/job_info.md``, split into sections by ``##`` heading
    (``info_pack.split_sections``). Empty = the candidate-question feature is off. Optional and
    additive, so an older ``session.json`` without the key loads unchanged and the schema stays v1.
    It is never evidence about the candidate: the analysis and the report do not read it (D26).
    """

    title: str
    requirements: list[Requirement] = field(default_factory=list)
    raw_text: str = ""
    info_pack: str = ""


@dataclass
class Candidate:
    """Raw documents are stored as text; the loader reads them from ``docs/`` files."""

    display_name: str
    cv: str = ""
    cover_letter: str = ""
    previous_summary: str = ""


@dataclass
class Consent:
    """D18 / SI3: recording cannot start before this is filled."""

    informed_by: str = ""
    informed_at: str = ""  # ISO-8601
    method: str = ""  # e.g. "verbal at call start", "email 2026-09-01"
    candidate_agreed: bool = False

    @property
    def is_complete(self) -> bool:
        return bool(self.informed_by and self.informed_at and self.method and self.candidate_agreed)


@dataclass
class TranscriptLine:
    t_start: float
    t_end: float
    text: str
    speaker: Speaker = Speaker.UNKNOWN
    lang: str = ""
    provisional: bool = False


@dataclass
class AnswerSpan:
    """A saved answer: the transcript between the asked-mark and the save click (D16)."""

    t_start: float
    t_end: float
    lines: list[TranscriptLine] = field(default_factory=list)
    saved_at: str = ""  # ISO-8601 wall clock
    # #2378 (W7, D25 amendment 12-08; D15 note proposed — optional and additive, schema stays v1):
    # ``anchor_at`` = the ``t_start`` of the interviewer line the window started from (the line
    # the lexical matcher matched to the question, searched back from the click); None = the
    # window started at the click (fallback, or an older file). ``segments`` = the window's pieces
    # ``[[t_start, t_end], …]`` (each piece's first line start, last line end) when a re-ask after
    # another question's line reopened it; empty = one piece ``[t_start, t_end]``. ``lines`` holds only
    # the pieces' lines, so ``[t_start, t_end]`` is the outer bound, not the content.
    anchor_at: float | None = None
    segments: list[list[float]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines if not line.provisional)


@dataclass
class Question:
    id: str
    text: dict[str, str]  # language code → wording
    intent: str = ""
    expected_signals: list[str] = field(default_factory=list)
    requirement_ids: list[str] = field(default_factory=list)
    assesses_language: bool = False
    state: QuestionState = QuestionState.PENDING
    asked_at: float | None = None  # seconds into the recording of the last asked-mark
    answers: list[AnswerSpan] = field(default_factory=list)
    notes: str = ""
    # D15 amendment 11-24 (D29): True = tailored from a candidate's CV. Such a question is
    # candidate data: it lives only in that interview's bundle and is never saved into a template
    # (templates.save_template leaves it out) or into a job's job.json (D28).
    cv_tailored: bool = False
    # D15 note 11-25 (#2059): the language the interviewer ASKS this question in — one of the
    # session languages. "" = the default rule (``default_ask_language``). Optional and additive:
    # an older file without the key loads with "" and the schema stays v1.
    ask_language: str = ""
    # #2373 (W4a, D15/D29 notes proposed): the question's TYPE — one of ``QUESTION_KINDS``.
    # Optional and additive like ``ask_language``: an older bundle / template / job.json without
    # the key loads as ``DEFAULT_QUESTION_KIND`` ("experience" — every question drafted before
    # #2373 was asked under the past-experience rule). Schema stays v1. Kept a plain string so a
    # hand-edited unknown value still loads (``kind_or_default`` reads it as the default).
    kind: str = DEFAULT_QUESTION_KIND
    # #2378 (W7, D25 amendment 12-08; D15 note proposed): the asked-mark records its anchor.
    # ``asked_marks`` = every asked-mark click of the current ask (the first one is the one the
    # window is anchored on; a later one is a re-ask that extends the window, never restarts it);
    # a pending → asked mark starts a new list. ``asked_anchor_at`` = the ``t_start`` of the
    # interviewer line matched to the question near the first click, None = click fallback / not
    # found yet / an older file. ``asked_at`` keeps its meaning (the LAST mark). Optional and
    # additive: an older file loads with [] / None and its single ``asked_at`` is the first mark.
    asked_marks: list[float] = field(default_factory=list)
    asked_anchor_at: float | None = None

    def kind_or_default(self) -> str:
        """``kind`` when it is one of ``QUESTION_KINDS``, else ``DEFAULT_QUESTION_KIND``."""
        return self.kind if self.kind in QUESTION_KINDS else DEFAULT_QUESTION_KIND

    def wording(self, lang: str) -> str:
        """The question in ``lang``, falling back to any available wording."""
        if lang in self.text:
            return self.text[lang]
        return next(iter(self.text.values()), "")

    def default_ask_language(self, languages: Languages) -> str:
        """D15 note 11-25: the assessed language for a question with ``assesses_language`` (when
        the session assesses one), else the primary language."""
        if self.assesses_language and languages.assess_language in languages.codes():
            return str(languages.assess_language)
        return languages.primary

    def ask_in(self, languages: Languages) -> str:
        """The language the cockpit shows first: ``ask_language`` when it is a session language,
        else the default rule (a stale/hand-edited value never breaks the cockpit)."""
        if self.ask_language and self.ask_language in languages.codes():
            return self.ask_language
        return self.default_ask_language(languages)

    def wordings_for_asking(self, languages: Languages) -> list[tuple[str, str]]:
        """``(lang, wording)`` pairs, the ask-language first, then the other session languages,
        then any other wording the question carries. Languages without a wording are skipped."""
        order = [self.ask_in(languages), *languages.codes(), *self.text]
        out: list[tuple[str, str]] = []
        for lang in dict.fromkeys(order):
            if (self.text.get(lang) or "").strip():
                out.append((lang, self.text[lang]))
        return out


@dataclass
class PlanSection:
    """One timed block of the interview plan (D29): e.g. intro · experience · technical ·
    language check · candidate questions · close. ``question_ids`` gives the question order."""

    name: str
    minutes: int = 0
    question_ids: list[str] = field(default_factory=list)


@dataclass
class InterviewPlan:
    """D15 amendment 11-24 (D29): optional timed plan. ``target_minutes`` is the planned length;
    D29's validator (worker-side, at generation) checks the section minutes sum to it."""

    sections: list[PlanSection] = field(default_factory=list)
    target_minutes: int = 0

    @property
    def total_minutes(self) -> int:
        return sum(s.minutes for s in self.sections)


@dataclass
class Session:
    id: str
    created_at: str
    job: Job
    candidate: Candidate
    questions: list[Question] = field(default_factory=list)
    languages: Languages = field(default_factory=Languages)
    consent: Consent = field(default_factory=Consent)
    profile: Profile = Profile.LOCAL
    schema_version: int = SCHEMA_VERSION
    # D15 amendment 11-24 (D28/D29): both optional and additive — an older session.json without
    # the keys loads with these defaults and the schema stays v1.
    plan: InterviewPlan | None = None
    template_ref: str = ""  # provenance of the question set (a templates/<name>.json slug)

    def question(self, question_id: str) -> Question:
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(question_id)

    def counts(self) -> dict[str, int]:
        out = {state.value: 0 for state in QuestionState}
        for q in self.questions:
            out[q.state.value] += 1
        return out


# ── workspace job (D28, D15 amendment 11-24) ──────────────────────────────────────────────


@dataclass
class OfferDoc:
    """One job document dropped into ``jobs/<job>/offer/`` (D28 intake).

    ``name`` is the stored original; ``text_file`` the UTF-8 extracted text next to it (the same
    file for an ``.md``/``.txt`` original, ``<stem>.txt`` for a PDF/DOCX)."""

    name: str
    text_file: str
    kind: str = ""  # "pdf" | "docx" | "md" | "txt" | "pasted"
    chars: int = 0
    added_at: str = ""


@dataclass
class JobSpec:
    """``jobs/<job>/job.json`` (D28): the source a new interview bundle is created from.

    Holds no candidate data (D28): no CV text, no ``cv_tailored`` question, no answers."""

    title: str
    slug: str = ""
    languages: Languages = field(default_factory=Languages)
    requirements: list[Requirement] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    plan: InterviewPlan | None = None
    template_ref: str = ""
    offer_docs: list[OfferDoc] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    schema_version: int = SCHEMA_VERSION


# ── analysis (D17) ────────────────────────────────────────────────────────────────────────


@dataclass
class Evidence:
    """A verbatim transcript quote. The report writer verifies it exists (D17 / G2)."""

    quote: str
    t_start: float
    t_end: float
    speaker: Speaker = Speaker.CANDIDATE


@dataclass
class Contradiction:
    claim: str  # what the candidate said, paraphrased
    source_doc: str  # "cv" | "cover_letter" | "previous_summary" | "earlier_answer:<qid>"
    source_quote: str  # verbatim from the source document
    transcript_quote: Evidence
    severity: Severity = Severity.MEDIUM
    explanation: str = ""


@dataclass
class QuestionAnalysis:
    question_id: str
    summary: str = ""
    evidence: list[Evidence] = field(default_factory=list)
    contradictions: list[Contradiction] = field(default_factory=list)
    score: int | None = None  # 0–5, None when not_evidenced
    confidence: float = 0.0  # 0–1
    not_evidenced: bool = False
    interviewer_edit: str = ""  # SI2: the human's last word, shown above the model's text
    # #2015: question ids of the earlier_answer:<qid> docs this question was compared against
    # (answers whose span started EARLIER in the call, #2005), in call order. Ids only — never
    # answer text. Empty for the first answer and for a question with no answer span; an older
    # saved report without the key loads with the default.
    compared_answers: list[str] = field(default_factory=list)
    # #2026: the truncation signals (``ChatReply.truncation_signals``: "context",
    # "chars_per_token") that fired on ANY model call made for this question (first call and the
    # #999 second pass), first-seen order, deduped. Empty = no call was truncated; an older saved
    # report without the key loads with the default.
    truncation: list[str] = field(default_factory=list)
    # #2066 (opt-in DERIVE_UNSAVED_SPANS): True = the answer was read from a span DERIVED from the
    # asked-mark (to the line before the next asked-mark), not one saved live; ``derived_span`` is
    # its [t_start, t_end]. Its confidence is lowered and the report says so. Default False / [].
    derived: bool = False
    derived_span: list[float] = field(default_factory=list)


@dataclass
class RequirementCoverage:
    requirement_id: str
    coverage: Coverage = Coverage.NOT_PROBED
    evidence: list[Evidence] = field(default_factory=list)
    rationale: str = ""


@dataclass
class FitAssessment:
    coverage: list[RequirementCoverage] = field(default_factory=list)
    summary: str = ""
    weighted_score: float | None = None  # weighted share of must/nice requirements met, 0–1

    def compute_weighted_score(self, job: Job) -> float | None:
        """Deterministic: met=1, partial=0.5, unmet=0; not_probed is excluded from the denominator."""
        weight_by_id = {r.id: r.weight for r in job.requirements}
        num = den = 0.0
        for rc in self.coverage:
            if rc.coverage is Coverage.NOT_PROBED:
                continue
            w = weight_by_id.get(rc.requirement_id, 1.0)
            den += w
            num += w * {Coverage.MET: 1.0, Coverage.PARTIAL: 0.5, Coverage.UNMET: 0.0}[rc.coverage]
        self.weighted_score = None if den == 0 else round(num / den, 3)
        return self.weighted_score


@dataclass
class LanguageAssessment:
    language: str
    cefr_estimate: str = ""  # "A1".."C2" or ""
    observations: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    disclaimer: str = LANGUAGE_DISCLAIMER


@dataclass
class ProviderDisclosure:
    """SI1: what processed the data, written into every report."""

    profile: Profile
    stt_provider: str
    chat_provider: str
    stt_model: str = ""
    chat_model: str = ""
    data_left_machine: bool = False


@dataclass
class Report:
    session_id: str
    generated_at: str
    disclosure: ProviderDisclosure
    consent: Consent
    analyses: list[QuestionAnalysis] = field(default_factory=list)
    fit: FitAssessment = field(default_factory=FitAssessment)
    language: LanguageAssessment | None = None
    interviewer_summary: str = ""  # SI2: free-text human conclusion, never generated
    # #2007: rule → count of candidate lines the #1995 meta/tool-talk filter withheld from the
    # analysis. Counts only — the report must not re-quote what was withheld.
    withheld_meta_lines: dict[str, int] = field(default_factory=dict)
    # #2373: question id → its type (``Question.kind``), for the by-type grouping of the
    # findings. Empty (an older saved report) = the findings render ungrouped, as before.
    question_kinds: dict[str, str] = field(default_factory=dict)


# ── (de)serialisation ─────────────────────────────────────────────────────────────────────

T = TypeVar("T")


def to_dict(obj: Any) -> Any:
    """Dataclass → JSON-ready dict (enums become their values)."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_dict(v) for v in obj]
    return obj


def _build(tp: Any, value: Any) -> Any:
    """Rebuild ``value`` as type ``tp`` (dataclass, enum, list[...], dict[...], Optional[...])."""
    if value is None:
        return None
    origin = get_origin(tp)
    if origin is None:
        if isinstance(tp, type) and is_dataclass(tp):
            return from_dict(tp, value)
        if isinstance(tp, type) and issubclass(tp, Enum):
            return tp(value)
        return value
    args = get_args(tp)
    if origin is list:
        return [_build(args[0], v) for v in value]
    if origin is dict:
        return {k: _build(args[1], v) for k, v in value.items()}
    # Optional[X] / X | None → first non-None arg
    for arg in args:
        if arg is not type(None):
            return _build(arg, value)
    return value


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """JSON dict → dataclass; unknown keys are ignored, missing optional keys take defaults."""
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):  # type: ignore[arg-type]
        if f.name in data:
            kwargs[f.name] = _build(hints[f.name], data[f.name])
    return cls(**kwargs)


def dumps(obj: Any) -> str:
    return json.dumps(to_dict(obj), ensure_ascii=False, indent=2)


def loads(cls: type[T], text: str) -> T:
    return from_dict(cls, json.loads(text))


def save_json(obj: Any, path: Path) -> None:
    """Write-temp-then-rename so a crash never leaves a half-written session file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dumps(obj), encoding="utf-8")
    tmp.replace(path)


def load_json(cls: type[T], path: Path) -> T:
    return loads(cls, path.read_text(encoding="utf-8"))

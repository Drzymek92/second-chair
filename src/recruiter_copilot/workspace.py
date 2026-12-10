"""The recruiter's workspace folder, organised by job (D28), feeding interview prep (D29).

Layout (root = ``Settings.workspace_dir``: ``--workspace`` > ``SECOND_CHAIR_WORKSPACE`` > config >
``~/SecondChair``)::

    <root>/
        jobs/<job>/
            offer/                       # dropped job docs as uploaded + extracted UTF-8 text
                offer.pdf  offer.txt     # a PDF/DOCX keeps its original next to <stem>.txt
                notes.md                 # an .md/.txt original IS its text (stored as UTF-8)
            job.json                     # models.JobSpec: title, languages, requirements,
                                         # accepted questions, plan, template_ref, offer docs
            job_info.md                  # optional info pack (D26 answers, no candidate data)
            interviews/<YYYY-MM-DD>_<candidate>/   # one D15 session bundle per interview
                session.json  docs/cv.<ext> [docs/cv.txt]  docs/job_requirements.md
                docs/job_info.md  docs/cover_letter.<ext>  docs/previous_summary.<ext>
                cv_profile.json              # #2376: name/title read from the CV (suggestion)
                transcript.json  report_*.md|html  ...
        templates/<name>.json            # reusable question sets (templates.py, D29)

Candidate data lives ONLY under ``interviews/<…>/`` (D28): never in ``offer/``, ``job.json`` or
``templates/`` — ``save_job`` refuses a ``cv_tailored`` question — so a D18 purge of one interview
folder (``store.purge_bundle``) removes every trace of that candidate. An interview folder IS a
D15 bundle, so ``serve <dir>`` / ``analyse <dir>`` work on it unchanged.

Names are slugged (Polish letters ASCII-folded, lowercase ``[a-z0-9-]``, length-capped) and
collision-safe (``-2``, ``-3`` …); every folder name still passes ``store.check_session_id``.
Writes are temp + rename. No model call happens here (D29 generation is a separate step).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from datetime import date as date_cls
from datetime import datetime, timezone
from pathlib import Path

from .intake import TEXT_SUFFIXES, CvProfile, check_pasted, cv_profile, decode_text, extract_text
from .models import (
    Candidate,
    Job,
    JobSpec,
    Languages,
    OfferDoc,
    Question,
    QuestionState,
    Session,
    load_json,
    save_json,
)
from .session_lock import SessionLocked, live_owner
from .store import (
    DOCS_DIR,
    SESSION_FILE,
    BadSessionId,
    check_session_id,
    save_session,
)

JOBS_DIR = "jobs"
TEMPLATES_DIR = "templates"
OFFER_DIR = "offer"
INTERVIEWS_DIR = "interviews"
JOB_FILE = "job.json"
JOB_REQUIREMENTS_DOC = "job_requirements.md"  # folded into Session.job.raw_text (store.DOC_FIELDS)
# D28 note 11-25 (#2052): the job's optional info pack (D26 company/role answers — not candidate
# data) lives at ``jobs/<job>/job_info.md`` and is copied into each new interview's
# ``docs/job_info.md`` (``store.DOC_FIELDS`` folds it into ``Session.job.info_pack``).
JOB_INFO_FILE = "job_info.md"
INFO_DOC_STEM = "job_info"
# Candidate documents an interview may receive next to its CV (D15 docs; candidate data, so only
# under ``interviews/<…>/docs/``).
CANDIDATE_DOC_STEMS = ("cover_letter", "previous_summary")
# #2375: every candidate document the interview row shows (and can remove), the CV first
CANDIDATE_KINDS = ("cv", *CANDIDATE_DOC_STEMS)
# #2376: the name / current title read from the CV (``intake.cv_profile`` or the model fallback)
CV_PROFILE_FILE = "cv_profile.json"
_DOC_SUFFIXES = (".md", ".txt", ".pdf", ".docx")

SLUG_MAX = 48
_MAX_SUFFIX = 999

# Interview status (list_interviews): what the folder holds so far.
STATUS_NEW = "no transcript"
STATUS_TRANSCRIPT = "transcript"
STATUS_REPORT = "report"
# W6a (#2371): the state the Interviews / Candidates pages show (``interview_state``), in order
STATE_PREPARED = "prepared"
STATE_CONSENT = "consent recorded"
STATE_CAPTURED = "captured"
STATE_ANALYSED = "analysed"
INTERVIEW_STATES = (STATE_PREPARED, STATE_CONSENT, STATE_CAPTURED, STATE_ANALYSED)

# Letters NFKD does not decompose to ASCII (Polish ł, plus a few neighbours).
_FOLD = str.maketrans(
    {"ł": "l", "Ł": "L", "ß": "ss", "æ": "ae", "Æ": "AE", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D"}
)
_NON_SLUG = re.compile(r"[^a-z0-9]+")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class WorkspaceError(ValueError):
    """A workspace operation cannot proceed (missing job, bad date, candidate data in a job)."""


class JobNotFound(WorkspaceError, FileNotFoundError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── names ───────────────────────────────────────────────────────────────────────────────────


def slugify(text: str, max_len: int = SLUG_MAX, fallback: str = "item") -> str:
    """ASCII-fold (ł→l, ą→a …), lowercase, ``[a-z0-9-]`` only, capped at ``max_len``."""
    folded = unicodedata.normalize("NFKD", text.translate(_FOLD))
    ascii_text = folded.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_SLUG.sub("-", ascii_text).strip("-")
    slug = slug[:max_len].rstrip("-")
    return slug or fallback


def _with_suffix(base: str, n: int, max_len: int) -> str:
    if n == 1:
        return base
    tail = f"-{n}"
    return base[: max_len - len(tail)].rstrip("-") + tail


def _unique_dir(parent: Path, base: str, max_len: int) -> Path:
    """Create and return ``parent/base`` or the first free ``base-2``, ``base-3`` …"""
    parent.mkdir(parents=True, exist_ok=True)
    for n in range(1, _MAX_SUFFIX + 1):
        candidate = parent / _with_suffix(base, n, max_len)
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise WorkspaceError(f"no free name for {base!r} in {parent}")


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ── workspace + jobs ────────────────────────────────────────────────────────────────────────


def init_workspace(root: Path) -> Path:
    """Create ``jobs/`` and ``templates/`` under ``root`` (idempotent). Returns the root."""
    root = Path(root).expanduser()
    (root / JOBS_DIR).mkdir(parents=True, exist_ok=True)
    (root / TEMPLATES_DIR).mkdir(parents=True, exist_ok=True)
    return root


def job_path(root: Path, slug: str) -> Path:
    """The folder of job ``slug``; raises ``BadSessionId`` for an unsafe name, ``JobNotFound``."""
    try:
        check_session_id(slug)
    except BadSessionId as e:
        raise BadSessionId(f"invalid job name {slug!r}") from e
    folder = Path(root).expanduser() / JOBS_DIR / slug
    if not (folder / JOB_FILE).is_file():
        raise JobNotFound(f"no job {slug!r} in {Path(root) / JOBS_DIR}")
    return folder


def load_job(job_dir: Path) -> JobSpec:
    path = Path(job_dir) / JOB_FILE
    if not path.is_file():
        raise JobNotFound(str(path))
    return load_json(JobSpec, path)


def save_job(job_dir: Path, spec: JobSpec) -> Path:
    """Atomic write of ``job.json``. Refuses candidate data (D28): no ``cv_tailored`` question."""
    tailored = [q.id for q in spec.questions if q.cv_tailored]
    if tailored:
        raise WorkspaceError(
            f"job.json holds no candidate data (D28): cv_tailored question(s) {tailored} belong "
            "in the interview bundle — rewrite and unmark them to keep them in the job"
        )
    spec.updated_at = now_iso()
    path = Path(job_dir) / JOB_FILE
    save_json(spec, path)
    return path


def create_job(root: Path, title: str, languages: Languages | None = None) -> Path:
    """New ``jobs/<slug>/`` with ``offer/``, ``interviews/`` and a fresh ``job.json``."""
    if not title.strip():
        raise WorkspaceError("a job needs a title")
    root = init_workspace(root)
    folder = _unique_dir(root / JOBS_DIR, slugify(title, fallback="job"), SLUG_MAX)
    (folder / OFFER_DIR).mkdir()
    (folder / INTERVIEWS_DIR).mkdir()
    stamp = now_iso()
    spec = JobSpec(
        title=title.strip(),
        slug=folder.name,
        languages=copy.deepcopy(languages) if languages else Languages(),
        created_at=stamp,
        updated_at=stamp,
    )
    save_job(folder, spec)
    return folder


# ── documents (D28 intake) ──────────────────────────────────────────────────────────────────


def _free_doc_name(dest: Path, stem: str, suffix: str) -> tuple[str, str]:
    """(stored name, text-file name), both free in ``dest``."""
    for n in range(1, _MAX_SUFFIX + 1):
        unique_stem = _with_suffix(stem, n, SLUG_MAX)
        name = unique_stem + suffix
        text_name = name if suffix in TEXT_SUFFIXES else f"{unique_stem}.txt"
        if not (dest / name).exists() and not (dest / text_name).exists():
            return name, text_name
    raise WorkspaceError(f"no free name for {stem}{suffix} in {dest}")


def _kind(suffix: str) -> str:
    return suffix.lstrip(".")


def store_document(dest: Path, src: Path, stem: str | None = None) -> OfferDoc:
    """Copy ``src`` into ``dest`` (original kept) with its extracted UTF-8 text alongside.

    A PDF/DOCX is copied byte-for-byte and its text written to ``<stem>.txt`` (so a CV stored as
    ``cv.pdf`` gets the ``cv.txt`` that ``store.load_session`` folds in); an ``.md``/``.txt``
    original is its own text (re-encoded to UTF-8 when it was cp1250). Raises ``IntakeError``
    before anything is written when the document is unusable."""
    src = Path(src)
    text = extract_text(src)  # validates type, size, emptiness, scanned PDF
    suffix = src.suffix.lower()
    dest.mkdir(parents=True, exist_ok=True)
    name, text_name = _free_doc_name(dest, stem or slugify(src.stem, fallback="doc"), suffix)
    if suffix in TEXT_SUFFIXES:
        _write_text_atomic(dest / name, decode_text(src.read_bytes()))
    else:
        tmp = dest / f"{name}.tmp"
        shutil.copyfile(src, tmp)
        tmp.replace(dest / name)
        _write_text_atomic(dest / text_name, text)
    return OfferDoc(name=name, text_file=text_name, kind=_kind(suffix), chars=len(text))


def add_offer_docs(
    job_dir: Path, files: list[Path] | tuple[Path, ...] = (), pasted_text: str | None = None
) -> list[OfferDoc]:
    """Drop job documents into ``offer/`` and record them in ``job.json``.

    Every file (and the pasted text) is validated first, so one bad document stores nothing."""
    job_dir = Path(job_dir)
    spec = load_job(job_dir)
    for f in files:
        extract_text(Path(f))
    pasted = check_pasted(pasted_text) if pasted_text is not None else None
    dest = job_dir / OFFER_DIR
    added: list[OfferDoc] = []
    stamp = now_iso()
    for f in files:
        doc = store_document(dest, Path(f))
        doc.added_at = stamp
        added.append(doc)
    if pasted is not None:
        dest.mkdir(parents=True, exist_ok=True)
        name, _ = _free_doc_name(dest, "pasted", ".txt")
        _write_text_atomic(dest / name, pasted)
        added.append(
            OfferDoc(name=name, text_file=name, kind="pasted", chars=len(pasted), added_at=stamp)
        )
    spec.offer_docs.extend(added)
    save_job(job_dir, spec)
    return added


class DocumentNotFound(WorkspaceError, FileNotFoundError):
    """#2375: the document to remove is not there (the route answers 404)."""


_NO_DOC = {  # ui_i18n has the Polish form of each
    "cv": "this interview has no CV",
    "cover_letter": "this interview has no cover letter",
    "previous_summary": "this interview has no previous summary",
}


def _single_name(name: str) -> bool:
    return bool(name) and Path(name).name == name and not name.startswith(".") and ".." not in name


def remove_offer_doc(job_dir: Path, name: str) -> OfferDoc:
    """#2375: remove one offer document — its stored original, its extracted text and its entry
    in ``job.json`` — so ``offer_text`` (what prep and a NEW interview's
    ``docs/job_requirements.md`` read) no longer has it. Existing interviews keep the job text
    they were created with (their own copy). ``DocumentNotFound`` when ``job.json`` lists no such
    document."""
    job_dir = Path(job_dir)
    spec = load_job(job_dir)
    hit = next((d for d in spec.offer_docs if d.name == name), None)
    if hit is None or not _single_name(name):
        raise DocumentNotFound(f"no offer document {name!r} in this job")
    spec.offer_docs = [d for d in spec.offer_docs if d is not hit]
    save_job(job_dir, spec)  # the listing first: a half-removed file is never still listed
    for fname in {hit.name, hit.text_file}:
        path = job_dir / OFFER_DIR / fname
        if _single_name(fname) and path.is_file() and not path.is_symlink():
            path.unlink()
    return hit


def offer_doc_text(job_dir: Path, doc: OfferDoc) -> str:
    """One offer document's extracted text ("" when its text file is gone)."""
    path = Path(job_dir) / OFFER_DIR / doc.text_file
    return (
        path.read_text(encoding="utf-8") if _single_name(doc.text_file) and path.is_file() else ""
    )


def offer_text(job_dir: Path) -> str:
    """All offer documents' text, in drop order, each under a ``## <name>`` heading."""
    job_dir = Path(job_dir)
    parts: list[str] = []
    for doc in load_job(job_dir).offer_docs:
        path = job_dir / OFFER_DIR / doc.text_file
        if path.is_file():
            parts.append(f"## {doc.name}\n\n{path.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(parts)


# ── the job's info pack (D26 answers; D28 note 11-25) ───────────────────────────────────────


def job_info_text(job_dir: Path) -> str:
    """The job's info pack (``jobs/<job>/job_info.md``), or "" when it has none."""
    path = Path(job_dir) / JOB_INFO_FILE
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def set_job_info(job_dir: Path, src: Path | None = None, pasted_text: str | None = None) -> str:
    """Store (or replace) the job's info pack from a dropped file (MD/TXT/DOCX/PDF, via intake) or
    pasted text. The text is validated first (``IntakeError``: nothing changes). Returns it."""
    job_dir = Path(job_dir)
    load_job(job_dir)  # a real job
    if (src is None) == (pasted_text is None):
        raise WorkspaceError("give the info pack as one file or as pasted text")
    # #2067: a DOCX's Word headings become the pack's "## " sections
    text = (
        extract_text(Path(src), headings=True)
        if src is not None
        else check_pasted(str(pasted_text))
    )
    _write_text_atomic(job_dir / JOB_INFO_FILE, text.strip() + "\n")
    return text


def remove_job_info(job_dir: Path) -> bool:
    """Remove the job's info pack; True when there was one. Interviews keep their copies."""
    path = Path(job_dir) / JOB_INFO_FILE
    if not path.is_file():
        return False
    path.unlink()
    return True


def copy_job_info(job_dir: Path, interview_dir: Path) -> bool:
    """Make the interview's ``docs/job_info.md`` the job's current info pack (a job without one →
    the interview's copy is removed). A pack value folded into ``session.json`` by a cockpit run
    is cleared, so the file is what the cockpit reads next. True when a pack was copied."""
    text = job_info_text(job_dir)
    docs = Path(interview_dir) / DOCS_DIR
    docs.mkdir(parents=True, exist_ok=True)
    for old in _doc_files(docs, INFO_DOC_STEM):
        old.unlink()
    if text:
        _write_text_atomic(docs / f"{INFO_DOC_STEM}.md", text)
    _clear_folded(Path(interview_dir), "job", "info_pack")
    return bool(text)


def interview_info_text(interview_dir: Path) -> str:
    path = Path(interview_dir) / DOCS_DIR / f"{INFO_DOC_STEM}.md"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


# ── candidate documents beside the CV (D15 docs; D28 note 11-25) ────────────────────────────


def _doc_files(docs: Path, stem: str) -> list[Path]:
    return [docs / f"{stem}{s}" for s in _DOC_SUFFIXES if (docs / f"{stem}{s}").is_file()]


def _clear_folded(interview_dir: Path, obj_name: str, field_name: str) -> None:
    """A cockpit run saves the bundle with its docs folded in; clear that copy of one field so the
    replaced document (the file) is what loads next."""
    path = interview_dir / SESSION_FILE
    if not path.is_file():
        return
    session = load_json(Session, path)
    obj = getattr(session, obj_name)
    if getattr(obj, field_name):
        setattr(obj, field_name, "")
        save_session(session, interview_dir)


def has_document(interview_dir: Path, stem: str) -> bool:
    return bool(_doc_files(Path(interview_dir) / DOCS_DIR, stem))


def set_candidate_doc(interview_dir: Path, kind: str, src: Path) -> OfferDoc:
    """Add or replace the interview's cover letter / previous-conversation summary. The document
    is read first (``IntakeError``: the old one stays); then the old files go and the new one is
    stored as ``docs/<kind>.<ext>`` (+ ``<kind>.txt`` for a PDF/DOCX)."""
    if kind not in CANDIDATE_DOC_STEMS:
        raise WorkspaceError(f"unknown document kind {kind!r}")
    extract_text(Path(src))  # refused → nothing changes
    docs = Path(interview_dir) / DOCS_DIR
    docs.mkdir(parents=True, exist_ok=True)
    for old in _doc_files(docs, kind):
        old.unlink()
    doc = store_document(docs, Path(src), stem=kind)
    _clear_folded(Path(interview_dir), "candidate", kind)
    return doc


def candidate_doc_name(interview_dir: Path, kind: str) -> str:
    """The stored original of one candidate document (``cv.pdf``, ``cover_letter.md`` …), or ""."""
    files = _doc_files(Path(interview_dir) / DOCS_DIR, kind)
    originals = [p for p in files if p.suffix != ".txt"] or files
    return originals[0].name if originals else ""


def remove_candidate_doc(interview_dir: Path, kind: str) -> list[str]:
    """#2375: remove the interview's CV / cover letter / previous summary — the original and its
    extracted text — and the copy a cockpit run folded into ``session.json``, so prep and the
    cockpit no longer read it. Removing the CV also drops the name/title read from it (#2376).
    Accepted CV questions stay (the recruiter accepted them); a pending CV draft stays for the
    recruiter to discard. Returns the removed file names; ``DocumentNotFound`` when none."""
    if kind not in CANDIDATE_KINDS:
        raise WorkspaceError(f"unknown document kind {kind!r}")
    interview_dir = Path(interview_dir)
    files = _doc_files(interview_dir / DOCS_DIR, kind)
    if not files:
        raise DocumentNotFound(_NO_DOC[kind])
    for p in files:
        p.unlink()
    _clear_folded(interview_dir, "candidate", kind)
    removed = [p.name for p in files]
    if kind == "cv":
        profile = interview_dir / CV_PROFILE_FILE
        if profile.is_file():
            profile.unlink()
            removed.append(CV_PROFILE_FILE)
    return removed


# ── #2376: the name/title read from the CV (a suggestion, D29) ──────────────────────────────


def save_cv_profile(interview_dir: Path, profile: CvProfile) -> None:
    """Keep what was read from the CV next to the bundle (candidate data: only under
    ``interviews/<…>/``, so a purge removes it, D18/D28). An empty profile removes the file."""
    path = Path(interview_dir) / CV_PROFILE_FILE
    if not profile.found:
        if path.is_file():
            path.unlink()
        return
    _write_text_atomic(path, json.dumps(profile.as_dict(), ensure_ascii=False) + "\n")


def load_cv_profile(interview_dir: Path) -> CvProfile:
    path = Path(interview_dir) / CV_PROFILE_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CvProfile()
    if not isinstance(raw, dict):
        return CvProfile()
    val = {
        k: raw.get(k) if isinstance(raw.get(k), str) else "" for k in ("name", "title", "source")
    }
    return CvProfile(val["name"][:120], val["title"][:120], val["source"][:20])


def interview_cv_text(interview_dir: Path) -> str:
    """The CV's extracted text as stored (``docs/cv.txt`` or ``cv.md``), "" without a CV."""
    docs = Path(interview_dir) / DOCS_DIR
    for name in ("cv.txt", "cv.md"):
        if (docs / name).is_file():
            return (docs / name).read_text(encoding="utf-8")
    return ""


# ── interviews ──────────────────────────────────────────────────────────────────────────────


def fresh_question(q: Question) -> Question:
    """A copy with live state reset: pending, never asked, no answers, no notes (D16) — and no
    asked-marks / answer anchor (W7, #2378: they are live state of the ask, like ``asked_at``)."""
    out = copy.deepcopy(q)
    out.state = QuestionState.PENDING
    out.asked_at = None
    out.asked_marks = []
    out.asked_anchor_at = None
    out.answers = []
    out.notes = ""
    return out


def _parse_date(value: str | date_cls | None) -> str:
    if value is None:
        return date_cls.today().isoformat()
    if isinstance(value, date_cls):
        return value.isoformat()
    if not _DATE.match(value):
        raise WorkspaceError(f"date {value!r} must be YYYY-MM-DD")
    try:
        return date_cls.fromisoformat(value).isoformat()
    except ValueError as e:
        raise WorkspaceError(f"date {value!r} is not a calendar date") from e


def interview_folder_name(day: str, candidate_name: str) -> str:
    """``<YYYY-MM-DD>_<candidate-slug>`` — how a new interview's folder is named (and a renamed
    one re-named, W6a), before any ``-2`` collision suffix."""
    return f"{day}_{slugify(candidate_name, fallback='candidate')}"


def create_interview(
    job_dir: Path,
    candidate_name: str,
    date: str | date_cls | None = None,
    cv_file: Path | None = None,
    candidate_docs: dict[str, Path] | None = None,
    cv_hint: CvProfile | None = None,
) -> Path:
    """New D15 bundle ``interviews/<YYYY-MM-DD>_<candidate-slug>/`` built from ``job.json``.

    Copies the job's requirements, languages, plan and ``template_ref`` and its questions with
    state reset; the offer text goes to ``docs/job_requirements.md``; the job's info pack (when it
    has one) to ``docs/job_info.md``; the CV (optional) to ``docs/cv.<ext>`` (+ ``docs/cv.txt`` for
    a PDF/DOCX) and the name/title read from it to ``cv_profile.json`` (#2376);
    ``candidate_docs`` (``cover_letter`` / ``previous_summary`` → file) next to it.
    Every document is read BEFORE the folder exists, so a refused one creates nothing. Consent is
    left empty — the cockpit stays gated until it is filled (D18). Returns the bundle folder."""
    job_dir = Path(job_dir)
    if not candidate_name.strip():
        raise WorkspaceError("an interview needs a candidate name")
    spec = load_job(job_dir)
    day = _parse_date(date)
    extra = dict(candidate_docs or {})
    for kind in extra:
        if kind not in CANDIDATE_DOC_STEMS:
            raise WorkspaceError(f"unknown document kind {kind!r}")
    if cv_file is not None:
        extract_text(Path(cv_file))  # fail before any folder exists
    for path in extra.values():
        extract_text(Path(path))
    max_len = len(day) + 1 + SLUG_MAX
    base = interview_folder_name(day, candidate_name)
    folder = _unique_dir(job_dir / INTERVIEWS_DIR, base, max_len)
    try:
        check_session_id(folder.name)
        docs = folder / DOCS_DIR
        docs.mkdir()
        if cv_file is not None:
            store_document(docs, Path(cv_file), stem="cv")
            # #2376: the name/title read from the CV; ``cv_hint`` (a model fallback the page ran
            # when the rules found nothing) is used only when the rules still find nothing
            profile = cv_profile(interview_cv_text(folder))
            save_cv_profile(folder, profile if profile.found else (cv_hint or CvProfile()))
        for kind, path in extra.items():
            store_document(docs, Path(path), stem=kind)
        job_text = offer_text(job_dir)
        if job_text:
            _write_text_atomic(docs / JOB_REQUIREMENTS_DOC, job_text + "\n")
        info = job_info_text(job_dir)
        if info:
            _write_text_atomic(docs / f"{INFO_DOC_STEM}.md", info)
        session = Session(
            id=folder.name,
            created_at=now_iso(),
            job=Job(title=spec.title, requirements=copy.deepcopy(spec.requirements)),
            candidate=Candidate(display_name=candidate_name.strip()),
            questions=[fresh_question(q) for q in spec.questions],
            languages=copy.deepcopy(spec.languages),
            plan=copy.deepcopy(spec.plan),
            template_ref=spec.template_ref,
        )
        save_session(session, folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # only the folder created above
        raise
    return folder


# ── W6a (#2371): rename an interview (the candidate's display name + the bundle folder) ───────


class InterviewExists(WorkspaceError, FileExistsError):
    """The renamed interview's folder name is already taken in this job (the route answers 409)."""


def _folder_day(folder: Path, session: Session) -> str:
    """The date part a renamed folder keeps: its own ``YYYY-MM-DD_`` prefix, else the day the
    bundle was created, else today."""
    head = folder.name[:10]
    for value in (head if folder.name[10:11] == "_" else "", session.created_at[:10]):
        if _DATE.match(value):
            try:
                return date_cls.fromisoformat(value).isoformat()
            except ValueError:
                continue
    return date_cls.today().isoformat()


def rename_interview(folder: Path, candidate_name: str) -> Path:
    """Rename one interview: ``session.json``'s candidate display name (and ``id``, which names the
    folder) AND the bundle folder, re-slugged the way ``create_interview`` names a new one (the
    date part kept). Returns the (new) folder.

    - Refused (``SessionLocked``) while a live cockpit holds ``.serve.lock`` — purge's guard.
    - Refused (``InterviewExists``) when the target folder exists: no ``-2`` suffix, no merge.
    - One ``os.rename`` within ``interviews/`` (atomic on one filesystem; never copy + delete, SI3),
      so the CV, consent, ``live.db``, audio, transcript and reports move together and the report
      URLs (built from the folder name) resolve. ``job.json`` names no interview folder.
    - The consent record is NOT touched (D18: it records what happened, old spelling included);
      an existing report keeps the name it was written with."""
    folder = Path(folder)
    name = candidate_name.strip()
    if not name:
        raise WorkspaceError("an interview needs a candidate name")
    if folder.is_symlink() or not (folder / SESSION_FILE).is_file():
        raise WorkspaceError(f"{folder.name} is not an interview folder")
    owner = live_owner(folder)
    if owner is not None:
        raise SessionLocked(
            f"{folder.name} is being served by a cockpit (PID {owner.get('pid')}) — stop the "
            "cockpit, then rename"
        )
    session = load_json(Session, folder / SESSION_FILE)  # as stored: no docs folded in
    target = folder.parent / interview_folder_name(_folder_day(folder, session), name)
    check_session_id(target.name)
    moved = target.name != folder.name
    if moved:
        if target.exists() or target.is_symlink():
            raise InterviewExists(
                f"an interview folder {target.name!r} already exists in this job — pick "
                "another name"
            )
        os.rename(folder, target)  # same parent: atomic; never a copy (SI3)
    try:
        session.candidate.display_name = name
        session.id = target.name
        save_session(session, target)
    except BaseException:
        if moved:
            os.rename(target, folder)  # put the folder back as it was
        raise
    return target


# ── listings ────────────────────────────────────────────────────────────────────────────────


@dataclass
class InterviewListing:
    name: str
    path: Path
    status: str  # STATUS_NEW | STATUS_TRANSCRIPT | STATUS_REPORT
    reports: list[Path] = field(default_factory=list)


@dataclass
class JobListing:
    slug: str
    title: str
    path: Path
    questions: int
    offer_docs: int
    interviews: int


def _reports_in(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.glob("report_*") if p.is_file() and p.suffix in {".md", ".html"}
    )


def interview_status(folder: Path) -> str:
    if _reports_in(folder):
        return STATUS_REPORT
    if (folder / "transcript.json").is_file() or (folder / "transcript.txt").is_file():
        return STATUS_TRANSCRIPT
    return STATUS_NEW


def interview_state(folder: Path, consent_complete: bool) -> str:
    """W6a: how far one interview got (the Interviews / Candidates pages) — the furthest step
    its folder shows: a report → analysed; a transcript → captured; a complete consent record →
    consent recorded; else prepared. Read from the files, never stored."""
    status = interview_status(folder)
    if status == STATUS_REPORT:
        return STATE_ANALYSED
    if status == STATUS_TRANSCRIPT:
        return STATE_CAPTURED
    return STATE_CONSENT if consent_complete else STATE_PREPARED


# ── W6b (#2380): housekeeping — which interviews look abandoned ─────────────────────────────
KEPT_AUDIO_DIR = "audio"  # = live.KEPT_AUDIO_DIR (#2053; not imported: live pulls the audio stack)


def transcript_lines(folder: Path) -> int | None:
    """How many lines the interview's transcript holds: ``transcript.json``'s ``lines`` (a
    ``transcript.txt`` alone: its non-empty lines), 0 with no transcript, None when a transcript
    is there but cannot be read (then nothing calls the interview abandoned)."""
    js, txt = Path(folder) / "transcript.json", Path(folder) / "transcript.txt"
    try:
        if js.is_file():
            data = json.loads(js.read_text(encoding="utf-8"))
            lines = data.get("lines", []) if isinstance(data, dict) else None
            return len(lines) if isinstance(lines, list) else None
        if txt.is_file():
            return sum(1 for line in txt.read_text(encoding="utf-8").splitlines() if line.strip())
    except (OSError, ValueError):
        return None
    return 0


def has_kept_audio(folder: Path) -> bool:
    """A live capture's kept recording (#2053 ``audio/<role>_<UTC>.wav``) is in the folder."""
    audio = Path(folder) / KEPT_AUDIO_DIR
    return audio.is_dir() and any(p.is_file() for p in audio.iterdir())


def interview_day(folder: Path, created_at: str = "") -> date_cls | None:
    """The interview's date: its folder name's ``YYYY-MM-DD``, else ``created_at``'s day."""
    for text in (Path(folder).name[:10], (created_at or "")[:10]):
        if _DATE.match(text):
            try:
                return date_cls.fromisoformat(text)
            except ValueError:
                continue
    return None


def is_abandoned(
    folder: Path,
    *,
    live: bool,
    today: date_cls,
    max_lines: int,
    after_days: int,
    created_at: str = "",
) -> bool:
    """W6b (#2380): an interview that never really happened — offered for a user-confirmed
    Delete…, never deleted by code. True when ALL hold: no live cockpit (``live``: a live
    ``.serve.lock`` or a running child), no kept audio, no report, fewer than ``max_lines``
    transcript lines (none counts as 0; an unreadable transcript never qualifies), and its date
    at least ``after_days`` days before ``today`` (an interview prepared for today or later is
    just prepared, not abandoned)."""
    if live or has_kept_audio(folder) or _reports_in(Path(folder)):
        return False
    lines = transcript_lines(folder)
    if lines is None or lines >= max_lines:
        return False
    day = interview_day(folder, created_at)
    return day is not None and (today - day).days >= after_days


def folder_file_count(folder: Path) -> int:
    """How many files a purge of ``folder`` removes (``store.purge_bundle`` takes every one)."""
    return sum(1 for p in Path(folder).rglob("*") if p.is_file())


def list_interviews(job_dir: Path) -> list[InterviewListing]:
    base = Path(job_dir) / INTERVIEWS_DIR
    if not base.is_dir():
        return []
    return [
        InterviewListing(p.name, p, interview_status(p), _reports_in(p))
        for p in sorted(base.iterdir())
        if (p / SESSION_FILE).is_file()
    ]


def list_jobs(root: Path) -> list[JobListing]:
    base = Path(root).expanduser() / JOBS_DIR
    if not base.is_dir():
        return []
    out: list[JobListing] = []
    for p in sorted(base.iterdir()):
        if not (p / JOB_FILE).is_file():
            continue
        spec = load_job(p)
        out.append(
            JobListing(
                slug=p.name,
                title=spec.title,
                path=p,
                questions=len(spec.questions),
                offer_docs=len(spec.offer_docs),
                interviews=len(list_interviews(p)),
            )
        )
    return out


def list_reports(root: Path) -> list[Path]:
    """Every ``report_*.html|md`` under ``jobs/*/interviews/*/``, sorted by path."""
    out: list[Path] = []
    for job in list_jobs(root):
        for interview in list_interviews(job.path):
            out.extend(interview.reports)
    return sorted(out)

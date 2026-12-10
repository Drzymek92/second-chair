"""Document intake for the workspace (D28): PDF, DOCX, MD/TXT or pasted text → plain text.

``extract_text(path)`` is the one entry point. It never guesses: an unknown type, an empty result,
an oversized file, or a PDF with no text layer each raise ``IntakeError`` with a message the
recruiter can act on — a scanned PDF is refused ("paste the text instead"); there is no OCR (D28).

- ``.pdf``  — pypdf, every page's text layer joined by blank lines.
- ``.docx`` — python-docx: body paragraphs in order, then each table's cells row by row (a merged
  cell repeated across a row is kept once).
- ``.md`` / ``.txt`` — UTF-8 (a BOM is dropped), falling back to cp1250 for a file saved by a
  Polish-locale Windows editor.

Callers keep the original file and write the extracted UTF-8 text next to it
(``workspace.store_document``); the text is what D29 prep drafts from. Nothing here leaves the
machine (SI1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024  # 10 MB — a job offer or CV is far smaller; bigger is a mistake
TEXT_SUFFIXES = (".md", ".txt")
SUPPORTED_SUFFIXES = (".pdf", ".docx", *TEXT_SUFFIXES)
FALLBACK_ENCODING = "cp1250"  # Polish Windows (ANSI) code page

SCANNED_PDF_MESSAGE = "scanned PDF — no text layer; paste the text instead"
# #2067: Word paragraph styles read as an info-pack "## " heading (python-docx names, lowercased;
# a Polish Word file stores the same built-in names)
DOCX_HEADING_STYLES = frozenset({"title", "heading 1", "heading 2"})


class IntakeError(ValueError):
    """A document cannot be turned into text (type, size, empty, scanned PDF, unreadable)."""


def check_size(size: int, label: str, max_bytes: int = MAX_BYTES) -> None:
    if size > max_bytes:
        raise IntakeError(
            f"{label} is {size / 1_048_576:.1f} MB — the limit is "
            f"{max_bytes / 1_048_576:.0f} MB; split it or paste the relevant text"
        )


def decode_text(data: bytes) -> str:
    """UTF-8 first (BOM dropped), then cp1250. Raises ``IntakeError`` when neither decodes."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return data.decode(FALLBACK_ENCODING)
    except UnicodeDecodeError as e:
        raise IntakeError("text file is neither UTF-8 nor cp1250 — re-save it as UTF-8") from e


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader  # noqa: PLC0415 — only PDF intake pays for the import

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IntakeError(f"{path.name}: the PDF is password-protected — paste the text")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except IntakeError:
        raise
    except Exception as e:  # noqa: BLE001 — any parser failure means "not a readable PDF"
        raise IntakeError(f"{path.name}: not a readable PDF ({e})") from e
    text = "\n\n".join(p for p in pages if p)
    if not text.strip():
        raise IntakeError(f"{path.name}: {SCANNED_PDF_MESSAGE}")
    return text


def _row_lines(table: object) -> list[str]:
    lines: list[str] = []
    for row in table.rows:  # type: ignore[attr-defined]
        cells: list[str] = []
        for cell in row.cells:
            text = cell.text.strip()
            if text and (not cells or cells[-1] != text):  # merged cells repeat
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def _style_name(paragraph: object) -> str:
    style = getattr(paragraph, "style", None)
    return (getattr(style, "name", "") or "").strip().lower()


def _docx_text(path: Path, headings: bool = False) -> str:
    import docx  # noqa: PLC0415 — python-docx
    from docx.table import Table  # noqa: PLC0415

    try:
        document = docx.Document(str(path))
    except Exception as e:  # noqa: BLE001 — zip, OPC and XML errors all mean "unreadable"
        raise IntakeError(f"{path.name}: not a readable DOCX ({e})") from e
    if not headings:
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            parts += _row_lines(table)
        return "\n".join(parts)
    # #2067 (info pack, D26): a paragraph in a Word heading style becomes a "## " line, so the
    # cockpit can split the pack into sections; body and tables stay in document order.
    parts = []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            parts += _row_lines(block)
            continue
        text = block.text.strip()
        if not text:
            continue
        if _style_name(block) in DOCX_HEADING_STYLES:
            parts += ["", f"## {text}"] if parts else [f"## {text}"]
        else:
            parts.append(block.text)
    return "\n".join(parts)


def extract_text(path: Path, max_bytes: int = MAX_BYTES, *, headings: bool = False) -> str:
    """The document's text. Raises ``IntakeError`` (never returns an empty string).

    ``headings`` (#2067, the job's info pack): a DOCX paragraph in a ``Title`` / ``Heading 1`` /
    ``Heading 2`` style is written as a ``## `` line (other types are unchanged: a PDF keeps no
    headings — the page says so)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IntakeError(
            f"{path.name}: unsupported type {suffix or '(none)'} — use PDF, DOCX, MD or TXT, "
            "or paste the text"
        )
    if not path.is_file():
        raise IntakeError(f"{path}: no such file")
    check_size(path.stat().st_size, path.name, max_bytes)
    if suffix == ".pdf":
        text = _pdf_text(path)
    elif suffix == ".docx":
        text = _docx_text(path, headings=headings)
    else:
        text = decode_text(path.read_bytes())
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise IntakeError(f"{path.name}: no text found in the document")
    return text


def check_pasted(text: str, max_bytes: int = MAX_BYTES) -> str:
    """Validate pasted text the same way a file is validated (size, non-empty)."""
    check_size(len(text.encode("utf-8")), "pasted text", max_bytes)
    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise IntakeError("pasted text is empty")
    return text


# ── #2375: does an offer document look like a CV? (a warning, never a silent move) ─────────────
# Field test 12-01 (F5): a candidate's CV was dropped into the job's offer zone, so it sat in
# ``offer/`` and fed every interview's job text. The check is deterministic (no model) and only
# WARNS: the recruiter decides. Cues, each weighed, against offer markers:
#  - a CV section heading on its own line (strong: Experience / Education / Doświadczenie /
#    Wykształcenie …; weak: Skills / Languages / Umiejętności …) — offers rarely put these on a
#    line of their own (they say Requirements / Wymagania);
#  - a personal header: an e-mail or phone number in the first lines, a linkedin.com/in/ link;
#  - a "Curriculum Vitae" / "Życiorys" / "Resume" / "CV" title line at the top;
#  - two or more job date ranges ("2019 – 2023", "03.2021 – obecnie");
#  - a FIRST-PERSON consent clause ("Wyrażam zgodę na przetwarzanie moich danych …") — unless the
#    text asks for it ("prosimy o … klauzul…"), which is how a Polish offer quotes it.
# Warn when the CV score is ≥ 4 AND beats the offer markers by ≥ 2. Measured on the synthetic
# set in tests/test_cv_signals.py (PL + EN) — the counts are stated there.

_STRONG_CV_HEADINGS = frozenset(
    {
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "career history",
        "education",
        "education and training",
        "personal information",
        "personal details",
        "interests",
        "hobbies",
        "references",
        "certifications",
        "doświadczenie",
        "doświadczenie zawodowe",
        "przebieg pracy",
        "przebieg kariery",
        "historia zatrudnienia",
        "wykształcenie",
        "edukacja",
        "dane osobowe",
        "o mnie",
        "zainteresowania",
        "certyfikaty",
    }
)
_WEAK_CV_HEADINGS = frozenset(
    {
        "skills",
        "technical skills",
        "key skills",
        "languages",
        "profile",
        "professional summary",
        "summary",
        "projects",
        "courses",
        "contact",
        "umiejętności",
        "kompetencje",
        "języki",
        "języki obce",
        "znajomość języków",
        "profil",
        "profil zawodowy",
        "podsumowanie",
        "projekty",
        "kursy",
        "kursy i szkolenia",
        "szkolenia",
        "kontakt",
        "dane kontaktowe",
    }
)
_CV_TITLE_LINES = frozenset(
    {"curriculum vitae", "cv", "życiorys", "resume", "résumé", "lebenslauf"}
)
_OFFER_MARKERS = (
    "we offer",
    "oferujemy",
    "requirements",
    "wymagania",
    "responsibilities",
    "obowiązki",
    "we are looking for",
    "poszukujemy",
    "szukamy",
    "nice to have",
    "mile widziane",
    "benefit",
    "apply",
    "aplikuj",
    "your tasks",
    "twoje zadania",
    "twój zakres",
    "about us",
    "o nas",
    "job description",
    "opis stanowiska",
    "salary",
    "wynagrodzeni",
    "umowa o pracę",
    "b2b",
    "the candidate",
    "kandydat",
    "we expect",
    "oczekujemy",
    "join our",
    "dołącz do",
    "the role",
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\d[\s-]?){9,12}\b")
_LINKEDIN_IN = re.compile(r"linkedin\.com/in/", re.IGNORECASE)
_YEAR = r"(?:19|20)\d{2}"
_RANGE_END = r"(?:present|now|current|today|obecnie|nadal|teraz|dziś|do dziś|aktualnie)"
_DATE_RANGE = re.compile(
    rf"(?:\b\d{{1,2}}[./])?{_YEAR}\s*(?:[–—-]|to|do)\s*(?:(?:\d{{1,2}}[./])?{_YEAR}|{_RANGE_END})",
    re.IGNORECASE,
)
_CONSENT_FIRST_PERSON = re.compile(
    r"(wyrażam zgodę na przetwarzanie moich danych|i (?:hereby )?(?:give )?consent to the "
    r"processing of my personal data|i agree to the processing of my personal data)",
    re.IGNORECASE,
)
_CONSENT_REQUESTED = re.compile(r"(prosimy o|klauzul|please (?:add|include))", re.IGNORECASE)
CV_WARN_SCORE = 4
CV_WARN_MARGIN = 2
_HEADER_LINES = 8


def _heading_key(line: str) -> str:
    """A line as a possible section heading: bullets/#/colon stripped, lowercased, one space."""
    s = line.strip().lstrip("#*•-–— ").rstrip(":").strip()
    return " ".join(s.lower().split()) if len(s) <= 40 else ""


@dataclass(frozen=True)
class CvCue:
    """One reason an offer document looks like a CV. ``text`` = the heading/title as written."""

    kind: str  # heading | contact | linkedin | title | dates | consent
    text: str = ""
    n: int = 0

    def as_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "text": self.text, "n": self.n}


@dataclass(frozen=True)
class CvSignal:
    score: int
    offer_markers: int
    cues: tuple[CvCue, ...]

    @property
    def looks_like_cv(self) -> bool:
        return self.score >= CV_WARN_SCORE and self.score >= self.offer_markers + CV_WARN_MARGIN


def cv_signal(text: str) -> CvSignal:
    """#2375: how CV-like a document's text is (see the block comment above). Deterministic."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    lower = (text or "").lower()
    score = 0
    cues: list[CvCue] = []
    strong = weak = 0
    for ln in lines:
        key = _heading_key(ln)
        if key in _STRONG_CV_HEADINGS and strong < 3:
            strong += 1
            cues.append(CvCue("heading", ln.strip().rstrip(":")))
        elif key in _WEAK_CV_HEADINGS and weak < 2:
            weak += 1
            cues.append(CvCue("heading", ln.strip().rstrip(":")))
    score += 2 * strong + weak
    head = "\n".join(lines[:_HEADER_LINES])
    if _EMAIL.search(head) or _PHONE.search(head):
        score += 1
        cues.append(CvCue("contact"))
    if _LINKEDIN_IN.search(text or ""):
        score += 1
        cues.append(CvCue("linkedin"))
    for ln in lines[:3]:
        if _heading_key(ln) in _CV_TITLE_LINES:
            score += 2
            cues.append(CvCue("title", ln.strip()))
            break
    ranges = len(_DATE_RANGE.findall(text or ""))
    if ranges >= 2:
        score += 2 if ranges >= 4 else 1
        cues.append(CvCue("dates", n=ranges))
    if _CONSENT_FIRST_PERSON.search(text or "") and not _CONSENT_REQUESTED.search(text or ""):
        score += 1
        cues.append(CvCue("consent"))
    markers = sum(1 for m in _OFFER_MARKERS if m in lower)
    return CvSignal(score=score, offer_markers=markers, cues=tuple(cues))


# ── #2376: the candidate's name and current title from a CV (deterministic first) ─────────────
# Rules (PL + EN; the text is what ``extract_text`` gives for PDF/DOCX/TXT):
#  1. a labelled line anywhere in the first 80 lines: "Imię i nazwisko: …" / "Name: …" and
#     "Stanowisko: …" / "Current position: …" / "Title: …";
#  2. the header block — the lines before the first CV section heading (at most 12), skipping a
#     "Curriculum Vitae"/"CV" title and contact lines: the first part that reads as a name (2–4
#     capitalised words, no digits; ALL CAPS is title-cased) — a line split on | • · – — , and
#     runs of spaces (a two-column PDF often joins "Name   Title" on one line); the title is the
#     next part / header line holding a role word (engineer, developer, analityk, kierownik …);
#  3. no title in the header → the first role-word line in the 8 lines under an Experience /
#     Doświadczenie heading (the most recent job comes first in a CV).
# Nothing found → empty strings (the caller may ask the model, D12/SI1 permitting).

# EN: whole words (an optional plural s); PL: stems (inflected: programistka, analitykiem …)
_ROLE_WORD = re.compile(
    r"\b(?:engineer|developer|programmer|analyst|manager|specialist|consultant|designer|"
    r"architect|administrator|tester|qa|scientist|lead|head of|director|officer|recruiter|"
    r"accountant|product owner|scrum master|intern|coordinator|assistant|technician)s?\b"
    r"|\b(?:inżynier|programist|analityk|kierownik|specjalist|konsultant|projektant|architekt|"
    r"księgow|rekruter|dyrektor|lider|koordynator|asystent|stażyst|praktykant|tester)\w*"
    r"|\btechnik\b",
    re.IGNORECASE,
)
_NAME_LABEL = re.compile(
    r"^\s*(?:imię i nazwisko|nazwisko i imię|full name|name|candidate)\s*[:–—-]\s*(.+)$",
    re.IGNORECASE,
)
_TITLE_LABEL = re.compile(
    r"^\s*(?:obecne stanowisko|aktualne stanowisko|stanowisko|current position|current role|"
    r"current title|job title|position|title)\s*[:–—-]\s*(.+)$",
    re.IGNORECASE,
)
_NAME_TOKEN = re.compile(
    r"^[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźżäöüéè'’]+(?:-[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż'’]+)?$"
)
_NAME_TOKEN_CAPS = re.compile(r"^[A-ZĄĆĘŁŃÓŚŹŻ'’]{2,}(?:-[A-ZĄĆĘŁŃÓŚŹŻ'’]{2,})?$")
_PART_SPLIT = re.compile(r"\s*(?:[|•·–—,]|\s-\s|\s{3,}|\t)\s*")
_EXPERIENCE_KEYS = frozenset(
    {
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "doświadczenie",
        "doświadczenie zawodowe",
        "przebieg pracy",
        "historia zatrudnienia",
    }
)
MAX_PROFILE_CHARS = 120


@dataclass(frozen=True)
class CvProfile:
    """What the CV says about who the candidate is. ``source``: label | header | experience |
    model | "" (nothing found). A suggestion only (D29): the recruiter's own entry wins."""

    name: str = ""
    title: str = ""
    source: str = ""

    @property
    def found(self) -> bool:
        return bool(self.name or self.title)

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "title": self.title, "source": self.source}


def _has_role_word(s: str) -> bool:
    return bool(_ROLE_WORD.search(s))


_POSTCODE = re.compile(r"\b\d{2}-\d{3}\b")  # a Polish postcode → an address line


def _is_contact(s: str) -> bool:
    low = s.lower()
    return bool(
        _EMAIL.search(s)
        or _PHONE.search(s)
        or _POSTCODE.search(s)
        or "http" in low
        or "www." in low
    )


def _as_name(part: str) -> str:
    """``part`` as a person's name, or "" (2–4 capitalised words, no digits, no role word)."""
    words = part.strip().strip(".").split()
    if not 2 <= len(words) <= 4 or any(ch.isdigit() for ch in part) or _has_role_word(part):
        return ""
    if _heading_key(part) in _STRONG_CV_HEADINGS | _WEAK_CV_HEADINGS | _CV_TITLE_LINES:
        return ""
    if all(_NAME_TOKEN.match(w) for w in words):
        return " ".join(words)
    if all(_NAME_TOKEN_CAPS.match(w) for w in words):
        return " ".join(w.title() for w in words)
    return ""


_LEAD_DATE = re.compile(r"^[\d./\s–—-]*(?:present|obecnie|now)?\s*:?\s*", re.IGNORECASE)
_AT_COMPANY = re.compile(r"\s+(?:at|@)\s+.*$", re.IGNORECASE)


def _as_title(part: str) -> str:
    s = _AT_COMPANY.sub("", _LEAD_DATE.sub("", part.strip())).strip().strip(".")
    if not s or len(s) > 80 or _is_contact(s) or not _has_role_word(s):
        return ""
    return s


def _clip(s: str) -> str:
    return " ".join(s.split())[:MAX_PROFILE_CHARS]


def cv_profile(text: str) -> CvProfile:
    """#2376: the candidate's name and current title from a CV's text (rules above)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    name = title = ""
    source = ""
    for ln in lines[:80]:
        m = _NAME_LABEL.match(ln)
        if m and not name:
            name = _as_name(m.group(1)) or ""
        m = _TITLE_LABEL.match(ln)
        if m and not title and not _is_contact(m.group(1)):
            title = m.group(1).strip()
    if name or title:
        source = "label"
    # the header block: before the first section heading
    header: list[str] = []
    for ln in lines[:12]:
        key = _heading_key(ln)
        if key in _STRONG_CV_HEADINGS or key in _WEAK_CV_HEADINGS:
            break
        header.append(ln)
    parts: list[str] = []
    for ln in header:
        if _heading_key(ln) in _CV_TITLE_LINES:
            continue
        parts += [p for p in _PART_SPLIT.split(ln) if p.strip()]
    found_at = -1
    if not name:
        for i, p in enumerate(parts):
            if _is_contact(p) or _heading_key(p) in _CV_TITLE_LINES:
                continue
            n = _as_name(p)
            if n:
                name, found_at = n, i
                break
    if not title:
        start = found_at + 1 if found_at >= 0 else 0
        for p in parts[start:]:
            t = _as_title(p)
            if t:
                title = t
                break
    if (name or title) and not source:
        source = "header"
    if not title:
        for i, ln in enumerate(lines):
            if _heading_key(ln) in _EXPERIENCE_KEYS:
                for nxt in lines[i + 1 : i + 9]:
                    cand = [_as_title(p) for p in _PART_SPLIT.split(nxt)]
                    cand = [c for c in cand if c and not _DATE_RANGE.search(c)]
                    if cand:
                        title = cand[0]
                        source = source or "experience"
                        break
                break
    return CvProfile(_clip(name), _clip(title), source if (name or title) else "")

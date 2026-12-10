"""#2375 / #2376 — the CV-likeness check on offer documents and the name/title read from a CV.

Everything is synthetic (invented people, companies and offers; PL + EN). No model: the model
fallback is a stub. The counts this file pins are the ones quoted in ``agent/project.md``:

- CV-likeness (``intake.cv_signal``): 8 CV-like texts + 8 offer texts. Expected: 7/8 CVs warned
  (1 false negative: a header-less two-line CV), 0/8 offers warned (0 false positives — incl. an
  offer with Experience/Education headings, one with a recruiter's e-mail/phone at the top and one
  quoting the Polish consent clause).
- Name/title (``intake.cv_profile``): 10 synthetic CVs (8 texts, a DOCX, a two-column PDF; a
  cp1250 TXT re-reads one of the texts). Names 9/10 (miss: a name only in the body, unlabelled);
  titles 9/9 where the CV states one (the CV with no title correctly gives "").
- In-sample: the corpus was written alongside the rules — the counts say the rules do what they
  claim on these shapes, not how they generalise to real CVs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import write_docx

from recruiter_copilot import prep
from recruiter_copilot.intake import cv_profile, cv_signal, extract_text

# ── the synthetic corpus ─────────────────────────────────────────────────────────────────────

CV_PL_CLASSIC = """Jan Testowy
Starszy Inżynier Danych
jan.testowy@example.com | +48 600 000 000
Warszawa

Doświadczenie zawodowe
03.2021 – obecnie  Starszy Inżynier Danych, PrzykładSoft
2018 – 2021  Inżynier Danych, Firma Testowa

Wykształcenie
2013 – 2018  Politechnika Przykładowa, informatyka

Umiejętności
Python, SQL, Spark

Wyrażam zgodę na przetwarzanie moich danych osobowych dla potrzeb rekrutacji.
"""

CV_PL_CAPS = """CURRICULUM VITAE
ANNA PRZYKŁADOWA
ul. Wymyślona 1, 00-001 Warszawa

DANE OSOBOWE
Data urodzenia: 01.01.1990

DOŚWIADCZENIE ZAWODOWE
2019 – obecnie: Kierownik projektu, Firma Iks
2015 – 2019: Analityk biznesowy, Firma Igrek

EDUKACJA
2010 – 2015 Uniwersytet Przykładowy

JĘZYKI OBCE
angielski C1
"""

CV_PL_TWO_COLUMN_TEXT = """Katarzyna Wzorcowa    Analityk Biznesowy
k.wzorcowa@example.org
O mnie
Analityczka z ośmioletnim stażem w bankowości.
Przebieg pracy
2020-2024 Analityk biznesowy, Bank Przykładowy
2016-2020 Młodszy analityk, Bank Testowy
Zainteresowania
góry, szachy
"""

CV_PL_NO_HEADINGS = """Piotr Fikcyjny — programista Java
tel. 600 100 200
2019–2024 programista w Firma A
"""

CV_EN_CLASSIC = """John Sample
Senior Backend Engineer
john.sample@example.com · +44 7700 900000 · linkedin.com/in/johnsample

Professional Experience
Jan 2021 – Present  Senior Backend Engineer at ExampleCo
2016 – 2020  Backend Engineer at SampleSoft

Education
2012 – 2016  BSc Computer Science, Example University

Skills
Python, Go, PostgreSQL
"""

CV_EN_RESUME = """RESUME
Mary Example
Product Designer

Work Experience
2018 - present  Product Designer, Studio Sample
2014 - 2018  UI Designer, Agency Example

Education
2010 - 2014  BA Design

References available on request.
"""

CV_EN_NO_CONTACT = """Summary
Data analyst with five years of experience in retail.

Experience
2019 – 2024  Data Analyst, ShopExample
2017 – 2019  Junior Analyst, Retail Sample

Education
2013 – 2017  BSc Statistics
"""

CV_EN_RECRUITER = """Laura Specimen
Talent Acquisition Specialist
laura@example.net | +1 555 0100

Experience
2020 – present  Talent Acquisition Specialist, HireExample
Wrote job descriptions with clear requirements and benefits; screened every candidate.
2017 – 2020  Recruiter, Staffing Sample

Education
2013 – 2017  BA Psychology
"""

OFFER_PL_SHORT = """Backend Developer (Python) — Łódź / zdalnie

Wymagania:
- minimum 3 lata doświadczenia z Pythonem
- dobra znajomość PostgreSQL

Mile widziane:
- doświadczenie z Kafką
"""

OFFER_PL_HEADINGS = """Specjalista ds. analizy danych

Zakres obowiązków:
- raporty sprzedażowe

Doświadczenie:
- 3 lata w analizie danych

Wykształcenie:
- wyższe techniczne

Oferujemy:
- umowa o pracę, prywatna opieka medyczna

Aplikuj przez formularz. Prosimy o zawarcie w CV klauzuli: „Wyrażam zgodę na przetwarzanie moich
danych osobowych dla potrzeb niezbędnych do realizacji procesu rekrutacji”.
"""

OFFER_PL_CONTACT_TOP = """Ogłoszenie o pracę
Kontakt: rekrutacja@example.com, tel. +48 22 000 00 00
Stanowisko: Analityk danych

Twoje zadania:
- budowa raportów

Wymagania:
- SQL, Excel

Oferujemy: umowa B2B, wynagrodzenie 12–15 tys. zł
"""

OFFER_PL_INTERNSHIP = """Staż w dziale IT (07.2025 – 09.2025)
Program stażowy 2025 – 2026 dla studentów.

Wymagania:
- status studenta
Oferujemy:
- wynagrodzenie, mentoring
Aplikuj do 30.06.
"""

OFFER_EN_CLASSIC = """Senior Backend Engineer

About us
We build payment software.

Responsibilities
- design APIs

Requirements
- 5+ years of Python

We offer
- remote work, private health care
"""

OFFER_EN_HEADINGS = """Data Engineer

Experience
5+ years building data pipelines.

Education
BSc in Computer Science or equivalent.

Skills
Python, Spark, Airflow

The role is remote-first; salary 20–25k PLN on B2B, plus benefits. Apply at jobs@example.com.
"""

OFFER_EN_TINY = """Python developer wanted. Remote. Contact jobs@example.com"""

OFFER_EN_AGENCY = """Our client, a fintech, is looking for a QA Engineer.

Role summary
Own the test automation for the mobile app.

Candidate profile
- 3+ years in test automation

What we offer
- B2B contract, flexible hours
Apply today.
"""

CV_LIKE = {
    "pl_classic": CV_PL_CLASSIC,
    "pl_caps": CV_PL_CAPS,
    "pl_two_column": CV_PL_TWO_COLUMN_TEXT,
    "pl_no_headings": CV_PL_NO_HEADINGS,
    "en_classic": CV_EN_CLASSIC,
    "en_resume": CV_EN_RESUME,
    "en_no_contact": CV_EN_NO_CONTACT,
    "en_recruiter": CV_EN_RECRUITER,
}
OFFERS = {
    "pl_short": OFFER_PL_SHORT,
    "pl_headings": OFFER_PL_HEADINGS,
    "pl_contact_top": OFFER_PL_CONTACT_TOP,
    "pl_internship": OFFER_PL_INTERNSHIP,
    "en_classic": OFFER_EN_CLASSIC,
    "en_headings": OFFER_EN_HEADINGS,
    "en_tiny": OFFER_EN_TINY,
    "en_agency": OFFER_EN_AGENCY,
}
KNOWN_FALSE_NEGATIVES = {"pl_no_headings"}  # two lines and a date: too little to call a CV


# ── #2375: CV-likeness ───────────────────────────────────────────────────────────────────────


def test_cv_likeness_on_the_synthetic_set() -> None:
    warned_cvs = {k for k, text in CV_LIKE.items() if cv_signal(text).looks_like_cv}
    warned_offers = {k for k, text in OFFERS.items() if cv_signal(text).looks_like_cv}
    false_negatives = set(CV_LIKE) - warned_cvs
    false_positives = warned_offers
    assert false_negatives == KNOWN_FALSE_NEGATIVES, {
        k: cv_signal(CV_LIKE[k]) for k in false_negatives
    }
    assert not false_positives, {k: cv_signal(OFFERS[k]) for k in false_positives}
    assert (len(warned_cvs), len(CV_LIKE), len(false_positives), len(OFFERS)) == (7, 8, 0, 8)


def test_cues_name_what_was_seen() -> None:
    sig = cv_signal(CV_PL_CLASSIC)
    kinds = [c.kind for c in sig.cues]
    assert "heading" in kinds and "contact" in kinds and "dates" in kinds and "consent" in kinds
    headings = [c.text for c in sig.cues if c.kind == "heading"]
    assert "Doświadczenie zawodowe" in headings and "Wykształcenie" in headings
    en = cv_signal(CV_EN_CLASSIC)
    assert {"linkedin", "contact", "dates"} <= {c.kind for c in en.cues}
    assert [c.text for c in cv_signal(CV_PL_CAPS).cues if c.kind == "title"] == ["CURRICULUM VITAE"]


def test_the_polish_offer_that_quotes_the_consent_clause_is_not_a_cv() -> None:
    sig = cv_signal(OFFER_PL_HEADINGS)
    assert "consent" not in [c.kind for c in sig.cues]  # "Prosimy o … klauzuli" = an offer asks
    assert sig.score >= 4 and not sig.looks_like_cv  # strong headings, but offer markers win


def test_cue_dicts_are_json_ready() -> None:
    for cue in cv_signal(CV_EN_CLASSIC).cues:
        d = cue.as_dict()
        assert set(d) == {"kind", "text", "n"}


# ── #2376: name + current title ──────────────────────────────────────────────────────────────

CV_LABELLED = """Dane osobowe
Imię i nazwisko: Tomasz Próbny
Stanowisko: Programista Python
E-mail: t.probny@example.com

Doświadczenie
2020 – obecnie  Programista Python, Firma Zet
"""

CV_NAME_IN_BODY = """Profil zawodowy
Doświadczona specjalistka ds. kadr z dziesięcioletnim stażem.

Doświadczenie zawodowe
2018 – obecnie  Specjalistka ds. kadr i płac, Biuro Przykładowe

Maria Testowa, Kraków
"""

CV_NO_TITLE = """Ewa Przykład
ewa@example.com

Wykształcenie
2018 – 2023  Uniwersytet Przykładowy, filologia
"""


def _expected() -> dict[str, tuple[str, str, str]]:
    # text → (name, title, source)
    return {
        "pl_classic": ("Jan Testowy", "Starszy Inżynier Danych", "header"),
        "pl_caps": ("Anna Przykładowa", "Kierownik projektu", "header"),
        "pl_two_column": ("Katarzyna Wzorcowa", "Analityk Biznesowy", "header"),
        "en_classic": ("John Sample", "Senior Backend Engineer", "header"),
        "en_resume": ("Mary Example", "Product Designer", "header"),
        "labelled": ("Tomasz Próbny", "Programista Python", "label"),
        "name_in_body": ("", "Specjalistka ds. kadr i płac", "experience"),
        "no_title": ("Ewa Przykład", "", "header"),
    }


@pytest.mark.parametrize("key", list(_expected()))
def test_name_and_title_on_synthetic_text_cvs(key: str) -> None:
    texts = {
        **CV_LIKE,
        "labelled": CV_LABELLED,
        "name_in_body": CV_NAME_IN_BODY,
        "no_title": CV_NO_TITLE,
    }
    got = cv_profile(texts[key])
    assert (got.name, got.title, got.source) == _expected()[key]


def test_hit_and_miss_counts() -> None:
    """The 8 text CVs: names 7/8, titles 7/7 present (+1 correctly empty); with the PDF and the
    DOCX tests below (both hit): names 9/10, titles 9/9."""
    texts = [
        CV_PL_CLASSIC,
        CV_PL_CAPS,
        CV_PL_TWO_COLUMN_TEXT,
        CV_EN_CLASSIC,
        CV_EN_RESUME,
        CV_LABELLED,
        CV_NAME_IN_BODY,
        CV_NO_TITLE,
    ]
    profiles = [cv_profile(t) for t in texts]
    names = sum(1 for p in profiles if p.name)
    titles = sum(1 for p in profiles if p.title)
    assert (names, titles) == (7, 7)  # misses: the body-only name; the CV with no title at all


def _two_column_pdf(path: Path, left: list[str], right: list[str]) -> Path:
    """A synthetic PDF page with two text columns (separate text objects, like a CV template)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    ops: list[str] = []
    for x, lines in ((72, left), (330, right)):
        y = 740
        for line in lines:
            ops += ["BT", "/F1 11 Tf", f"{x} {y} Td", f"({esc(line)}) Tj", "ET"]
            y -= 16
    stream = "\n".join(ops).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(out))
    return path


def test_two_column_pdf(tmp_path: Path) -> None:
    pdf = _two_column_pdf(
        tmp_path / "cv.pdf",
        ["Oliver Sample", "oliver@example.com", "Skills", "Python, SQL"],
        ["Senior Data Engineer", "Experience", "2021 - present Senior Data Engineer, ExampleCo"],
    )
    got = cv_profile(extract_text(pdf))
    assert (got.name, got.title) == ("Oliver Sample", "Senior Data Engineer")


def test_docx_cv(tmp_path: Path) -> None:
    docx = write_docx(
        tmp_path / "cv.docx",
        ["Zofia Wymyślona", "Młodsza Programistka", "zofia@example.com", "Doświadczenie"],
        table=[["2022 – obecnie", "Młodsza Programistka, Firma Przykład"]],
    )
    got = cv_profile(extract_text(docx))
    assert (got.name, got.title, got.source) == (
        "Zofia Wymyślona",
        "Młodsza Programistka",
        "header",
    )


def test_txt_cv_in_cp1250(tmp_path: Path) -> None:
    path = tmp_path / "cv.txt"
    path.write_bytes(CV_PL_CLASSIC.encode("cp1250"))
    got = cv_profile(extract_text(path))
    assert (got.name, got.title) == ("Jan Testowy", "Starszy Inżynier Danych")


def test_nothing_found_is_empty() -> None:
    got = cv_profile("lorem ipsum dolor sit amet\n2020 2021")
    assert not got.found and got.as_dict() == {"name": "", "title": "", "source": ""}


# ── the model fallback (stubbed: no model call) ──────────────────────────────────────────────


class _Reply:
    def __init__(self, text: str) -> None:
        self.calls: list[tuple[str, str | None, int | None]] = []
        self.text = text

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        self.calls.append((prompt, system, max_tokens))
        return SimpleNamespace(text=self.text, input_tokens=10, output_tokens=5)


BODY_ONLY = (
    "Profil\nDoświadczona księgowa.\n\nNa koniec: Maria Testowa, starsza księgowa w Biurze Iks."
)


def test_model_fallback_keeps_only_what_the_cv_says() -> None:
    chat = _Reply('<think>…</think>{"name": "Maria Testowa", "title": "starsza księgowa"}')
    got = prep.cv_profile_from_model(chat, BODY_ONLY)
    assert (got.name, got.title, got.source) == ("Maria Testowa", "starsza księgowa", "model")
    prompt, system, max_tokens = chat.calls[0]
    assert "Maria Testowa" in prompt and system == prep.CV_PROFILE_SYSTEM and max_tokens == 200


def test_model_fallback_drops_an_invented_value() -> None:
    chat = _Reply('{"name": "Maria Kowalska", "title": "Chief Accountant"}')  # not in the CV
    assert not prep.cv_profile_from_model(chat, BODY_ONLY).found
    assert not prep.cv_profile_from_model(_Reply("no json at all"), BODY_ONLY).found

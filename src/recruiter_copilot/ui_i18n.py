"""Interface language of the pages: English or Polish (#2062, D14 note 11-25, user choice
"pages only").

- **Catalogues.** ``static/i18n/en.json`` and ``static/i18n/pl.json`` hold every string the pages
  show (flat ``key → text``; a plural is ``{one, few, many, other}`` picked with
  ``Intl.PluralRules``). They are served with the pages as ONE script,
  ``/static/i18n/catalogues.js`` (``catalogues_script``: the JSON, parsed and re-dumped — no build
  step), loaded synchronously in ``<head>`` beside the runtime ``static/i18n.js``, so the first
  paint is already in the chosen language.
- **Server messages that reach a page** (refusals, intake errors, workspace errors, validator
  sentences, draft notes, the SI1 line) come in both languages: a page sends its language in the
  ``X-UI-Lang`` header and the reply carries ``message`` / ``messages`` in it. The machine form —
  ``error`` and ``errors`` — stays exactly as before (English, logged), so nothing that reads the
  API or the logs changes. ``localize`` maps one English server message to Polish; a message it
  does not know passes through unchanged (still readable, never lost).
- **Not here:** report text keeps the session's ``report_language``; the CLI stays English; model
  prompts are unchanged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import languages

UI_LANGS = ("en", "pl")
DEFAULT_UI_LANG = "en"
HEADER = "x-ui-lang"
CATALOGUE_DIR = Path(__file__).parent / "static" / "i18n"
PLURAL_FORMS = {"en": ("one", "other"), "pl": ("one", "few", "many", "other")}


def ui_lang(value: str | None) -> str:
    """The interface language a request asked for (``X-UI-Lang``); anything else → English."""
    code = (value or "").strip().lower()[:2]
    return code if code in UI_LANGS else DEFAULT_UI_LANG


@lru_cache(maxsize=None)
def catalogue(lang: str) -> dict[str, Any]:
    """One catalogue (``static/i18n/<lang>.json``), cached for the process."""
    if lang not in UI_LANGS:
        raise ValueError(f"no catalogue for {lang!r}")
    data = json.loads((CATALOGUE_DIR / f"{lang}.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{lang}.json must be one JSON object")
    return data


def catalogues_script() -> str:
    """``/static/i18n/catalogues.js``: both catalogues as one global, read by ``i18n.js``."""
    both = {lang: catalogue(lang) for lang in UI_LANGS}
    return (
        "// Second Chair interface strings (#2062) — generated per request from "
        "static/i18n/*.json, do not edit\n"
        "window.SC_I18N_CATALOGUES = " + json.dumps(both, ensure_ascii=False, indent=0) + ";\n"
    )


def text(key: str, lang: str) -> str:
    """A plain (non-plural) catalogue string; falls back to English, then to the key."""
    value = catalogue(lang).get(key, catalogue(DEFAULT_UI_LANG).get(key, key))
    return value if isinstance(value, str) else key


def section_name(name: str, lang: str) -> str:
    """A plan section's label (the stored name is the English one, D29)."""
    key = f"section.{name}"
    return text(key, lang) if key in catalogue(lang) else name


def plural_pl(n: int, one: str, few: str, many: str) -> str:
    """Polish plural form of an integer: 1 pytanie / 2 pytania / 5 pytań / 22 pytania."""
    if n == 1:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def adverb_pl(code: str) -> str:
    """ "po angielsku" for ``en``; an unknown code → "w języku „xx”"."""
    info = languages.BY_CODE.get(code)
    return info.pl_adverb if info is not None else f"w języku „{code}”"


def si1_lines(provider: str) -> dict[str, str]:
    """The SI1 disclosure line in both languages (the English one is ``cli``'s, D29)."""
    return {
        "en": (
            "!! api profile: the transcript and candidate documents WILL be sent to "
            f"{provider} (SI1 disclosure — shown in the cockpit)"
        ),
        "pl": (
            "!! profil api: transkrypcja i dokumenty kandydata ZOSTANĄ wysłane do "
            f"{provider} (ujawnienie SI1 — widoczne w kokpicie)"
        ),
    }


# ── English server message → Polish ─────────────────────────────────────────────────────────
# Each entry: a full-match pattern of the English message and the Polish template (``{name}`` =
# a named group) or a function of the match. Order matters only where patterns overlap.

_FIELDS_PL = {
    "title": "nazwa",
    "candidate": "imię i nazwisko kandydata",
    "name": "nazwa",
    "informed_by": "kto poinformował",
    "method": "w jaki sposób",
    "date": "data",
    "target_minutes": "minuty",
    "n_questions": "pytania",
    "n_cv": "pytania z CV",
    "n": "liczba pytań",
    "text": "tekst",
}
_WHAT_PL = {
    "record consent": "zapisz zgodę",
    "accept": "przyjmij pytania",
    "replace a document": "zastąp dokument",
    "refresh the info pack": "odśwież pakiet informacji",
}
_KIND_PL = {
    "generate": "szkic",
    "tailor": "dopasowanie do CV",
    "prepare": "przygotowanie rozmowy",
}
_STATE_PL = {
    "pending": "oczekujące",
    "asked": "zadane",
    "answered": "z odpowiedzią",
    "skipped": "pominięte",
}


def _field(m: re.Match[str]) -> str:
    return _FIELDS_PL.get(m["key"], m["key"])


def _moved(m: re.Match[str]) -> str:
    return (
        f"przeniesiono {m['q']}: {section_name(m['a'], 'pl')} → {section_name(m['b'], 'pl')} "
        "(nie sprawdza języka)"
    )


def _moved_note(m: re.Match[str]) -> str:
    return (
        f"Przeniesiono {m['q']}: {section_name(m['a'], 'pl')} → {section_name(m['b'], 'pl')}, "
        "bo nie sprawdza języka — sprawdź, czy nowa sekcja pasuje"
    )


_Rule = tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]
_RULES: list[_Rule] = [
    (re.compile(p, re.S), t)
    for p, t in [
        # ── workspace app: refusals ──
        (r"(?P<x>.+): a symlink — refused", "{x}: to dowiązanie symboliczne — odmowa"),
        (r"that path is outside the workspace", "ta ścieżka jest poza obszarem roboczym"),
        (
            r"language (?P<x>.+): use a 2-3 letter code such as pl or en",
            "język {x}: użyj kodu z 2–3 liter, np. pl albo en",
        ),
        (
            r"the assessed language (?P<x>.+) must be one of the session languages",
            "oceniany język {x} musi być jednym z języków rozmowy",
        ),
        (r"(?P<key>\w+) must be text", lambda m: f"pole „{_field(m)}” musi być tekstem"),
        (r"(?P<key>\w+) is required", lambda m: f"pole „{_field(m)}” jest wymagane"),
        (
            r"(?P<key>\w+) is too long \(max (?P<n>\d+) characters\)",
            lambda m: f"pole „{_field(m)}” jest za długie (maks. {m['n']} znaków)",
        ),
        (
            r"(?P<key>\w+) must be a whole number",
            lambda m: f"pole „{_field(m)}” musi być liczbą całkowitą",
        ),
        (
            r"(?P<key>\w+) must be between (?P<lo>-?\d+) and (?P<hi>-?\d+)",
            lambda m: f"pole „{_field(m)}” musi mieścić się między {m['lo']} a {m['hi']}",
        ),
        (r"consent must be an object", "zgoda musi być obiektem"),
        (
            r"candidate_agreed must be true or false",
            "„kandydat się zgodził” musi być zaznaczone albo nie",
        ),
        (
            r"consent: say who informed the candidate and how, then tick 'candidate agreed'",
            "zgoda: podaj, kto poinformował kandydata i w jaki sposób, a potem zaznacz "
            "„kandydat się zgodził”",
        ),
        (
            r"the interview form is missing \(X-Interview\)",
            "brakuje formularza rozmowy (X-Interview)",
        ),
        (r"the interview form is too long", "formularz rozmowy jest za długi"),
        (
            r"the interview form is not JSON \((?P<e>.*)\)",
            "formularz rozmowy nie jest poprawnym JSON-em ({e})",
        ),
        (r"the interview form must be a JSON object", "formularz rozmowy musi być obiektem JSON"),
        (r"no task (?P<x>.+)", "nie ma zadania {x}"),
        (
            r"the model is busy with a (?P<kind>\w+) for (?P<t>.+) — wait for it",
            lambda m: f"model jest zajęty ({_KIND_PL.get(m['kind'], m['kind'])}: {m['t']}) — "
            "poczekaj, aż skończy",
        ),
        (r"no free port in (?P<x>.+)", "brak wolnego portu w zakresie {x}"),
        (
            r"(?P<x>.+) is already served by PID (?P<pid>\S+) — use that cockpit tab, or stop it "
            r"first",
            "rozmowa {x} jest już obsługiwana przez proces PID {pid} — użyj tamtej karty kokpitu "
            "albo najpierw ją zatrzymaj",
        ),
        (
            r"(?P<x>.+) is being served by a cockpit \(PID (?P<pid>\S+)\) — stop the cockpit, "
            r"then (?P<what>.+)",
            lambda m: f"rozmowa {m['x']} jest otwarta w kokpicie (PID {m['pid']}) — zatrzymaj "
            f"kokpit, a potem {_WHAT_PL.get(m['what'], m['what'])}",
        ),
        (
            r"this app answers on loopback names only \(D14\)",
            "ta aplikacja odpowiada tylko pod nazwami pętli zwrotnej (D14)",
        ),
        (r"cross-origin request refused \(D14\)", "odrzucono żądanie z innego źródła (D14)"),
        (
            r"the draft did not pass the checks — nothing was saved",
            "szkic nie przeszedł kontroli — nic nie zapisano",
        ),
        (r"not found: (?P<x>.+)", "nie znaleziono: {x}"),
        (
            r"the request body is not JSON \((?P<e>.*)\)",
            "treść żądania nie jest poprawnym JSON-em ({e})",
        ),
        (r"the request body must be a JSON object", "treść żądania musi być obiektem JSON"),
        (r"no such asset", "nie ma takiego zasobu"),
        (r"text must be a string", "tekst musi być ciągiem znaków"),
        (
            r"add the offer documents first — the draft is made from them",
            "najpierw dodaj dokumenty oferty — szkic powstaje na ich podstawie",
        ),
        (r"no pending draft", "nie ma oczekującego szkicu"),
        (
            r"this interview already has a CV \(docs/cv\.\*\) — purge and recreate",
            "ta rozmowa ma już CV (docs/cv.*) — usuń ją i utwórz ponownie",
        ),
        (
            r"tick 'candidate agreed' — only the candidate's yes completes consent",
            "zaznacz „kandydat się zgodził” — zgodę kończy dopiero „tak” kandydata",
        ),
        (r"add the candidate's CV first", "najpierw dodaj CV kandydata"),
        (r"no pending CV draft", "nie ma oczekującego szkicu z CV"),
        (
            r"no questions to accept — discard the draft instead",
            "nie ma pytań do przyjęcia — zamiast tego odrzuć szkic",
        ),
        (
            r"the cockpit did not start \(exit (?P<c>.*)\) — see the terminal",
            "kokpit się nie uruchomił (kod wyjścia {c}) — sprawdź terminal",
        ),
        (
            r"no cockpit started from here for this interview",
            "stąd nie uruchomiono kokpitu dla tej rozmowy",
        ),
        # ── #2052: info pack, prepare an interview, candidate documents ──
        (r"this job has no info pack", "to stanowisko nie ma pakietu informacji"),
        (
            r"give the info pack as one file or as pasted text",
            "podaj pakiet informacji jako jeden plik albo wklejony tekst",
        ),
        (r"unknown document kind (?P<x>.+)", "nieznany rodzaj dokumentu {x}"),
        (
            r"nothing to generate — add the CV for CV questions, or tick 'regenerate job "
            r"questions'",
            "nie ma czego generować — dodaj CV, aby powstały pytania z CV, albo zaznacz "
            "„wygeneruj pytania stanowiska od nowa”",
        ),
        (
            r"the documents list must be a list of objects \(kind, name, bytes\)",
            "lista dokumentów musi być listą obiektów (kind, name, bytes)",
        ),
        (
            r"document kind (?P<x>.+): use cv, cover_letter or previous_summary, each at most "
            r"once",
            "rodzaj dokumentu {x}: użyj cv, cover_letter albo previous_summary, każdego najwyżej "
            "raz",
        ),
        (r"each document needs its size in bytes", "każdy dokument musi mieć rozmiar w bajtach"),
        (
            r"the documents do not add up to their declared sizes",
            "dokumenty nie zgadzają się z podanymi rozmiarami",
        ),
        (
            r"regenerate_job must be true or false",
            "„wygeneruj pytania stanowiska od nowa” musi być zaznaczone albo nie",
        ),
        (r"cv_ids must be a list of question ids", "cv_ids musi być listą identyfikatorów pytań"),
        (r"generate must be true or false", "„generuj” musi mieć wartość tak albo nie"),
        (r"not a report file", "to nie jest plik raportu"),
        (r"no such report", "nie ma takiego raportu"),
        (r"that path is outside the interview folder", "ta ścieżka jest poza folderem rozmowy"),
        (r"unexpected error: (?P<e>.*)", "nieoczekiwany błąd: {e}"),
        # ── uploads / intake ──
        (r"the upload has no file name \(X-Filename\)", "przesłany plik nie ma nazwy (X-Filename)"),
        (
            r"(?P<x>.+): a file name only — no folders, no '\.\.'",
            "{x}: tylko nazwa pliku — bez folderów i „..”",
        ),
        (
            r"the file name has control characters or is too long",
            "nazwa pliku ma znaki sterujące albo jest za długa",
        ),
        (
            r"(?P<x>.+): unsupported type (?P<s>\S+) — use PDF, DOCX, MD or TXT, or paste the text",
            "{x}: nieobsługiwany typ {s} — użyj PDF, DOCX, MD albo TXT albo wklej tekst",
        ),
        (
            r"(?P<x>.+) is (?P<a>[\d.]+) MB — the limit is (?P<b>[\d.]+) MB; split it or paste the "
            r"relevant text",
            "{x} ma {a} MB — limit to {b} MB; podziel plik albo wklej potrzebny fragment tekstu",
        ),
        (
            r"text file is neither UTF-8 nor cp1250 — re-save it as UTF-8",
            "plik tekstowy nie jest ani w UTF-8, ani w cp1250 — zapisz go ponownie jako UTF-8",
        ),
        (
            r"(?P<x>.+): the PDF is password-protected — paste the text",
            "{x}: PDF jest chroniony hasłem — wklej tekst",
        ),
        (r"(?P<x>.+): not a readable PDF \((?P<e>.*)\)", "{x}: nie da się odczytać PDF-a ({e})"),
        (
            r"(?P<x>.+): scanned PDF — no text layer; paste the text instead",
            "{x}: zeskanowany PDF — brak warstwy tekstowej; wklej tekst",
        ),
        (
            r"(?P<x>.+): not a readable DOCX \((?P<e>.*)\)",
            "{x}: nie da się odczytać pliku DOCX ({e})",
        ),
        (r"(?P<x>.+): no such file", "{x}: nie ma takiego pliku"),
        (r"(?P<x>.+): no text found in the document", "{x}: w dokumencie nie ma tekstu"),
        (r"pasted text is empty", "wklejony tekst jest pusty"),
        # ── templates / workspace / store / lock ──
        (r"invalid template name (?P<x>.+)", "nieprawidłowa nazwa szablonu {x}"),
        (
            r"nothing to save: every question is cv_tailored \(candidate data, D29\) — rewrite and "
            r"unmark a question to keep it in a template",
            "nie ma czego zapisać: każde pytanie jest dopasowane do CV (dane kandydata, D29) — "
            "przeredaguj pytanie i odznacz je, aby zachować je w szablonie",
        ),
        (
            r"template (?P<x>.+) exists — delete it or save with overwrite",
            "szablon {x} już istnieje — usuń go albo zapisz z nadpisaniem",
        ),
        (r"no free name for (?P<x>.+) in (?P<p>.+)", "brak wolnej nazwy dla {x} w {p}"),
        (r"invalid job name (?P<x>.+)", "nieprawidłowa nazwa stanowiska {x}"),
        (r"no job (?P<x>.+) in (?P<p>.+)", "nie ma stanowiska {x} w {p}"),
        (
            r"job\.json holds no candidate data \(D28\): cv_tailored question\(s\) (?P<x>.+) "
            r"belong in the interview bundle — rewrite and unmark them to keep them in the job",
            "job.json nie przechowuje danych kandydata (D28): pytania dopasowane do CV ({x}) "
            "należą do pakietu rozmowy — przeredaguj je i odznacz, aby zostały w stanowisku",
        ),
        (r"a job needs a title", "stanowisko musi mieć nazwę"),
        (r"date (?P<x>.+) must be YYYY-MM-DD", "data {x} musi mieć postać RRRR-MM-DD"),
        (r"date (?P<x>.+) is not a calendar date", "data {x} nie jest prawdziwą datą"),
        (r"an interview needs a candidate name", "rozmowa musi mieć imię i nazwisko kandydata"),
        (r"invalid session id (?P<x>.+)", "nieprawidłowy identyfikator sesji {x}"),
        (r"invalid interview name (?P<x>.+)", "nieprawidłowa nazwa rozmowy {x}"),
        (r"no interview (?P<x>.+) in job (?P<j>.+)", "nie ma rozmowy {x} w stanowisku {j}"),
        (
            r"(?P<x>.+) is a symlink — purge the real folder",
            "{x} to dowiązanie symboliczne — usuń prawdziwy folder",
        ),
        (
            r"(?P<x>.+) has no session\.json — not a session bundle, not purged",
            "{x} nie ma pliku session.json — to nie jest pakiet sesji, nic nie usunięto",
        ),
        (
            r"(?P<x>.+) holds (?P<m>.+) — a job or workspace folder, not purged",
            "{x} zawiera {m} — to folder stanowiska lub obszaru roboczego, nic nie usunięto",
        ),
        (
            r"(?P<x>.+) is being served by PID (?P<pid>\S+) on (?P<h>\S+) \(since (?P<t>[^)]*)\) — "
            r"stop that cockpit, then purge\. If it is certainly gone, delete (?P<l>.+) first\.",
            "{x} jest obsługiwany przez PID {pid} na {h} (od {t}) — zatrzymaj ten kokpit, a potem "
            "usuń. Jeśli na pewno już nie działa, najpierw usuń {l}.",
        ),
        (
            r"session (?P<x>.+) is already served by PID (?P<pid>\S+) on (?P<h>\S+) \(since "
            r"(?P<t>[^)]*)\) — stop that cockpit first\. If it is certainly gone, delete (?P<l>.+)\.",
            "sesja {x} jest już obsługiwana przez PID {pid} na {h} (od {t}) — najpierw zatrzymaj "
            "ten kokpit. Jeśli na pewno już nie działa, usuń {l}.",
        ),
        (
            r"could not take the serve lock (?P<x>.+) \(contended\) — try again",
            "nie udało się przejąć blokady {x} (zajęta) — spróbuj ponownie",
        ),
        # ── interview prep's own profile (D12 amendment 11-26) ──
        (r"draft_with must be 'local' or 'api'", "draft_with musi mieć wartość 'local' lub 'api'"),
        (
            r"send_candidate_docs must be true or false",
            "send_candidate_docs musi mieć wartość true lub false",
        ),
        (
            r"drafting with the API needs OPENAI_API_KEY or ANTHROPIC_API_KEY in the server's "
            r"environment — draft with the local model, or restart the workspace with a key set",
            "szkic przez API wymaga OPENAI_API_KEY lub ANTHROPIC_API_KEY w środowisku serwera — "
            "przygotuj szkic na modelu lokalnym albo uruchom obszar roboczy ponownie z kluczem",
        ),
        (
            r"the CV questions are drafted on this machine because the CV was not ticked to go to "
            r"(?P<p>\S+), and the local model is unreachable \((?P<e>.*)\) — start the local "
            r"model, or tick 'Send the candidate's CV to (?P=p)' for this run",
            "pytania z CV powstają na tym komputerze, bo nie zaznaczono wysłania CV do {p}, "
            "a model lokalny jest niedostępny ({e}) — uruchom model lokalny albo zaznacz "
            "„Wyślij CV kandydata do {p}” dla tego przebiegu",
        ),
        # ── draft notes / warnings (prep), #2048 plain wording: what is wrong — what to do ──
        (
            r"In 'language check' but not assessing language: (?P<x>.+) — move them to another "
            r"section, or mark them as assessing language",
            "W sekcji „sprawdzenie języka”, ale nie sprawdzają języka: {x} — przenieś je do innej "
            "sekcji albo oznacz, że sprawdzają język",
        ),
        (
            r"Must requirements (?:that )?no question checks: (?P<x>.+) — tick them under "
            r"'Requirements it "
            r"probes' on a question, or add a question for them",
            "Wymagania obowiązkowe, których nie sprawdza żadne pytanie: {x} — zaznacz je "
            "w „Sprawdzane wymagania” przy pytaniu albo dodaj dla nich pytanie",
        ),
        (
            r"Questions linked to no requirement: (?P<x>.+) — tick what each one checks under "
            r"'Requirements it probes', or remove a question you do not need",
            "Pytania niepowiązane z żadnym wymaganiem: {x} — zaznacz w „Sprawdzane wymagania”, "
            "co sprawdza każde z nich, albo usuń zbędne pytanie",
        ),
        (
            r"Nice-to-have lines in the offer no requirement covers: (?P<x>.+) — add a 'nice to "
            r"have' requirement for each one you want checked",
            "Pozycje „mile widziane” z oferty, których nie obejmuje żadne wymaganie: {x} — dodaj "
            "wymaganie „mile widziane” dla każdej, którą chcesz sprawdzić",
        ),
        (
            r"Moved (?P<q>\S+): (?P<a>.+) → (?P<b>.+), because it does not assess language — "
            r"check that the new section fits",
            _moved_note,
        ),
        (
            r"Added from the offer's nice-to-have list \(the model left them out\): (?P<x>.+) — "
            r"remove any you do not want to check",
            "Dodano z listy „mile widziane” w ofercie (model je pominął): {x} — usuń te, których "
            "nie chcesz sprawdzać",
        ),
        (
            r"Linked (?P<x>.+) \(the question names it\) — change the link if it is wrong",
            "Powiązano {x} (pytanie je wymienia) — zmień powiązanie, jeśli jest błędne",
        ),
        # older wording, still in drafts saved before #2048 (Polish form kept)
        (
            r"'language check' holds question\(s\) that do not assess language: (?P<x>.+)",
            "sekcja „sprawdzenie języka” zawiera pytania, które nie sprawdzają języka: {x}",
        ),
        (
            r"must requirement\(s\) no question probes: (?P<x>.+)",
            "wymagania obowiązkowe, których nie sprawdza żadne pytanie: {x}",
        ),
        (
            r"question\(s\) linked to no requirement: (?P<x>.+)",
            "pytania niepowiązane z żadnym wymaganiem: {x}",
        ),
        (
            r"offer nice-to-have line\(s\) no requirement quotes: (?P<x>.+)",
            "pozycje „mile widziane” z oferty, których nie cytuje żadne wymaganie: {x}",
        ),
        (r"moved (?P<q>\S+): (?P<a>.+) → (?P<b>.+) \(it does not assess language\)", _moved),
        (
            r"added from the offer's nice-to-have list \(the model left them out\): (?P<x>.+)",
            "dodano z listy „mile widziane” w ofercie (model je pominął): {x}",
        ),
        (
            r"linked (?P<x>.+) \(named in the question\)",
            "powiązano {x} (wymienione w pytaniu)",
        ),
        # ── cockpit server ──
        (r"no question (?P<x>.+)", "nie ma pytania {x}"),
        (r"no live proposal for (?P<x>.+)", "nie ma aktywnej podpowiedzi dla {x}"),
        (r"(?P<x>.+) is not a question state", "{x} nie jest stanem pytania"),
        (
            r"(?P<q>\S+): (?P<a>\w+) → (?P<b>\w+) is not an allowed transition \(D16\)",
            lambda m: f"{m['q']}: przejście {_STATE_PL.get(m['a'], m['a'])} → "
            f"{_STATE_PL.get(m['b'], m['b'])} jest niedozwolone (D16)",
        ),
        (r"no replay prepared", "nie przygotowano odtwarzania"),
        (r"a replay is already running", "odtwarzanie już trwa"),
        (
            r"stopped after (?P<a>\d+) of (?P<b>\d+) events \((?P<e>.*)\)",
            "zatrzymano po {a} z {b} zdarzeń ({e})",
        ),
    ]
]


def localize(message: str, lang: str) -> str:
    """``message`` (an English server message) in ``lang``; unknown → unchanged."""
    if lang != "pl" or not message:
        return message
    for pattern, template in _RULES:
        m = pattern.fullmatch(message)
        if m is None:
            continue
        if callable(template):
            return template(m)
        return template.format(**m.groupdict())
    return message


def localize_all(messages: list[str], lang: str) -> list[str]:
    return [localize(m, lang) for m in messages]


def known(message: str) -> bool:
    """Has ``localize`` a Polish form for this message? (tests: every server message does)."""
    return any(p.fullmatch(message) for p, _t in _RULES)

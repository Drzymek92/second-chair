"""The ONE list of interview languages the app offers (#2061, D20 bilingual by configuration).

Every place that names a language reads it from here: the prep prompts and plain validator
sentences (``prep``), the workspace API (``/api/workspace`` and ``/api/jobs/<slug>`` carry
``languages_view()``), and through that the pages' dropdowns — there is no second list in JS.

How the list was chosen: a session language must be one BOTH halves of the pipeline handle well —
speech-to-text (faster-whisper ``large-v3-turbo``, multilingual; its well-resourced languages) and
the analyser / prep model (Qwen3 family, multilingual). Kept: the European languages with large
Whisper training sets that a Polish-based recruiter meets in practice. Left out: languages where
Whisper is weak, so a transcript (and every finding quoting it) would be unreliable. The order is
the dropdown order: the two UI languages first, then the rest.

Validation is unchanged by this list: the server still accepts any well-formed 2-3 letter code
(an older job with another code keeps loading and saving — the pages add it as an extra option),
and still refuses a malformed one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LanguageInfo:
    code: str  # ISO 639-1, as Whisper names it
    english: str  # "Polish"
    polish: str  # "polski" (lower case, as Polish writes language names mid-sentence)
    native: str  # "polski", "Deutsch" — the language's own name
    pl_adverb: str  # "po polsku" — "a wording in Polish" reads "sformułowanie po polsku"


SUPPORTED: tuple[LanguageInfo, ...] = (
    LanguageInfo("pl", "Polish", "polski", "polski", "po polsku"),
    LanguageInfo("en", "English", "angielski", "English", "po angielsku"),
    LanguageInfo("de", "German", "niemiecki", "Deutsch", "po niemiecku"),
    LanguageInfo("cs", "Czech", "czeski", "čeština", "po czesku"),
    LanguageInfo("sk", "Slovak", "słowacki", "slovenčina", "po słowacku"),
    LanguageInfo("uk", "Ukrainian", "ukraiński", "українська", "po ukraińsku"),
    LanguageInfo("ro", "Romanian", "rumuński", "română", "po rumuńsku"),
    LanguageInfo("hu", "Hungarian", "węgierski", "magyar", "po węgiersku"),
    LanguageInfo("es", "Spanish", "hiszpański", "español", "po hiszpańsku"),
    LanguageInfo("fr", "French", "francuski", "français", "po francusku"),
    LanguageInfo("it", "Italian", "włoski", "italiano", "po włosku"),
    LanguageInfo("pt", "Portuguese", "portugalski", "português", "po portugalsku"),
    LanguageInfo("nl", "Dutch", "niderlandzki", "Nederlands", "po niderlandzku"),
)

BY_CODE: dict[str, LanguageInfo] = {lang.code: lang for lang in SUPPORTED}

# English names by code — the shape ``prep`` used before this module (prompts, plain sentences).
LANGUAGE_NAMES: dict[str, str] = {lang.code: lang.english for lang in SUPPORTED}


def is_supported(code: str) -> bool:
    return code in BY_CODE


def name(code: str, ui: str = "en") -> str | None:
    """The language's name in the interface language (``en`` / ``pl``), or None if unknown."""
    info = BY_CODE.get(code)
    if info is None:
        return None
    return info.polish if ui == "pl" else info.english


def languages_view() -> list[dict[str, Any]]:
    """What the pages build their dropdowns from (order = dropdown order)."""
    return [
        {"code": i.code, "names": {"en": i.english, "pl": i.polish}, "native": i.native}
        for i in SUPPORTED
    ]

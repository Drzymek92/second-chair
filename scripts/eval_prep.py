"""Measure D29 interview-prep DRAFT quality (``prep.draft_job_prep``) on the real chat model (#2042).

Runs the real drafter on the committed SYNTHETIC offers in ``tests/fixtures/prep_eval/`` and
scores every draft with PURE, deterministic scorers (fw:D2 — no LLM judges the draft):

- first-try valid / repair used / wall time (from ``PrepStats``)
- grounded % (requirements whose ``source_quote`` is in the offer), language coverage, plan sum
- ``nonlang_in_lc``  — questions placed in "language check" without ``assesses_language``
- ``hypothetical``   — hypothetical phrasing anywhere in a wording, per language:
  en ``how would you|what would you|imagine`` (+ ``how you would|how you'd``, the embedded form
  "walk us through how you would …"); pl ``jak byś|jakbyś|jak by(ś|łby)|co byś|wyobraź``.
  #2373: only ``experience`` questions count (a missing kind = experience, the pre-#2373 rule) —
  a technical / knowledge "Explain how … would" is allowed by the prompt, not penalised
- ``type mix``       — #2373: the questions' kind counts vs the requested ratio (the draft's
  ``kind_ratio``, else the default) applied to the number of questions the draft has, the same
  largest-remainder rule as the validator; ``kind_mix_ok`` = every type within ±1
- ``closed``         — a yes/no OPENER (start of the wording): en ``do|have|are|can|did you``,
  pl ``czy``
- ``unlinked``       — requirements no question links; ``unprobed_musts`` — the 'must' ones
- prompt tokens of the first and the repair call (each reply's usage, recorded per call by a thin
  wrapper around the provider) and the truncation signals that fired

A question is counted once even when several of its wordings match. Judgement-only quality (does a
question really probe the requirement it links?) is NOT scored here — read the saved drafts.

Usage (the live model needs Ollama; run it through the GPU lease board from the repo root):

    python -m commons.coordination.gpu run --vram 10500 --label "sc prep quality" -- \\
        timeout 1800 python projects/recruiter_copilot/scripts/eval_prep.py --runs 2 --out <dir>
    python scripts/eval_prep.py --offers en_data --runs 1        # one offer
    python scripts/eval_prep.py --rescore <drafts_dir>           # score saved drafts, no model
    python scripts/eval_prep.py --prep-profile api --model <m>   # draft on the api provider
        (D12 amendment 11-26; key from the env only — OPENAI_BASE_URL may point at Ollama's /v1
        for a no-egress round trip). Every row and summary.md name the provider and model.

Every run starts from an EMPTY Ollama prompt cache (D23; ``--warm`` opts out). Output: one JSONL row
per run + ``summary.md`` + the drafts, in ``--out`` (default ``scripts/outputs/prep_eval_<stamp>/``).
The scorers are unit-tested offline in ``tests/test_eval_prep.py`` — no model, no GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from recruiter_copilot import prep  # noqa: E402
from recruiter_copilot import workspace as ws  # noqa: E402
from recruiter_copilot.models import (  # noqa: E402
    DEFAULT_QUESTION_KIND,
    QUESTION_KINDS,
    Languages,
    to_dict,
)

FIXTURES = PROJECT / "tests" / "fixtures" / "prep_eval"

# key → (job title, offer file, session languages). All synthetic.
OFFERS: dict[str, tuple[str, str, Languages]] = {
    "pl_backend": ("Programista Backend (Python)", "offer_pl_backend.md", Languages("pl", "en")),
    "en_data": ("Data Engineer", "offer_en_data.md", Languages("en")),
    "mixed_support": (
        "Technical Support Engineer L2",
        "offer_mixed_support.md",
        Languages("pl", "en", assess_language="en"),
    ),
}

HYPOTHETICAL: dict[str, re.Pattern[str]] = {
    "en": re.compile(
        r"\b(how would you|what would you|how you would|how you'd|imagine)\b", re.IGNORECASE
    ),
    "pl": re.compile(r"\b(jak ?byś|jak by(ś|łby)|co byś|wyobraź)", re.IGNORECASE),
}
CLOSED: dict[str, re.Pattern[str]] = {
    "en": re.compile(r"^\W*(do|have|are|can|did) you\b", re.IGNORECASE),
    "pl": re.compile(r"^\W*czy\b", re.IGNORECASE),
}

COUNT_KEYS = (
    "nonlang_in_lc",
    "hypothetical",
    "closed",
    "unlinked",
    "unprobed_musts",
    "unlinked_questions",
    "nice_missing",
)

# ── #2374 (W4b): the Polish-wording rubric — ``pl`` wordings only, deterministic ─────────────
# 2nd person singular (the informal "ty"): imperatives a question opens with, past/conditional
# -łeś/-łaś/-łbyś, "jesteś", the pronoun and "twój" forms, and present-tense -asz/-esz/-isz/-ysz
# verbs (minus the few nouns/pronouns that end the same way).
PL_IMPERATIVES_2SG = (
    "opowiedz",
    "opisz",
    "wyjaśnij",
    "wytłumacz",
    "podaj",
    "przedstaw",
    "wymień",
    "powiedz",
    "omów",
    "porównaj",
    "pokaż",
    "przybliż",
    "scharakteryzuj",
    "zdefiniuj",
    "daj",
    "podziel",
    "przejdź",
    "zastanów",
    "oceń",
    "wskaż",
    "określ",
    "uzasadnij",
    "zaproponuj",
    "rozważ",
    "wyobraź",
    "spróbuj",
    "przeprowadź",
    "oprowadź",
    "zilustruj",
    "naszkicuj",
)
_PL_WORD = r"[a-ząćęłńóśźż]"
PL_2SG = re.compile(
    r"(?<!\w)(?:"
    + "|".join(PL_IMPERATIVES_2SG)
    + r"|\w+(?:łeś|łaś|łbyś|łabyś)|jesteś|ty|ciebie|tobie|tobą|cię"
    r"|tw(?:ój|oj\w*|ym|ymi|ych|e|ej)"
    r")(?!\w)",
    re.IGNORECASE,
)
PL_PRESENT_2SG = re.compile(r"(?<!\w)\w+(?:asz|esz|isz|ysz)(?!\w)", re.IGNORECASE)
# words ending like a 2sg verb that are not one (1pl/2pl possessives, a few nouns)
PL_NOT_2SG = frozenset({"nasz", "wasz", "mysz", "afisz", "gulasz", "pasz"})
# a gender split written out: "opisał/a", "gotowy/a", "zrobił(a)" — never "i/lub", "CI/CD"
PL_SLASH = re.compile(rf"(?<!\w)\w*{_PL_WORD}(?:/{_PL_WORD}\w*|\({_PL_WORD}{{1,4}}\))(?!\w)")
PL_NOT_SLASH = frozenset({"i/lub", "lub/i"})


def is_gender_split(word: str) -> bool:
    """A short ending after the slash ("opisał/a") or in brackets ("zrobił(a)"), or two words
    sharing a 3-letter stem ("kolegą/koleżanką"); not "frontend/backend", "i/lub"."""
    if word in PL_NOT_SLASH:
        return False
    if "(" in word:
        return True
    left, _, right = word.partition("/")
    return len(right) <= 4 or left[:3].casefold() == right[:3].casefold()


# gendered past / conditional about the candidate: 2sg -łeś/-łaś, or an l-form next to Pan/Pani
# ("musiał Pan", "Pani zrobiła", "Pan nie prowadził"); "był Pana udział" agrees with the noun
PL_GENDERED = re.compile(
    r"(?<!\w)(?:\w+(?:łeś|łaś|łbyś|łabyś)"
    r"|\w+ł(?:a|o)?(?:by)?\s+(?:Pan|Pani)(?:/Pani)?(?!\w)"
    r"|(?:Pan|Pani)(?:/Pani)?\s+(?:\w+\s+)?\w+ł(?:a)?(?:by)?)(?!\w)"
)
PL_PAN_PANI = re.compile(r"(?<!\w)(?:Pan(?:a|u|em|ie|i|ią)?)(?!\w)")

# G34 (#2402): what code CAN catch of the 12-07 native read (stiffness and meaning drift stay a
# native read). (1) A foreign name left in the nominative after a preposition that needs another
# case: "między Kafka a RabbitMQ" (→ "między Kafką a …"). A name = a Title-case ASCII token
# ("Kafka", "Docker"; camel-case / all-caps names such as "RabbitMQ", "FastAPI", "SQL" are left
# out: Polish usually leaves them undeclined). After między / nad / pod / przed (instrumental) a
# bare consonant or a nominative -a ending is a hit; after z / ze only a bare consonant (-a is a
# valid masculine genitive there: "z Pythona"). "-em" is already the instrumental ("Dockerem").
PL_CASE_PREP = re.compile(
    r"(?<!\w)(?P<prep>(?i:między|nad|pod|przed|ze|z))\s+(?P<a>[A-Z][a-z]+)"
    r"(?:\s+(?:a|i|oraz)\s+(?P<b>[A-Z][a-z]+))?(?!\w)"
)
PL_VOWELS = frozenset("aeiouy")


def is_uninflected_name(name: str, prep_word: str) -> bool:
    """G34: is ``name`` (a Title-case ASCII token) still in the nominative after ``prep_word``?"""
    low = name.casefold()
    if PL_PAN_PANI.fullmatch(name) or low.endswith("em") or len(low) < 3:
        return False
    if low[-1] not in PL_VOWELS:
        return True
    return low[-1] == "a" and prep_word.casefold() not in ("z", "ze")


# (2) "się" closing a sentence after the verb ("Jak to rozwiązywało się?" → "Jak to się
# rozwiązało?"): Polish puts the clitic early, so a sentence of 3+ words that ENDS on "się" is
# flagged. A short "Udało się?" is not. Mid-sentence word order is not judged.
PL_SENTENCE = re.compile(r"[^.?!]+")


def sentence_final_sie(wording: str) -> list[str]:
    """G34: the last two words of every sentence (3+ words) that ends on "się"."""
    out: list[str] = []
    for m in PL_SENTENCE.finditer(wording or ""):
        words = re.findall(r"\w+", m.group(0))
        if len(words) >= 3 and words[-1].casefold() == "się":
            out.append(f"{words[-2]} {words[-1]}")
    return out


PL_KEYS = ("pl_2sg", "pl_slash", "pl_gendered", "pl_terms", "pl_pan_pani", "pl_case", "pl_sie")


# ── pure scorers (on the draft.json dict shape) ─────────────────────────────────────────────


def _wordings(question: dict[str, Any]) -> dict[str, str]:
    text = question.get("text") or {}
    return {k: v for k, v in text.items() if isinstance(v, str)}


def _matching(draft: dict[str, Any], patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """Question ids with at least one wording matched by its language's pattern."""
    out: list[str] = []
    for q in draft.get("questions", []):
        for lang, wording in _wordings(q).items():
            pattern = patterns.get(lang)
            if pattern is not None and pattern.search(wording.strip()):
                out.append(q.get("id", ""))
                break
    return out


def _kind(question: dict[str, Any]) -> str:
    kind = question.get("kind") or DEFAULT_QUESTION_KIND
    return kind if kind in QUESTION_KINDS else DEFAULT_QUESTION_KIND


def hypothetical_questions(draft: dict[str, Any]) -> list[str]:
    """#2373: hypothetical phrasing in an ``experience`` question only (the one past-only kind)."""
    experience = [q for q in draft.get("questions", []) if _kind(q) == "experience"]
    return _matching({**draft, "questions": experience}, HYPOTHETICAL)


def kind_mix(draft: dict[str, Any], tolerance: int = prep.KIND_TOLERANCE) -> dict[str, Any]:
    """#2373: the type-mix metric — ``kind_counts`` (what the draft has), ``kind_requested``
    (``prep.kind_counts`` of its ratio over its own question count — the validator's rule),
    ``kind_mix_ok`` (every type within ``tolerance``) and the worst deviation."""
    qs = draft.get("questions", [])
    ratio = draft.get("kind_ratio") or prep.DEFAULT_KIND_RATIO
    got = dict.fromkeys(QUESTION_KINDS, 0)
    for q in qs:
        got[_kind(q)] += 1
    want = prep.kind_counts(ratio, len(qs))
    worst = max(abs(got[k] - want[k]) for k in QUESTION_KINDS) if qs else 0
    return {
        "kind_counts": got,
        "kind_requested": want,
        "kind_max_dev": worst,
        "kind_mix_ok": bool(qs) and worst <= tolerance,
    }


def closed_questions(draft: dict[str, Any]) -> list[str]:
    return _matching(draft, CLOSED)


def nonlang_in_language_check(draft: dict[str, Any]) -> list[str]:
    """Question ids in the "language check" section that do not have ``assesses_language``."""
    assesses = {q.get("id"): bool(q.get("assesses_language")) for q in draft.get("questions", [])}
    out: list[str] = []
    for s in (draft.get("plan") or {}).get("sections", []):
        if prep.normalise_section_name(str(s.get("name", ""))) == prep.LANGUAGE_CHECK:
            out.extend(qid for qid in s.get("question_ids", []) if not assesses.get(qid, False))
    return out


def unlinked_requirements(draft: dict[str, Any], kind: str | None = None) -> list[str]:
    """Requirement ids (optionally of one ``kind``) that no question lists in requirement_ids."""
    linked = {rid for q in draft.get("questions", []) for rid in q.get("requirement_ids", [])}
    return [
        r.get("id", "")
        for r in draft.get("requirements", [])
        if r.get("id") not in linked and (kind is None or r.get("kind") == kind)
    ]


def unlinked_questions(draft: dict[str, Any]) -> list[str]:
    """Question ids with an empty requirement_ids list."""
    return [q.get("id", "") for q in draft.get("questions", []) if not q.get("requirement_ids")]


_NICE_HEADING = re.compile(r"^#+\s*(nice to have|mile widziane)\s*$", re.IGNORECASE)


def nice_lines_without_requirement(draft: dict[str, Any], offer: str) -> list[str]:
    """Bullet lines under the offer's '## Nice to have' / '## Mile widziane' heading that no
    requirement's source_quote overlaps (the fixtures' markdown shape; independent of prep's
    own heading parser so the scorer does not grade the code with itself)."""
    lines: list[str] = []
    in_nice = False
    for line in offer.splitlines():
        if line.startswith("#"):
            in_nice = bool(_NICE_HEADING.match(line.strip()))
        elif in_nice and line.startswith("- "):
            lines.append(line[2:].strip())
    quotes = [prep.normalise_text(r.get("source_quote") or "") for r in draft["requirements"]]

    def covered(line: str) -> bool:
        n = prep.normalise_text(line)
        return any(q and (q in n or n in q) for q in quotes)

    return [ln for ln in lines if not covered(ln)]


def score_draft(draft: dict[str, Any], offer: str | None = None) -> dict[str, Any]:
    """All deterministic quality numbers for one draft (draft.json shape); ``offer`` enables the
    nice-to-have coverage count."""
    langs = list(draft.get("languages") or [])
    qs = draft.get("questions", [])
    reqs = draft.get("requirements", [])
    covered = sum(all((_wordings(q).get(lang) or "").strip() for lang in langs) for q in qs)
    plan = draft.get("plan") or {}
    sections = plan.get("sections", [])
    total = sum(int(s.get("minutes", 0)) for s in sections)
    target = plan.get("target_minutes", draft.get("target_minutes", 0))
    return {
        "n_requirements": len(reqs),
        "n_questions": len(qs),
        "grounded_pct": round(
            100 * sum(bool(r.get("grounded")) for r in reqs) / max(1, len(reqs)), 1
        ),
        "languages": ",".join(langs),
        "lang_coverage": f"{covered}/{len(qs)}",
        "plan_sum": f"{total}/{target}",
        "sections": [f"{s.get('name')}:{s.get('minutes')}" for s in sections],
        "assesses_language": sum(bool(q.get("assesses_language")) for q in qs),
        "nonlang_in_lc": nonlang_in_language_check(draft),
        "hypothetical": hypothetical_questions(draft),
        "closed": closed_questions(draft),
        "unlinked": unlinked_requirements(draft),
        "unprobed_musts": unlinked_requirements(draft, "must"),
        "unlinked_questions": unlinked_questions(draft),
        "nice_missing": nice_lines_without_requirement(draft, offer) if offer else [],
        **kind_mix(draft),  # #2373
        **pl_rubric(draft),  # #2374
    }


def pl_hits(wording: str) -> dict[str, list[str]]:
    """#2374: the rubric's hits in ONE Polish wording, per category (the words found)."""
    two = [m.group(0) for m in PL_2SG.finditer(wording)]
    two += [
        m.group(0)
        for m in PL_PRESENT_2SG.finditer(wording)
        if m.group(0).casefold() not in PL_NOT_2SG
    ]
    return {
        "pl_2sg": two,
        "pl_slash": [m.group(0) for m in PL_SLASH.finditer(wording) if is_gender_split(m.group(0))],
        "pl_gendered": [
            m.group(0)
            for m in PL_GENDERED.finditer(wording)
            if not prep.PL_L_NOUNS & set(re.findall(r"\w+", m.group(0).casefold()))
        ],
        "pl_terms": [word for word, _term in prep.pl_term_hits(wording)],
        "pl_pan_pani": [m.group(0) for m in PL_PAN_PANI.finditer(wording)],
        "pl_case": [  # G34
            f"{m.group('prep')} {name}"
            for m in PL_CASE_PREP.finditer(wording)
            for name in (m.group("a"), m.group("b"))
            if name and is_uninflected_name(name, m.group("prep"))
        ],
        "pl_sie": sentence_final_sie(wording),  # G34
    }


def pl_rubric(draft: dict[str, Any]) -> dict[str, Any]:
    """#2374: the Polish-wording rubric of one draft — per category the ids of the questions
    whose ``pl`` wording has a hit (``PL_KEYS``), ``pl_words`` the words found, ``pl_questions``
    how many questions have a Polish wording, and the review pass's record (``pl_review``:
    ran / fell back / wall time / backend / model; empty for a draft made before W4b)."""
    out: dict[str, Any] = {k: [] for k in PL_KEYS}
    words: dict[str, list[str]] = {k: [] for k in PL_KEYS}
    n = 0
    for q in draft.get("questions", []):
        wording = _wordings(q).get("pl", "")
        if not wording.strip():
            continue
        n += 1
        for key, found in pl_hits(wording).items():
            if found:
                out[key].append(q.get("id", ""))
                words[key] += found
    review = draft.get("pl_review") or {}
    return {
        **out,
        "pl_words": words,
        "pl_questions": n,
        "pl_register": draft.get("pl_register", ""),
        "pl_review_ran": bool(review.get("ran")),
        "pl_review_fell_back": bool(review.get("fell_back")),
        "pl_review_s": review.get("wall_seconds", 0.0) if review.get("ran") else None,
        "pl_review_route": (
            f"{review.get('backend', '')}:{review.get('model', '')}" if review.get("ran") else ""
        ),
    }


def stats_row(stats: dict[str, Any] | None, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """How the draft was obtained: PrepStats fields + per-call prompt tokens from the wrapper."""
    s = stats or {}
    return {
        "first_try_valid": bool(s.get("first_try_valid")),
        "repair_used": bool(s.get("repair_used")),
        "rescaled": bool(s.get("rescaled")),
        "calls": len(calls) or int(s.get("calls", 0)),
        "wall_s": s.get("wall_seconds", 0.0),
        "prompt_tok_first": calls[0]["input_tokens"] if calls else None,
        "prompt_tok_repair": calls[1]["input_tokens"] if len(calls) > 1 else None,
        "out_tok": [c["output_tokens"] for c in calls] or [int(s.get("output_tokens", 0))],
        "answer_chars": [c.get("answer_chars", 0) for c in calls],
        "truncation": sorted({sig for c in calls for sig in c["truncation"]}),
        "first_try_errors": list(s.get("first_try_errors", []))[:6],
        # #2373: how many of the first call's problems were about question kinds / the mix
        "first_try_kind_errors": sum("kind" in e for e in s.get("first_try_errors", [])),
    }


def _mean(values: list[float]) -> str:
    return f"{statistics.mean(values):.1f}" if values else "-"


def summarise(rows: list[dict[str, Any]]) -> str:
    """One markdown table row per offer (counts are means over the runs)."""
    head = (
        "| offer | runs | valid 1st | repair | time s | grounded % | langs | plan sum | "
        "non-lang in LC | hypothetical | closed | unlinked | unprobed musts | q w/o req | "
        "nice lines w/o req | n req | out tok | prompt tok 1st/repair | truncation | "
        "type mix ±1 |\n|" + "---|" * 20
    )
    lines = [head]
    for offer in dict.fromkeys(r["offer"] for r in rows):
        rs = [r for r in rows if r["offer"] == offer]
        ok = [r for r in rs if r.get("valid")]
        mix = f"{sum(bool(r.get('kind_mix_ok')) for r in ok)}/{len(ok)}"  # #2373, valid drafts
        counts = {k: _mean([len(r[k]) for r in ok]) for k in COUNT_KEYS}
        tok1 = sorted({r.get("prompt_tok_first") for r in rs if r.get("prompt_tok_first")})
        tok2 = sorted({r.get("prompt_tok_repair") for r in rs if r.get("prompt_tok_repair")})
        trunc = sorted({t for r in rs for t in r.get("truncation", [])})
        lines.append(
            f"| {offer} | {len(rs)} | {sum(r.get('first_try_valid', False) for r in rs)}/{len(rs)} "
            f"| {sum(r.get('repair_used', False) for r in rs)}/{len(rs)} "
            f"| {_mean([r.get('wall_s') or 0.0 for r in rs])} "
            f"| {_mean([r['grounded_pct'] for r in ok])} "
            f"| {' '.join(sorted({r['lang_coverage'] for r in ok})) or '-'} "
            f"| {' '.join(sorted({r['plan_sum'] for r in ok})) or '-'} "
            f"| {counts['nonlang_in_lc']} | {counts['hypothetical']} | {counts['closed']} "
            f"| {counts['unlinked']} | {counts['unprobed_musts']} "
            f"| {counts['unlinked_questions']} | {counts['nice_missing']} "
            f"| {_mean([r['n_requirements'] for r in ok])} "
            f"| {_mean([sum(r.get('out_tok') or [0]) for r in rs])} "
            f"| {','.join(map(str, tok1)) or '-'}/{','.join(map(str, tok2)) or '-'} "
            f"| {','.join(trunc) or '-'} | {mix} |"
        )
    valid = [r for r in rows if r.get("valid")]
    if rows:  # #2373: the run's totals — the share of drafts within ±1, first-try valid, wall time
        lines.append(
            f"\nAll offers: valid 1st {sum(r.get('first_try_valid', False) for r in rows)}"
            f"/{len(rows)} · type mix within ±1 {sum(bool(r.get('kind_mix_ok')) for r in valid)}"
            f"/{len(valid)} valid drafts · mean time {_mean([r.get('wall_s') or 0.0 for r in rows])}"
            " s"
        )
    pl_lines = summarise_pl(rows)
    if pl_lines:
        lines += ["", pl_lines]
    return "\n".join(lines)


def summarise_pl(rows: list[dict[str, Any]]) -> str:
    """#2374: the Polish-wording table — per offer with Polish, the mean number of questions
    with a hit per category over the valid drafts, the register, and the review pass (ran /
    fell back of the valid drafts, mean added wall time). "" when no offer has Polish."""
    head = (
        "Polish wording (questions with a hit, mean over valid drafts):\n\n"
        "| offer | valid | pl questions | register | 2sg | slash | gendered past | term hits | "
        "Pan/Pani | name case | final się | review ran | fell back | review s |\n|" + "---|" * 14
    )
    out = [head]
    for offer in dict.fromkeys(r["offer"] for r in rows):
        ok = [r for r in rows if r["offer"] == offer and r.get("valid")]
        if not any(r.get("pl_questions") for r in ok):
            continue
        times = [r["pl_review_s"] for r in ok if r.get("pl_review_s") is not None]
        out.append(
            f"| {offer} | {len(ok)} | {_mean([r['pl_questions'] for r in ok])} "
            f"| {' '.join(sorted({r.get('pl_register') or '-' for r in ok}))} "
            + "".join(f"| {_mean([len(r[k]) for r in ok])} " for k in PL_KEYS)
            + f"| {sum(r.get('pl_review_ran', False) for r in ok)}/{len(ok)} "
            f"| {sum(r.get('pl_review_fell_back', False) for r in ok)}/{len(ok)} "
            f"| {_mean(times)} |"
        )
    return "\n".join(out) if len(out) > 1 else ""


def parse_ratio(text: str | None) -> dict[str, int] | None:
    """``--kind-ratio 40,25,20,15`` (experience, technical, knowledge, behavioural) → the ratio;
    None = the default. Raises ``prep.PrepError`` when it is not whole shares adding up to 100."""
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != len(QUESTION_KINDS) or not all(p.lstrip("-").isdigit() for p in parts):
        raise prep.PrepError([f"--kind-ratio needs {len(QUESTION_KINDS)} whole numbers"])
    return prep.kind_ratio(dict(zip(QUESTION_KINDS, map(int, parts))))


# ── the live run ────────────────────────────────────────────────────────────────────────────


@dataclass
class RecordingChat:
    """Wraps a provider and records each reply's usage, so first and repair calls are separate."""

    inner: Any
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __getattr__(self, name: str) -> Any:  # model_name, context_window, reset_prompt_cache …
        return getattr(self.inner, name)

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        reply = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.calls.append(
            {
                "input_tokens": int(getattr(reply, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(reply, "output_tokens", 0) or 0),
                "truncation": list(getattr(reply, "truncation_signals", ()) or ()),
                "sent_chars": len(prompt) + len(system or ""),
                # #2047: the visible answer's length; thinking is not returned (#2012), so a
                # think-on reply's thinking tokens ≈ output_tokens − answer_chars / chars-per-token
                "answer_chars": len(str(getattr(reply, "text", "") or "")),
            }
        )
        return reply


def eval_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """``--prep-profile`` / ``--model`` as settings overrides (CLI > env > default). ``--model``
    names the API model on an api run (``PREP_CHAT_MODEL``) and the Ollama model on local."""
    overrides: dict[str, Any] = {
        "prep_profile": args.prep_profile,
        "prep_thinking": getattr(args, "prep_thinking", None),  # #2047
        "pl_register": getattr(args, "pl_register", None),  # #2374
        "pl_review": getattr(args, "pl_review", None),
        "pl_review_thinking": getattr(args, "pl_review_thinking", None),  # G32
    }
    if args.model:
        env_api = (os.environ.get("PREP_PROFILE") or os.environ.get("PROFILE") or "").lower()
        api = (args.prep_profile or env_api) == "api"
        overrides["prep_chat_model" if api else "ollama_model"] = args.model
    return overrides


def provider_and_model(chat: Any) -> tuple[str, str]:
    """The provider label and model of a chat provider (``ollama:qwen3:14b`` → ollama)."""
    name = str(getattr(chat, "name", "") or "")
    return name.partition(":")[0], str(getattr(chat, "model_name", "") or "")


def run_one(
    root: Path,
    offer_key: str,
    chat: RecordingChat,
    drafts_dir: Path,
    run: int,
    warm: bool,
    ratio: dict[str, int] | None = None,
    register: str = prep.DEFAULT_PL_REGISTER,
    reviewer: RecordingChat | None = None,
) -> dict[str, Any]:
    title, fname, langs = OFFERS[offer_key]
    job = ws.create_job(root, title, langs)
    ws.add_offer_docs(job, [FIXTURES / fname])
    cold = None if warm else bool(getattr(chat.inner, "reset_prompt_cache", lambda: False)())
    chat.calls = []
    if reviewer is not None:
        reviewer.calls = []  # #2374: the review call is recorded apart from first / repair
    row: dict[str, Any] = {"offer": offer_key, "run": run, "cold_reset": cold}
    t0 = time.perf_counter()
    try:
        prep.draft_job_prep(job, chat, ratio=ratio, register=register, reviewer=reviewer)
    except prep.PrepError as e:
        row.update(valid=False, reasons=e.reasons[:10])
        row.update(stats_row(to_dict(e.stats) if e.stats else None, chat.calls))
    else:
        saved = drafts_dir / f"{offer_key}_run{run}.json"
        shutil.copyfile(job / prep.DRAFT_FILE, saved)
        as_dict = json.loads(saved.read_text(encoding="utf-8"))
        row.update(valid=True, **stats_row(as_dict.get("stats"), chat.calls))
        row.update(score_draft(as_dict, (FIXTURES / fname).read_text(encoding="utf-8")))
        row["warnings"] = as_dict.get("warnings", [])
        row["language_moves"] = (as_dict.get("stats") or {}).get("language_moves", [])
        row["repair_cuts"] = (as_dict.get("stats") or {}).get("repair_cuts", [])
        row["added_nice"] = (as_dict.get("stats") or {}).get("added_nice", [])
        row["linked_questions"] = (as_dict.get("stats") or {}).get("linked_questions", [])
        row["placed_questions"] = (as_dict.get("stats") or {}).get("placed_questions", [])
        review = as_dict.get("pl_review") or {}
        row["pl_review_note"] = review.get("note", "")
        row["pl_review_changed"] = review.get("changed", [])
    row["total_s"] = round(time.perf_counter() - t0, 1)
    return row


def rescore(folder: Path) -> list[dict[str, Any]]:
    """Score saved drafts (``<offer>_run<n>.json``) without a model."""
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*_run*.json")):
        offer, _, run = path.stem.rpartition("_run")
        if offer not in OFFERS:
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        row = {"offer": offer, "run": int(run), "valid": True}
        row.update(stats_row(d.get("stats"), []))
        row.update(score_draft(d, (FIXTURES / OFFERS[offer][1]).read_text(encoding="utf-8")))
        rows.append(row)
    return rows


def register_offer(key: str, title: str, path: Path, langs: str, assess: str = "") -> None:
    """#2374: add an offer file to ``OFFERS`` (absolute path; ``langs`` = "pl,en")."""
    codes = [c.strip() for c in langs.split(",") if c.strip()]
    OFFERS[key] = (
        title,
        str(path.resolve()),
        Languages(codes[0], codes[1] if len(codes) > 1 else None, assess_language=assess or None),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D29 interview-prep draft quality eval (#2042)")
    ap.add_argument("--runs", type=int, default=2, help="runs per offer (default 2)")
    ap.add_argument("--offers", default=",".join(OFFERS), help=f"comma list of {', '.join(OFFERS)}")
    ap.add_argument("--warm", action="store_true", help="skip the cold prompt-cache reset (D23)")
    ap.add_argument("--out", default=None, help="output folder (must not exist or be empty)")
    ap.add_argument("--rescore", metavar="DRAFTS_DIR", default=None, help="score saved drafts")
    ap.add_argument(
        "--prep-profile",
        choices=["local", "api"],
        default=None,
        help="draft with the local model or the api provider (D12 amendment 11-26; default: "
        "PREP_PROFILE, else PROFILE). api needs OPENAI_API_KEY or ANTHROPIC_API_KEY in the env",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="the model to draft with: PREP_CHAT_MODEL on api, OLLAMA_MODEL on local",
    )
    ap.add_argument(
        "--prep-thinking",
        dest="prep_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="local drafts with thinking on/off (#2047; default: PREP_THINKING, else on)",
    )
    ap.add_argument(
        "--kind-ratio",
        default=None,
        help="#2373 question-type mix in percent: experience,technical,knowledge,behavioural "
        "(default 40,25,20,15)",
    )
    ap.add_argument(
        "--pl-register",
        choices=["formal", "informal"],
        default=None,
        help="#2374 Polish register (default: PREP_PL_REGISTER, else formal)",
    )
    ap.add_argument(
        "--pl-review",
        dest="pl_review",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="#2374 the PL review pass on the pl_wording row (default: PREP_PL_REVIEW, else on)",
    )
    ap.add_argument(
        "--pl-review-thinking",
        dest="pl_review_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="G32: the local review pass with thinking on/off while the draft keeps "
        "--prep-thinking (default: PREP_PL_REVIEW_THINKING, else on)",
    )
    # #2374: one extra offer from a file (e.g. a public job ad copied to a scratch folder); its
    # drafts go to --out like the rest. Never point it at candidate data.
    ap.add_argument("--offer-file", default=None, help="an extra offer file (absolute path)")
    ap.add_argument("--offer-key", default="file", help="the extra offer's key (default file)")
    ap.add_argument("--offer-title", default="Job", help="the extra offer's job title")
    ap.add_argument(
        "--offer-languages",
        default="pl,en",
        help="the extra offer's session languages: primary[,secondary] (default pl,en)",
    )
    ap.add_argument("--offer-assess", default="", help="the extra offer's assessed language")
    args = ap.parse_args(argv)
    try:
        ratio = parse_ratio(args.kind_ratio)
    except prep.PrepError as e:
        print(f"bad --kind-ratio: {'; '.join(e.reasons)}", file=sys.stderr)
        return 2
    if args.offer_file:
        register_offer(
            args.offer_key,
            args.offer_title,
            Path(args.offer_file),
            args.offer_languages,
            args.offer_assess,
        )

    if args.rescore:
        rows = rescore(Path(args.rescore))
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
        print(summarise(rows))
        return 0

    offers = [o.strip() for o in args.offers.split(",") if o.strip()]
    unknown = [o for o in offers if o not in OFFERS]
    if unknown or args.runs < 1:
        print(f"unknown offer(s) {unknown} or --runs < 1", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
    out = Path(args.out) if args.out else PROJECT / "scripts" / "outputs" / f"prep_eval_{stamp}"
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty — pick a new --out", file=sys.stderr)
        return 2
    drafts_dir = out / "drafts"
    drafts_dir.mkdir(parents=True)
    results = out / "results.jsonl"

    from recruiter_copilot.config import load_settings  # noqa: PLC0415
    from recruiter_copilot.llm import (  # noqa: PLC0415
        OllamaProvider,
        build_feature_chat,
        build_prep_chat_provider,
    )

    settings = load_settings(overrides=eval_overrides(args), env_file=None)
    use_api = settings.effective_prep_profile().value == "api"
    chat = RecordingChat(build_prep_chat_provider(settings, use_api))
    provider, model = provider_and_model(chat.inner)
    reviewer = None  # #2374: the PL review pass on the pl_wording row (synthetic / public offers)
    if settings.pl_review:
        inner = build_feature_chat(settings, "pl_wording")
        if not settings.prep_thinking and isinstance(inner, OllamaProvider):
            inner = inner.without_thinking()
        reviewer = RecordingChat(inner)
    review_label = "off" if reviewer is None else " ".join(provider_and_model(reviewer.inner))
    if reviewer is not None and isinstance(reviewer.inner, OllamaProvider):  # G32: its thinking
        r_effort = str(getattr(reviewer.inner, "reasoning_effort", "") or "")
        review_label += " thinking " + ("off" if r_effort == "none" else "on")
    effort = str(getattr(chat.inner, "reasoning_effort", "") or "")
    thinking = "-" if use_api else ("off" if effort == "none" else "on")  # #2047
    if use_api:  # SI1: say what leaves the machine before the first call (synthetic offers only)
        print(
            f"!! the synthetic offers WILL be sent to {provider} ({model}) at "
            f"{settings.openai_base_url if provider == 'openai-compatible' else 'the Anthropic API'}",
            flush=True,
        )
    print(
        f"run_id {run_id} START provider {provider} model {model} thinking {thinking} context "
        f"{settings.ollama_context_tokens if not use_api else '-'} "
        f"{'warm' if args.warm else 'cold'} kind ratio "
        f"{ratio or prep.DEFAULT_KIND_RATIO} pl register {settings.pl_register} pl review "
        f"{review_label} → {out}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    try:
        for offer in offers:
            for run in range(1, args.runs + 1):
                row = run_one(
                    out / "ws",
                    offer,
                    chat,
                    drafts_dir,
                    run,
                    args.warm,
                    ratio,
                    settings.pl_register,
                    reviewer,
                )
                row.update(run_id=run_id, provider=provider, model=model, thinking=thinking)
                rows.append(row)
                with results.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        reset = getattr(chat.inner, "reset_prompt_cache", None)
        if reset is not None:
            reset()  # leave the GPU idle
    table = summarise(rows)
    (out / "summary.md").write_text(
        f"run_id {run_id} · provider {provider} · model {model} · thinking {thinking} · "
        f"kind ratio {ratio or prep.DEFAULT_KIND_RATIO} · pl register {settings.pl_register} · "
        f"pl review {review_label}\n\n"
        f"{table}\n",
        encoding="utf-8",
    )
    print(table)
    print(f"run_id {run_id} END", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

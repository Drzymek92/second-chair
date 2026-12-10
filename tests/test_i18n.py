"""Interface language PL/EN (#2062, D14 note 11-25) and the one language list (#2061, D20).

Static contracts (no JS runtime here; the real-DOM checks are in ``test_i18n_dom.py``):

- the catalogues: every key in both languages, same placeholders, Polish plurals complete;
- every key the pages use exists, and no hard-coded user-visible English is left in the pages
  (HTML text and attributes, and the string literals of their scripts);
- server messages that reach a page come in both languages (``ui_i18n.localize``, the validator's
  ``plain_reason``), the machine form (``error`` / ``errors``) unchanged;
- the language list has one source (``languages.py``), reaches the pages through the API, and the
  dropdown values round-trip into ``job.json`` and the interview's ``session.json``; old jobs load.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from test_workspace_app import make_client, new_job

from recruiter_copilot import languages, prep, ui_i18n
from recruiter_copilot.models import (
    InterviewPlan,
    JobSpec,
    Languages,
    PlanSection,
    Question,
    Requirement,
    RequirementKind,
    load_json,
    save_json,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "recruiter_copilot"
STATIC = SRC / "static"
PAGES = (
    "home.html",
    "job.html",
    "cockpit.html",
    "settings.html",  # settings: #2372
    "interviews.html",  # W6a (#2371): the top bar's new pages
    "candidates.html",
    "templates.html",
)
SCRIPTS = ("workspace.js", "i18n.js")
EN = ui_i18n.catalogue("en")
PL = ui_i18n.catalogue("pl")

# Brand and technical tokens that stay as they are in every language.
ALLOWED_TEXT = {"Second Chair", "CV", "KEEP_AUDIO", "JSON", "use strict", "second-chair analyse"}
KEY_NAMES = {"Escape", "Enter", "Home", "End"}  # KeyboardEvent.key values, not shown


def _placeholders(value: object) -> list[set[str]]:
    forms = value.values() if isinstance(value, dict) else [value]
    return [set(re.findall(r"\{(\w+)\}", str(f))) for f in forms]


# ── catalogues ──────────────────────────────────────────────────────────────────────────────


def test_every_key_exists_in_both_languages() -> None:
    assert len(EN) > 300  # the scanner below is live: the pages really are keyed
    assert set(EN) == set(PL), {"only en": set(EN) - set(PL), "only pl": set(PL) - set(EN)}


def test_values_are_strings_or_complete_plurals_with_the_same_placeholders() -> None:
    for key, en in EN.items():
        pl = PL[key]
        assert type(en) is type(pl), key
        if isinstance(en, dict):
            assert set(en) == set(ui_i18n.PLURAL_FORMS["en"]), key
            assert set(pl) == set(ui_i18n.PLURAL_FORMS["pl"]), key
            want = _placeholders(en)[0]
            assert all(p == want for p in _placeholders(en) + _placeholders(pl)), key
        else:
            assert isinstance(en, str) and en.strip(), key
            assert _placeholders(en) == _placeholders(pl), key


def test_polish_plural_forms() -> None:
    q = PL["count.questions"]
    assert (q["one"], q["few"], q["many"]) == ("{n} pytanie", "{n} pytania", "{n} pytań")
    assert PL["count.chars"]["many"] == "{n} znaków" and PL["count.lines"]["few"] == "{n} wiersze"
    # the server's own rule is CLDR's for integers: 1 / 2-4 (not 12-14) / the rest
    forms = {
        n: ui_i18n.plural_pl(n, "one", "few", "many") for n in (1, 2, 4, 5, 12, 14, 21, 22, 25)
    }
    assert forms == {
        1: "one",
        2: "few",
        4: "few",
        5: "many",
        12: "many",
        14: "many",
        21: "many",
        22: "few",
        25: "many",
    }


def test_polish_is_not_a_copy_of_english() -> None:
    same = [k for k, v in EN.items() if PL[k] == v and isinstance(v, str)]
    # only names that are the same in both: the language names, "model", "plan", the title
    assert set(same) <= {
        "ui_lang.en",
        "ui_lang.pl",
        "ed.model",
        "home.tpl_plan",
        "job.title_tpl",
        "task.failed_error",
        "cd.cv",  # #2375: "CV" in both
        "nav.menu",  # W6a: "Menu" in both
    }, same


# ── the pages use keys, and only keys that exist ────────────────────────────────────────────


def _scripts(name: str) -> str:
    text = (STATIC / name).read_text(encoding="utf-8")
    if name.endswith(".js"):
        return text
    return "\n".join(re.findall(r"<script>(.*?)</script>", text, flags=re.S))


DYNAMIC_PREFIXES = {  # t(prefix + value): every value the code can pass
    "state.": ("pending", "asked", "answered", "skipped"),
    "mark.": ("pending", "asked", "answered", "skipped"),
    "speaker.": ("interviewer", "candidate", "unknown"),
    "section.": prep.PLAN_SECTIONS,
    "ivstatus.": ("no transcript", "transcript", "report"),
    "ivstate.": ("prepared", "consent recorded", "captured", "analysed"),  # W6a (#2371)
    "display.theme.": ("system", "light", "dark", "contrast"),
    "display.size.": ("s", "m", "l", "xl"),
    "display.font.": ("sans", "serif", "mono"),
    "ui_lang.": ui_i18n.UI_LANGS,
    "home.step": ("1", "2", "3", "4", "5"),
    "cvw.cue_": ("contact", "linkedin", "consent", "dates"),  # #2375 (heading/title: as written)
    "sp.key_state.": ("none", "memory", "remembered", "env"),  # #2372 Settings page
    "sp.runs.": ("local", "api"),
    "sp.key_": ("anthropic", "openai"),
}


def _used_keys() -> set[str]:
    keys: set[str] = set()
    for name in PAGES:
        html = (STATIC / name).read_text(encoding="utf-8")
        keys |= set(re.findall(r'data-(?:i18n|i18n-rich|tk)="([^"]+)"', html))
        for spec in re.findall(r'data-i18n-attr="([^"]+)"', html):
            keys |= {pair.split("=", 1)[1] for pair in spec.split(";")}
    namespaces = {k.split(".", 1)[0] for k in EN}
    for name in (*PAGES, *SCRIPTS):
        # every literal shaped like a key in a catalogue namespace — t("…"), setText(el, "…"),
        # setLive("…"), {key: "…"} and both arms of t(cond ? "…" : "…")
        for lit in string_literals(_scripts(name)):
            if re.fullmatch(r"[a-z_0-9]+\.[a-z_0-9.]+", lit) and lit.split(".")[0] in namespaces:
                if lit not in EN and any(k.startswith(lit) for k in EN):
                    continue  # a prefix completed in code (t("state." + s)): DYNAMIC_PREFIXES
                keys.add(lit)
    for prefix, values in DYNAMIC_PREFIXES.items():
        keys |= {prefix + v for v in values}
    return keys


def test_every_key_the_pages_use_is_in_the_catalogues() -> None:
    used = _used_keys()
    assert len(used) > 250, len(used)
    missing = sorted(k for k in used if k not in EN)
    assert not missing, missing


# ── no hard-coded user-visible English ──────────────────────────────────────────────────────


class _TextScan(HTMLParser):
    """Body text and visible attributes not covered by a data-i18n* / data-tk marker."""

    VOID = {"meta", "link", "input", "br", "img", "hr", "source"}
    ATTRS = ("placeholder", "aria-label", "title", "alt", "data-empty", "aria-valuetext")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict[str, str | None]]] = []
        self.bad: list[str] = []
        self.in_body = False

    def covered(self) -> bool:
        return any(
            a.get("data-i18n") or a.get("data-i18n-rich") or a.get("data-tk")
            for _t, a in self.stack
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag in ("body", "title"):
            self.in_body = True
        marked = a.get("data-i18n-attr") or ""
        for name in self.ATTRS + (("value",) if tag == "option" else ()):
            value = a.get(name) or ""
            if re.search(r"[A-Za-z]{2,}", value) and f"{name}=" not in marked:
                self.bad.append(f"<{tag} {name}={value!r}>")
        if tag not in self.VOID:
            self.stack.append((tag, a))

    def handle_endtag(self, tag: str) -> None:
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not self.in_body or not text or any(t in ("script", "style") for t, _a in self.stack):
            return
        if text in ALLOWED_TEXT or not re.search(r"[A-Za-z]{2,}", text):
            return
        if not self.covered():
            self.bad.append(text)


@pytest.mark.parametrize("name", PAGES)
def test_no_hard_coded_english_in_the_markup(name: str) -> None:
    scan = _TextScan()
    scan.feed((STATIC / name).read_text(encoding="utf-8"))
    assert not scan.bad, scan.bad


def string_literals(src: str) -> list[str]:
    """The '…' / "…" literals of a script (comments and regex literals skipped)."""
    out: list[str] = []
    i, n = 0, len(src)
    prev = ""
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            i = src.find("\n", i)
            i = n if i < 0 else i
            continue
        if src.startswith("/*", i):
            i = src.find("*/", i) + 2
            continue
        if c in "'\"":
            j = i + 1
            buf = []
            while j < n and src[j] != c:
                if src[j] == "\\":
                    buf.append(src[j + 1])
                    j += 2
                    continue
                buf.append(src[j])
                j += 1
            out.append("".join(buf))
            i, prev = j + 1, c
            continue
        if c == "/" and prev in "(,=:[!&|?{};" + "\n":  # a regex literal
            j = i + 1
            in_class = False
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "[":
                    in_class = True
                elif src[j] == "]":
                    in_class = False
                elif src[j] == "/" and not in_class:
                    break
                j += 1
            i, prev = j + 1, "/"
            continue
        if not c.isspace():
            prev = c
        i += 1
    return out


def visible_english(literal: str) -> bool:
    """Would this literal put English words on the screen? Markup is not text: whole tags, a tag
    left open for the next literal, the tail of a tag opened by the previous one and attribute
    values (class names, data-*) are removed first."""
    text = re.sub(r"<[^>]*>", " ", literal)
    text = re.sub(r"<[^>]*$", " ", text)
    if ">" in text:
        text = text[text.rfind(">") + 1 :]
    text = re.sub(r'[\w-]+="[^"]*"', " ", text)
    text = re.sub(r'[\w-]+="[^"]*$', " ", text)
    text = re.sub(r"&\w+;", " ", text).strip()
    if not text or text in ALLOWED_TEXT or text in KEY_NAMES:
        return False
    return bool(
        re.search(r"[A-Za-z]{2,}\s+[A-Za-z]{2,}", text)  # a phrase
        or re.fullmatch(r"[A-Z][a-z]{2,}…?", text)  # a capitalised label ("Save", "Hide")
        or text.endswith("…")
    )


def test_the_literal_scanner_flags_english_and_spares_code() -> None:
    src = (
        "x = '<b>' + escapeHtml(t(\"a.b\")) + '</b>'; y = \"Save answer\"; z = 'Hide';"
        " w = 'button[data-act=\"tailor\"]'; r = /session language '([^']+)'/.exec(m);"
        ' k = e.key === "Escape"; v = \'<span class="visually-hidden">ask in </span>\';'
        " q = 'loading…'; // a comment with words"
    )
    flagged = [s for s in string_literals(src) if visible_english(s)]
    assert flagged == [
        "Save answer",
        "Hide",
        '<span class="visually-hidden">ask in </span>',
        "loading…",
    ], flagged


def _without_worklet(src: str) -> str:
    start = src.find("function workletSource()")
    if start < 0:
        return src
    end = src.index("\n}\n", start)
    return src[:start] + src[end:]  # its literals are JS source for the AudioWorklet, not text


@pytest.mark.parametrize("name", (*PAGES, *SCRIPTS))
def test_no_hard_coded_english_in_the_scripts(name: str) -> None:
    lits = string_literals(_without_worklet(_scripts(name)))
    assert len(lits) > 10, name  # the scanner is live
    bad = [s for s in lits if visible_english(s)]
    assert not bad, bad


def test_no_second_language_list_in_the_pages() -> None:
    for name in (*PAGES, *SCRIPTS):
        text = (STATIC / name).read_text(encoding="utf-8")
        hits = re.findall(r"\b(Polish|German|Ukrainian|Czech|Romanian)\b", text)
        assert not hits, (name, hits)  # names come from the API (languages_view)
    assert "LANGUAGE_LIST.find(" in _scripts("workspace.js")


# ── server messages in both languages ───────────────────────────────────────────────────────

_RAISERS = {
    "Refused",
    "IntakeError",
    "WorkspaceError",
    "TemplateError",
    "SessionLocked",
    "BadSessionId",
    "JobNotFound",
    "SessionNotFound",
    "NoFreePort",
    "IllegalTransition",
    "DocumentNotFound",  # #2375
    "InterviewExists",  # W6a (#2371)
}
_SERVER_FILES = (
    "workspace_app.py",
    "intake.py",
    "workspace.py",
    "templates.py",
    "store.py",
    "session_lock.py",
    "procs.py",
)


def _sample(node: ast.expr, consts: dict[str, str]) -> str | None:
    """A raise message with every placeholder filled by a sample value (a module-level string
    constant, e.g. ``SCANNED_PDF_MESSAGE``, by its own text)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            elif isinstance(v.value, ast.Name) and v.value.id in consts:
                parts.append(consts[v.value.id])
            else:
                parts.append("'7'" if v.conversion == ord("r") else "7")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _sample(node.left, consts), _sample(node.right, consts)
        return a + b if a is not None and b is not None else None
    return None


def server_messages() -> list[str]:
    out: list[str] = []
    for fname in _SERVER_FILES:
        module = importlib.import_module(f"recruiter_copilot.{fname[:-3]}")
        consts = {k: v for k, v in vars(module).items() if k.isupper() and isinstance(v, str)}
        tree = ast.parse((SRC / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _RAISERS
                and node.args
            ):
                msg = _sample(node.args[0], consts)
                if msg is not None and msg != "7":  # str(path) / str(e): no own text
                    out.append(msg)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_error":
                if len(node.args) > 1 and (msg := _sample(node.args[1], consts)) not in (None, "7"):
                    out.append(msg)
    return out


def test_every_server_message_has_a_polish_form() -> None:
    msgs = server_messages()
    assert len(msgs) > 50, len(msgs)  # the extractor is live
    unknown = [m for m in msgs if not ui_i18n.known(m)]
    assert not unknown, unknown
    for m in msgs:
        pl = ui_i18n.localize(m, "pl")
        assert pl != m and "{" not in pl, (m, pl)
        assert ui_i18n.localize(m, "en") == m  # English stays the machine form


def test_draft_notes_and_cockpit_refusals_have_a_polish_form() -> None:
    for m in [
        *prep.draft_warnings([], [], None),
        "'language check' holds question(s) that do not assess language: q3",
        "must requirement(s) no question probes: r1, r2",
        "question(s) linked to no requirement: q4",
        "offer nice-to-have line(s) no requirement quotes: Docker; K8s",
        "moved q8: language check → technical (it does not assess language)",
        "added from the offer's nice-to-have list (the model left them out): r5",
        "linked q6 → r2 (named in the question)",
        "q1: answered → pending is not an allowed transition (D16)",
        "no question 'q9'",
        "a replay is already running",
        "stopped after 3 of 9 events (boom)",
    ]:
        assert ui_i18n.known(m), m
    moved = ui_i18n.localize(
        "moved q8: language check → technical (it does not assess language)", "pl"
    )
    assert moved == "przeniesiono q8: sprawdzenie języka → część techniczna (nie sprawdza języka)"
    assert "z odpowiedzią → oczekujące" in ui_i18n.localize(
        "q1: answered → pending is not an allowed transition (D16)", "pl"
    )


def _plain_notes() -> list[str]:
    """Every draft note / warning prep writes (#2048 wording), built by the real code paths."""
    reqs = [Requirement(id="r1", text="Python", kind=RequirementKind.MUST, source_quote="Python")]
    qs = [Question(id="q1", text={"en": "a"}), Question(id="q2", text={"en": "b"})]
    plan = InterviewPlan(
        sections=[PlanSection("technical", 10, ["q1"]), PlanSection("language check", 5, ["q2"])],
        target_minutes=15,
    )
    warnings = prep.draft_warnings(reqs, qs, plan, "## Nice to have\n- Docker\n")
    assert len(warnings) == 4, warnings
    src = (SRC / "prep.py").read_text(encoding="utf-8")
    notes = [
        "Moved q8: language check → technical, because it does not assess language — check that "
        "the new section fits",
        "Added from the offer's nice-to-have list (the model left them out): r5 — remove any you "
        "do not want to check",
        "Linked q6 → r2 (the question names it) — change the link if it is wrong",
    ]
    for n in notes:  # the code writes exactly these templates
        assert n.split(" — ")[1] in src, n
    return warnings + notes


def test_draft_warnings_say_what_is_wrong_and_what_to_do_in_both_languages() -> None:
    """#2048: each note = what is wrong (+ ids), then " — " and what the recruiter can do;
    Polish keeps the same shape, ids untouched."""
    for m in _plain_notes():
        problem, _, action = m.partition(" — ")
        assert problem and action and m[0].isupper(), m
        assert "(s)" not in m, m  # no "question(s)" jargon
        assert ui_i18n.known(m), m
        pl = ui_i18n.localize(m, "pl")
        assert pl != m and " — " in pl and "{" not in pl, (m, pl)
        assert ui_i18n.localize(m, "en") == m
    pl_moved = ui_i18n.localize(_plain_notes()[4], "pl")
    assert pl_moved == (
        "Przeniesiono q8: sprawdzenie języka → część techniczna, bo nie sprawdza języka — "
        "sprawdź, czy nowa sekcja pasuje"
    )
    assert "Docker" in ui_i18n.localize(_plain_notes()[3], "pl")


def test_workspace_app_still_finds_the_code_notes_in_the_new_wording() -> None:
    from recruiter_copilot import workspace_app

    for n in _plain_notes()[4:]:
        assert n.startswith(workspace_app.CODE_NOTE_HEADS), n
    for w in _plain_notes()[:4]:  # recomputed warnings are not code notes
        assert not w.startswith(workspace_app.CODE_NOTE_HEADS), w


@pytest.mark.parametrize(
    ("reason", "polish"),
    [
        (
            "questions[0] (q2): no wording in session language 'en'",
            "Pytanie 2: brakuje sformułowania po angielsku.",
        ),
        (
            "questions[1] (q3): no wording in session language 'xx'",
            "Pytanie 3: brakuje sformułowania w języku „xx”.",
        ),
        (
            "requirements[0] (r1): kind must be 'must' or 'nice'",
            "Wymaganie 1: wybierz „obowiązkowe” albo „mile widziane”.",
        ),
        (
            "plan.sections[2] (technical).minutes: minutes must be a positive integer",
            "Sekcja „część techniczna”: podaj liczbę minut większą od 0.",
        ),
        (
            "plan: missing section 'language check' (a question assesses language)",
            "Plan potrzebuje sekcji „sprawdzenie języka”, bo jedno z pytań sprawdza język.",
        ),
        (
            "plan: question 'q4' must appear in exactly one section, found 0",
            "Pytanie 4 nie jest w żadnej sekcji planu — przenieś je do jednej.",
        ),
        (
            "plan: 6 sections cannot fit in 3 minute(s)",
            "6 sekcji nie zmieści się w 3 minutach — zwiększ docelową liczbę minut albo usuń sekcję.",
        ),
        (
            "plan: 3 sections cannot fit in 1 minute(s)",
            "3 sekcje nie zmieszczą się w 1 minucie — zwiększ docelową liczbę minut albo usuń sekcję.",
        ),
        ("questions: must be a non-empty list", "Dodaj co najmniej jedno pytanie."),
        ("something the validator never says", "something the validator never says"),
    ],
)
def test_plain_reason_in_polish(reason: str, polish: str) -> None:
    assert prep.plain_reason(reason, "pl") == polish
    assert prep.plain_reasons([reason], "pl") == [polish]


def test_the_api_answers_in_the_pages_language_and_keeps_the_machine_form(tmp_path: Path) -> None:
    client = make_client(tmp_path / "ws")
    pl = {"X-UI-Lang": "pl"}
    r = client.post("/api/jobs", json={"title": ""}, headers=pl)
    assert r.status_code == 422
    assert r.json()["error"] == "title is required"  # machine form, as before
    assert r.json()["message"] == "pole „nazwa” jest wymagane"
    assert client.post("/api/jobs", json={"title": ""}).json()["message"] == "title is required"
    slug = new_job(client, offer=True)
    bad = {"target_minutes": 45, "requirements": [], "questions": [], "plan": {"sections": []}}
    r = client.post(f"/api/jobs/{slug}/bank", json=bad, headers=pl)
    body = r.json()
    assert r.status_code == 422 and body["errors"][0] == "requirements: must be a non-empty list"
    assert body["messages"][0] == "Dodaj co najmniej jedno wymaganie."
    assert body["message"] == "szkic nie przeszedł kontroli — nic nie zapisano"
    ws = client.get("/api/workspace", headers=pl).json()
    assert set(ws["disclosure"]["lines"]) == {"en", "pl"}


def test_intake_errors_come_in_polish(tmp_path: Path) -> None:
    client = make_client(tmp_path / "ws")
    slug = new_job(client, offer=False)
    r = client.put(
        f"/api/jobs/{slug}/offer",
        content=b"x",
        headers={"X-Filename": "offer.exe", "X-UI-Lang": "pl"},
    )
    assert r.status_code == 422 and "unsupported type .exe" in r.json()["error"]
    assert r.json()["message"].startswith("offer.exe: nieobsługiwany typ .exe")
    r = client.post(f"/api/jobs/{slug}/paste", json={"text": "  "}, headers={"X-UI-Lang": "pl"})
    assert r.json()["message"] == "wklejony tekst jest pusty"


def test_si1_line_in_both_languages() -> None:
    lines = ui_i18n.si1_lines("OpenAI")
    assert lines["en"].startswith("!! api profile:") and "OpenAI" in lines["en"]
    assert lines["pl"].startswith("!! profil api:") and "ZOSTANĄ wysłane do OpenAI" in lines["pl"]


def test_catalogues_script_is_both_catalogues_as_json() -> None:
    script = ui_i18n.catalogues_script()
    body = script.split("window.SC_I18N_CATALOGUES = ", 1)[1].rsplit(";", 1)[0]
    assert json.loads(body) == {"en": EN, "pl": PL}
    assert ui_i18n.ui_lang("pl-PL") == "pl" and ui_i18n.ui_lang("de") == "en"
    assert ui_i18n.ui_lang(None) == "en"


# ── #2061 the one language list ─────────────────────────────────────────────────────────────


def test_the_language_list_has_one_source() -> None:
    codes = [lang.code for lang in languages.SUPPORTED]
    assert {"pl", "en", "de", "cs", "ro", "uk"} <= set(codes)
    assert codes[:2] == ["pl", "en"] and len(codes) == len(set(codes))
    assert prep.LANGUAGE_NAMES is languages.LANGUAGE_NAMES  # prep reads the same list
    view = languages.languages_view()
    assert [v["code"] for v in view] == codes
    assert all(set(v["names"]) == set(ui_i18n.UI_LANGS) and v["native"] for v in view)
    # the Polish sentence for a missing wording follows the list too
    for lang in languages.SUPPORTED:
        assert ui_i18n.adverb_pl(lang.code).startswith("po ")


def test_the_api_carries_the_list(tmp_path: Path) -> None:
    client = make_client(tmp_path / "ws")
    assert client.get("/api/workspace").json()["languages"] == languages.languages_view()
    slug = new_job(client, offer=False)
    assert client.get(f"/api/jobs/{slug}").json()["languages"] == languages.languages_view()


def test_selects_round_trip_into_job_json_and_the_session(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    client = make_client(root)
    r = client.post(
        "/api/jobs",
        json={"title": "Tester", "primary": "cs", "secondary": "", "assess_language": ""},
    )
    slug = r.json()["slug"]
    spec = load_json(JobSpec, root / "jobs" / slug / "job.json")
    assert (spec.languages.primary, spec.languages.secondary) == ("cs", None)
    meta = {"title": "Tester", "primary": "de", "secondary": "uk", "assess_language": "uk"}
    assert client.post(f"/api/jobs/{slug}/meta", json=meta).status_code == 200
    spec = load_json(JobSpec, root / "jobs" / slug / "job.json")
    assert spec.languages == Languages(primary="de", secondary="uk", assess_language="uk")
    r = client.post(f"/api/jobs/{slug}/interviews", json={"candidate": "Anna Test"})
    session = json.loads(
        (root / "jobs" / slug / "interviews" / r.json()["name"] / "session.json").read_text(
            encoding="utf-8"
        )
    )
    assert session["languages"]["primary"] == "de" and session["languages"]["secondary"] == "uk"
    assert session["languages"]["assess_language"] == "uk"
    # the assessed language must be one of the chosen ones; unknown codes are still refused
    meta["assess_language"] = "pl"
    assert client.post(f"/api/jobs/{slug}/meta", json=meta).status_code == 422
    meta["primary"] = "polish"
    assert client.post(f"/api/jobs/{slug}/meta", json=meta).status_code == 422


def test_an_old_job_with_a_code_outside_the_list_still_loads_and_saves(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    client = make_client(root)
    slug = new_job(client, offer=False)
    path = root / "jobs" / slug / "job.json"
    spec = load_json(JobSpec, path)
    spec.languages = Languages(primary="fi", secondary="en")  # "fi" is not offered in the list
    save_json(spec, path)
    view = client.get(f"/api/jobs/{slug}").json()
    assert view["spec"]["languages"]["primary"] == "fi"  # the page adds it as an extra option
    meta = {"title": spec.title, "primary": "fi", "secondary": "en", "assess_language": ""}
    assert client.post(f"/api/jobs/{slug}/meta", json=meta).status_code == 200
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["languages"].pop("assess_language", None)  # an older file without newer fields
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert client.get(f"/api/jobs/{slug}").status_code == 200

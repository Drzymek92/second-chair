"""Browser smoke run of the workspace pages (D28/D29 UI, D14): headless Chrome via Playwright.

    python scripts/ui_smoke_workspace.py [--out DIR] [--real-model] [--timeout-s 900]

Everything is synthetic and lives under ``--out`` (default: a fresh temp folder): a workspace,
a synthetic offer PDF + DOCX (+ a scanned PDF that must be refused) and a synthetic CV. The run:

    home (empty) → new job → drop the PDF + DOCX (a real drop event) + the scan (refused) →
    generate (stub chat, or the local model with --real-model) → review the draft → edit (add a
    question, an inline validator error, move one between sections, reorder by keyboard, delete
    one, change minutes) → accept → save a template → start an interview (synthetic CV + consent)
    → tailor from the CV → edit + accept → open the cockpit (a child serve, new tab) → delete
    refused while served → light/dark × 1280×800/390 px screenshots → ONE SIGINT to the workspace
    app → it stops the cockpit child → checks: exit 0, no child serve, no .serve.lock left.

Then the candidate-documents step (#2375/#2376), EN light 1280 and PL dark 390: a synthetic CV
dropped into the offer zone → the CV-looking warning → "Move to candidate documents" → the ONE
candidate-documents zone with the name/title read from it → create → the interview row with the
title and its three documents; each page checked for overflow, placeholders and (PL) English left.

Then the question-types step (#2373), EN light 1280 and PL dark 390: the generate form's four
type-mix inputs (40/25/20/15; a mix off 100 refused on the page, nothing sent) → a draft (stub) →
the editor's plan grouped by type; overflow / placeholders / untranslated checked. The cockpit
step above checks one type chip per question.

Then the Settings step (#2372), EN light 1280 and PL dark 390: the header link from the home →
/settings; a DUMMY key typed (EN: memory only; PL: "Remember" ticked) → saved → the input is empty
again, the key is not in the page or localStorage, the state line says where it is kept → Forget
(the remembered file is gone). Every app this script starts gets ``SECOND_CHAIR_CONFIG_DIR`` =
``<out>/config*`` — never the real ``~/.config/second-chair``; after the stop the dummy key is
looked for in the server log, the workspace and the config folder.

Then the Polish-wording step (W4b #2374), EN light 1280 and PL dark 390: the Settings page's
"Polish questions" card (register + review tick), then a job draft whose PL review pass runs on a
stub (``ReviewStub``) and the editor's review line; overflow / placeholders / untranslated checked.

Then the navigation step (W6a #2371), EN light 1280 and PL dark 390: the ONE top bar on the home,
Interviews, Candidates & reports, Templates and Settings pages (the right item marked; at 390 the
menu toggle, opened), the job page at one interview (breadcrumbs Workspace › Job › Interview), a
rename from the Interviews page (EN) and a cockpit opened from the home with its links back to it.

Then the keyed-picker step (#2048 F3): a second workspace app over the same workspace, started
with a DUMMY api key and an unreachable local model URL in ITS environment only (never this
process's), drafting through ``serve_workspace(prep_chat_factory=…)`` stubs: the job page shows
"Draft with", the CV hint (API picked, local model not answering, tick off) and the CV tick label;
a job draft on the (stub) API; ONE SIGINT; the same stop checks.

``--real-model`` drafts with the configured local chat model (Ollama, qwen3:14b) — run it under
the GPU lease board (``python -m commons.coordination.gpu run --vram 10500 --label … -- …``); the
model is unloaded at the end so the GPU is idle again. Default = a stub chat (no model, no GPU).

Writes its own log + ``summary.json`` + screenshots (``NN_<step>.png``) into ``--out``.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from recruiter_copilot import procs  # noqa: E402 — after the src path is on sys.path

# #2048 F3: the keyed-picker step's api key — a dummy, set in the keyed CHILD's env only
DUMMY_KEY = "dummy-key-ui-smoke-not-real"
# #2372: the Settings-page step's key — a dummy typed into the page, never in any env
SETTINGS_DUMMY_KEY = "sk-test-DUMMY-ui-smoke-settings-not-real"
CONFIG_DIR_ENV = "SECOND_CHAIR_CONFIG_DIR"  # every app this script starts gets its own temp one
SETTINGS_LAYOUTS = (("en-US", "en", "light", 1280, 800), ("pl-PL", "pl", "dark", 390, 844))
# W3b: the model picker's stub listing (what /api/tags + /api/show would say; no Ollama asked)
SMOKE_MODELS = [
    {"name": "qwen3-16k:14b", "size_mib": 11000, "window": 16384, "window_source": "baked"},
    {"name": "qwen3:14b", "size_mib": 9300, "window": 4096, "window_source": "ollama_default"},
    {"name": "llama3.1:8b", "size_mib": 4900, "window": 4096, "window_source": "ollama_default"},
]
# the run-routing variables a smoke app must not inherit from the shell (W3b)
ROUTE_ENV_PREFIXES = (
    "SECOND_CHAIR_BACKEND_",
    "SECOND_CHAIR_LOCAL_MODEL_",
    "SECOND_CHAIR_CLOUD_MODEL_",
)
FORBIDDEN_ROOTS = (
    Path.home() / "SecondChair",
    Path.home() / "Desktop" / "SecondChair",
    PROJECT / "examples",
    PROJECT / "sessions",
)

logger = logging.getLogger("ui_smoke_workspace")

# The flow provokes exactly these refusals: the scanned PDF (422 PUT), the accept with an empty
# wording (422 POST) and the delete while the cockpit serves the interview (409 DELETE).
EXPECTED_HTTP = {(422, "PUT"), (422, "POST"), (409, "DELETE")}

# ── synthetic documents ─────────────────────────────────────────────────────────────────────

OFFER_LINES = [
    "Backend Developer (Python) - Lodz / remote",
    "Requirements:",
    "- at least 3 years of commercial Python experience",
    "- good knowledge of PostgreSQL",
    "- communicative English (daily stand-ups with the team in Dublin)",
    "Nice to have:",
    "- experience with Kafka",
]
BENEFITS = ["What we offer: remote work, private medical care, a training budget."]
BENEFITS_TABLE = [["Stack", "Python, Django, PostgreSQL, Kafka"], ["Team", "8 engineers"]]
CV_LINES = [
    "Synthetic Candidate - Backend Developer",
    "2020-2024: Python developer at ExampleSoft, built a payments API in Django.",
    "Cut PostgreSQL query time by 40% for the reporting module.",
    "Speaks English at work every day.",
]
CV_AS_OFFER = """Jan Testowy
Starszy Inżynier Danych
jan.testowy@example.com | +48 600 000 000

Doświadczenie zawodowe
03.2021 – obecnie  Starszy Inżynier Danych, PrzykładSoft
2018 – 2021  Inżynier Danych, Firma Testowa

Wykształcenie
2013 – 2018  Politechnika Przykładowa, informatyka
"""
CANDIDATE_DOC_LAYOUTS = (("en-US", "en", "light", 1280, 800), ("pl-PL", "pl", "dark", 390, 844))


def write_text_pdf(path: Path, lines: list[str]) -> Path:
    """A tiny PDF with a real text layer (Helvetica, ASCII)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    ops = ["BT", "/F1 11 Tf", "14 TL", "60 740 Td"]
    ops += [f"({esc(line)}) Tj T*" for line in lines]
    ops.append("ET")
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


def write_docs(folder: Path) -> dict[str, Path]:
    import docx  # noqa: PLC0415
    from pypdf import PdfWriter  # noqa: PLC0415

    folder.mkdir(parents=True, exist_ok=True)
    pdf = write_text_pdf(folder / "Offer Backend Developer.pdf", OFFER_LINES)
    document = docx.Document()
    for p in BENEFITS:
        document.add_paragraph(p)
    table = document.add_table(rows=len(BENEFITS_TABLE), cols=2)
    for r, row in enumerate(BENEFITS_TABLE):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    docx_path = folder / "benefits.docx"
    document.save(str(docx_path))
    scan = folder / "scanned offer.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with scan.open("wb") as fh:
        writer.write(fh)
    cv = write_text_pdf(folder / "CV Synthetic Candidate.pdf", CV_LINES)
    # #2375/#2376: a synthetic CV dropped into the OFFER zone by mistake (F5), and the two other
    # candidate documents
    cv_offer = folder / "kandydat_jan.md"
    cv_offer.write_text(CV_AS_OFFER, encoding="utf-8")
    cover = folder / "list_motywacyjny.md"
    cover.write_text("Szanowni Państwo,\npiszę w sprawie stanowiska Data Engineer.\n", "utf-8")
    summary = folder / "podsumowanie_rozmowy.md"
    summary.write_text("Previous call (synthetic): strong on SQL, unsure about Kafka.\n", "utf-8")
    return {
        "pdf": pdf,
        "docx": docx_path,
        "scan": scan,
        "cv": cv,
        "cv_offer": cv_offer,
        "cover": cover,
        "summary": summary,
    }


# ── stub chat (default; no model) ───────────────────────────────────────────────────────────


def stub_replies() -> list[dict]:
    # #2373: every question is typed; 5 questions at the default 40/25/20/15 → 2/1/1/1
    kinds = {1: "experience", 2: "technical", 3: "experience", 4: "knowledge", 5: "behavioural"}
    q = lambda i, pl, en, rids, intent, assesses=False: {  # noqa: E731
        "id": f"q{i}",
        "kind": kinds[i],
        "text": {"pl": pl, "en": en},
        "intent": intent,
        "expected_signals": ["a concrete example", "own role"],
        "requirement_ids": rids,
        "assesses_language": assesses,
    }
    prep_reply = {
        "requirements": [
            {
                "id": "r1",
                "text": "3+ years of commercial Python",
                "kind": "must",
                "weight": 3,
                "source_quote": "at least 3 years of commercial Python experience",
            },
            {
                "id": "r2",
                "text": "PostgreSQL",
                "kind": "must",
                "weight": 2,
                "source_quote": "good knowledge of PostgreSQL",
            },
            {
                "id": "r3",
                "text": "Communicative English",
                "kind": "must",
                "weight": 1.5,
                "source_quote": "communicative English",
            },
            {
                "id": "r4",
                "text": "Kafka",
                "kind": "nice",
                "weight": 0.5,
                "source_quote": "experience with Kafka",
            },
            {
                "id": "r5",
                "text": "Leads a team",
                "kind": "nice",
                "weight": 1,
                "source_quote": "team leadership experience",
            },  # not in the offer → flagged
        ],
        "questions": [
            q(
                1,
                "Opowiedz o projekcie w Pythonie, z którego jesteś dumny.",
                "Tell me about a Python project you are proud of.",
                ["r1"],
                "Python depth",
            ),
            q(
                2,
                "Jak diagnozujesz wolne zapytanie w PostgreSQL?",
                "How do you diagnose a slow PostgreSQL query?",
                ["r2"],
                "SQL tuning",
            ),
            q(
                3,
                "Opisz swój typowy dzień pracy po angielsku.",
                "Describe a typical working day, in English.",
                ["r3"],
                "hear English",
                True,
            ),
            q(
                4,
                "Wyjaśnij, czym kolejka wiadomości różni się od tabeli w bazie danych.",
                "Explain how a message queue differs from a database table.",
                ["r4"],
                "Kafka exposure",
            ),
            q(
                5,
                "Jak dzielisz się wiedzą w zespole?",
                "How do you share knowledge in a team?",
                [],
                "collaboration",
            ),
        ],
        "plan": {
            "target_minutes": 30,
            "sections": [
                {"name": "intro", "minutes": 3, "question_ids": []},
                {"name": "experience", "minutes": 8, "question_ids": ["q1", "q5"]},
                {"name": "technical", "minutes": 8, "question_ids": ["q2", "q4"]},
                {"name": "language check", "minutes": 5, "question_ids": ["q3"]},
                {"name": "candidate questions", "minutes": 4, "question_ids": []},
                {"name": "close", "minutes": 2, "question_ids": []},
            ],
        },
    }
    cv_reply = {
        "questions": [
            {
                "cv_quote": "built a payments API in Django",
                "kind": "experience",
                "text": {
                    "pl": "Jak zbudowałeś API płatności w Django?",
                    "en": "How did you build the payments API in Django?",
                },
                "intent": "the payments API claim",
                "expected_signals": ["own role"],
                "requirement_ids": ["r1"],
                "assesses_language": False,
            },
            {
                "cv_quote": "Cut PostgreSQL query time by 40%",
                "kind": "technical",
                "text": {
                    "pl": "Jak zmierzyłeś skrócenie czasu zapytań o 40%?",
                    "en": "How did you measure the 40% faster queries?",
                },
                "intent": "the 40% claim",
                "expected_signals": ["measurement"],
                "requirement_ids": ["r2"],
                "assesses_language": False,
            },
            {
                "cv_quote": "Speaks English at work every day",
                "text": {
                    "pl": "W jakich sytuacjach mówisz po angielsku w pracy?",
                    "en": "When do you speak English at work?",
                },
                "intent": "English use",
                "expected_signals": ["examples"],
                "requirement_ids": ["r3"],
                "assesses_language": False,
            },
        ]
    }
    return [prep_reply, cv_reply]


class StubChat:
    model_name = "stub-chat"

    def __init__(self, reply: dict, delay_s: float = 2.5, cv_reply: dict | None = None) -> None:
        self.reply = reply
        self.delay_s = delay_s
        self.cv_reply = cv_reply

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        time.sleep(self.delay_s)  # long enough for the progress line to show
        # #2373: the reply follows the prompt (a CV prompt → the CV reply), so a later job draft
        # (the question-types step) still gets a job reply
        cv = self.cv_reply is not None and "Candidate CV:" in prompt
        return SimpleNamespace(
            text=json.dumps(self.cv_reply if cv else self.reply, ensure_ascii=False),
            input_tokens=len(prompt) // 4,
            output_tokens=400,
            truncation_signals=(),
        )


class ReviewStub:
    """W4b (#2374): the PL review pass's stub — reads the questions from the review prompt and
    answers with the same ids and kinds, the Polish wording turned formal by a fixed table (a
    stub, not a reviewer: it only exercises the pass and the editor's review line)."""

    name = "ollama:stub-review"
    model_name = "stub-review"
    FORMAL = (
        ("Opowiedz", "Proszę opowiedzieć"),
        ("Opisz", "Proszę opisać"),
        ("Wyjaśnij", "Proszę wyjaśnić"),
    )

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None):
        time.sleep(0.5)  # long enough for the task line to show the review call
        listed = prompt.split("(JSON):\n", 1)[1].split("\n\n", 1)[0]  # the JSON has no blank line
        out = []
        for q in json.loads(listed):
            pl = q["pl"]
            for informal, formal in self.FORMAL:
                if pl.startswith(informal):
                    pl = formal + pl[len(informal) :]
            out.append({"id": q["id"], "kind": q["kind"], "pl": pl})
        return SimpleNamespace(
            text=json.dumps({"questions": out}, ensure_ascii=False),
            input_tokens=len(prompt) // 4,
            output_tokens=200,
            truncation_signals=(),
        )


def stub_factory():
    replies = stub_replies()
    calls = {"n": 0}

    def make() -> StubChat:
        calls["n"] += 1
        return StubChat(replies[0], cv_reply=replies[1])  # #2373: the prompt picks the reply

    return make


# ── the server subprocess ───────────────────────────────────────────────────────────────────


def serve_main(args: argparse.Namespace) -> int:
    """``--_serve``: the workspace app itself (stopped by ONE SIGINT from the parent)."""
    from recruiter_copilot.config import load_settings  # noqa: PLC0415
    from recruiter_copilot.workspace_app import serve_workspace  # noqa: PLC0415

    # W3b: no --profile here — a CLI profile would lock the run mode on the Settings page (the
    # smoke switches local / mix / cloud there); start_app strips PROFILE & co. from the env
    settings = load_settings(
        overrides={"workspace_dir": args.workspace, "port": args.port},
        env_file=PROJECT / "config" / ".env",
    )
    # #2370: the model picker's listing is a stub (no Ollama /api/tags, no nvidia-smi) unless
    # --real-model asks for the real local one
    probe = None if args.real_model else (lambda: (SMOKE_MODELS, 12000))
    if args.keyed:
        # #2048 F3: the picker needs a key in THIS (child) environment; both providers are stubs
        # so nothing is ever sent — the api one only labels itself like the real provider
        make = stub_factory()

        def prep_chat(use_api: bool) -> StubChat:
            chat = make()
            if use_api:
                chat.model_name = "stub-api"
                chat.name = "openai-compatible:stub-api"
            return chat

        serve_workspace(settings, prep_chat_factory=prep_chat, model_probe=probe)
        return 0
    serve_workspace(
        settings,
        chat_factory=None if args.real_model else stub_factory(),
        model_probe=probe,
        # W4b: the PL review pass on a stub too (real-model runs use the pl_wording row)
        review_chat_factory=None if args.real_model else (lambda _backend: ReviewStub()),
    )
    return 0


port_free = procs.port_is_free  # #2048: the one port helper the app and the launcher share


def pick_port(first: int = 8795) -> int:
    """A free loopback port whose next one is free too (the first cockpit child goes there);
    never a reserved port (``procs.RESERVED_PORTS``)."""
    return procs.pick_port(
        range(first, first + 40), port_free=lambda p: port_free(p) and port_free(p + 1)
    )


def check_out_dir(out: Path) -> Path:
    out = out.expanduser().resolve()
    for bad in FORBIDDEN_ROOTS:
        if out == bad.resolve() or out.is_relative_to(bad.resolve()):
            raise SystemExit(f"refusing --out {out}: never under {bad} (synthetic scratch only)")
    out.mkdir(parents=True, exist_ok=True)
    return out


# ── the browser run ─────────────────────────────────────────────────────────────────────────


class Run:
    def __init__(self, out: Path, base: str, real: bool, timeout_s: float) -> None:
        self.out = out
        self.base = base
        self.real = real
        self.deadline = time.monotonic() + timeout_s
        self.shots: list[str] = []
        self.steps: list[dict] = []
        self.console: list[str] = []
        self.http_errors: list[dict] = []
        self.n = 0
        self.t0 = time.monotonic()

    def budget_ms(self, cap_s: float) -> float:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("smoke run exceeded --timeout-s")
        return min(cap_s, left) * 1000

    def shot(self, page, name: str, full: bool = True) -> None:
        self.n += 1
        path = self.out / f"{self.n:02d}_{name}.png"
        page.screenshot(path=str(path), full_page=full)
        self.shots.append(str(path))
        logger.info("screenshot %s", path)

    def step(self, name: str, **info) -> None:
        info = {"step": name, "t_s": round(time.monotonic() - self.t0, 1), **info}
        self.steps.append(info)
        logger.info("step %s", json.dumps(info, ensure_ascii=False))

    def watch(self, page) -> None:
        def on_console(m) -> None:
            # a 4xx the flow provokes on purpose is logged by Chrome as "Failed to load
            # resource"; those are checked by URL in on_response instead
            if m.type == "error" and "Failed to load resource" not in m.text:
                self.console.append(f"{m.type}: {m.text}")

        def on_response(r) -> None:
            if r.status >= 400:
                self.http_errors.append(
                    {"status": r.status, "url": r.url, "method": r.request.method}
                )

        page.on("console", on_console)
        page.on("pageerror", lambda e: self.console.append(f"pageerror: {e}"))
        page.on("response", on_response)


DROP_JS = """
async ([sel, files]) => {
  const dt = new DataTransfer();
  for (const f of files) {
    const bin = Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0));
    dt.items.add(new File([bin], f.name, { type: f.type }));
  }
  const el = document.querySelector(sel);
  el.dispatchEvent(new DragEvent("dragover", { dataTransfer: dt, bubbles: true, cancelable: true }));
  el.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
}
"""


def _file_payload(path: Path, mime: str) -> dict:
    return {"name": path.name, "type": mime, "b64": base64.b64encode(path.read_bytes()).decode()}


def section(page, name: str):
    return page.locator("#ed-body .sec").filter(
        has=page.locator("h3", has_text=re.compile(rf"^\s*{re.escape(name)}\s*$", re.I))
    )


def section_ids(page, name: str) -> list[str]:
    return section(page, name).locator(".q .idtag").all_inner_texts()


def browser_flow(run: Run, docs: dict[str, Path], workspace: Path) -> dict:
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    result: dict = {}
    gen_cap = 420 if run.real else 60
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        # #2062: the text checks below are the English interface (first default = the browser's)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800}, color_scheme="light", locale="en-US"
        )
        page = ctx.new_page()
        run.watch(page)
        page.set_default_timeout(run.budget_ms(30))

        page.goto(run.base + "/")
        expect(page.locator("#jobs")).to_contain_text("No jobs yet")
        run.shot(page, "home_empty")
        run.step("home_empty")

        page.fill("#nj-title", "Backend Developer (Python)")
        page.select_option("#nj-primary", "pl")  # #2061: dropdowns from the one language list
        page.select_option("#nj-secondary", "en")
        page.select_option("#nj-assess", "en")
        page.click("#new-job button[type=submit]")
        page.wait_for_url(re.compile(r"/job/backend-developer-python$"))
        expect(page.locator("#job-title")).to_have_text("Backend Developer (Python)")
        run.shot(page, "job_new")
        run.step("job_created", url=page.url)

        page.evaluate(
            DROP_JS,
            [
                "#drop",
                [
                    _file_payload(docs["pdf"], "application/pdf"),
                    _file_payload(
                        docs["docx"],
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ],
            ],
        )
        expect(page.locator("#upload-results li.ok")).to_have_count(2)
        page.set_input_files("#offer-files", str(docs["scan"]))
        expect(page.locator("#upload-results li.err")).to_have_count(1)
        expect(page.locator("#upload-results li.err")).to_contain_text("scanned PDF")
        expect(page.locator("#offer-docs li.ok")).to_have_count(2)
        run.shot(page, "offer_dropped")
        run.step("offer_dropped", results=page.locator("#upload-results li").all_inner_texts())

        page.fill("#g-minutes", "30")
        page.fill("#g-questions", "5")
        t_gen = time.monotonic()
        page.click("#generate")
        expect(page.locator("#gen-status")).to_contain_text("Drafting")
        page.wait_for_timeout(1500)
        run.shot(page, "generating", full=False)
        expect(page.locator("#gen-status")).to_contain_text(
            re.compile("Draft ready|No draft"), timeout=run.budget_ms(gen_cap)
        )
        gen_wall = round(time.monotonic() - t_gen, 1)
        status = page.locator("#gen-status").inner_text()
        run.shot(page, "draft_ready")
        if "No draft" in status:
            raise RuntimeError(f"generation failed: {status}")
        draft = page.evaluate(
            "async () => (await fetch('/api/jobs/backend-developer-python/draft')).json()"
        )
        result["generation"] = {
            "browser_wall_s": gen_wall,
            "stats": draft["stats"],
            "questions": len(draft["questions"]),
            "requirements": len(draft["requirements"]),
            "ungrounded": draft["ungrounded"],
        }
        run.step("draft_ready", **result["generation"])

        page.click('#draft-actions [data-act="review-draft"]')
        expect(page.locator("#editor")).to_be_visible()
        run.shot(page, "editor_draft")
        before_ids = page.locator("#ed-body .q .idtag").all_inner_texts()
        run.step("editor_open", questions=before_ids)

        # add a question to "technical", leave its English wording empty → inline error
        tech = section(page, "technical")
        tech.locator('[data-act="q-add"]').click()
        new_q = section(page, "technical").locator(".q").last
        new_id = new_q.locator(".idtag").inner_text()
        new_q.locator('[data-field="wording"][data-lang="pl"]').fill(
            "Jak testujesz kod, który dotyka bazy danych?"
        )
        new_q.locator('[data-field="intent"]').fill("testing practice")
        page.click("#ed-accept")
        expect(page.locator("#ed-summary .status.err")).to_be_visible()
        bad = section(page, "technical").locator(".q").last
        expect(bad.locator('[data-field="wording"][data-lang="en"]')).to_have_attribute(
            "aria-invalid", "true"
        )
        # #2043: the recruiter reads a plain sentence beside the field (machine form in the API)
        expect(bad.locator(".field-err")).to_have_text(
            f"Question {new_id.removeprefix('q')} needs an English wording."
        )
        run.shot(page, "editor_inline_error")
        run.step("inline_error_shown", question=new_id)
        bad.locator('[data-field="wording"][data-lang="en"]').fill(
            "How do you test code that touches the database?"
        )

        # move a question from "experience" into "technical" (select), then reorder by keyboard
        exp_ids = section_ids(page, "experience")
        moved = None
        if exp_ids:
            moved = exp_ids[-1]
            q_card = page.locator("#ed-body .q").filter(
                has=page.locator(".idtag", has_text=re.compile(rf"^\s*{re.escape(moved)}\s*$"))
            )
            q_card.locator('[data-field="section"]').select_option(label="technical")
        tech_before = section_ids(page, "technical")
        last = section(page, "technical").locator(".q").last
        up = last.locator('[data-act="q-up"]')
        up.focus()
        page.keyboard.press("Enter")
        tech_after = section_ids(page, "technical")
        focused_act = page.evaluate("document.activeElement && document.activeElement.dataset.act")
        run.step(
            "moved_and_reordered",
            moved=moved,
            technical_before=tech_before,
            technical_after=tech_after,
            focus_after=focused_act,
        )
        if tech_before == tech_after and len(tech_before) > 1:
            raise RuntimeError("keyboard reorder did not change the order")

        # delete a question that is not in "technical"
        deleted = None
        for name in ("language check", "experience", "intro", "candidate questions", "close"):
            ids = section_ids(page, name)
            if ids and (name != "language check" or len(ids) > 1):
                deleted = ids[0]
                section(page, name).locator(".q").first.locator('[data-act="q-remove"]').click()
                break
        # change minutes: intro +3 → total off target → rescaled in code on accept
        intro = section(page, "intro").locator('[data-field="minutes"]')
        new_intro = str(int(intro.input_value() or "1") + 3)
        intro.fill(new_intro)
        total_text = page.locator("#ed-total").inner_text()
        run.shot(page, "editor_edited")
        run.step("edited", deleted=deleted, intro_minutes=new_intro, total=total_text)

        page.click("#ed-accept")
        expect(page.locator("#gen-status")).to_contain_text("Accepted", timeout=run.budget_ms(20))
        expect(page.locator("#editor")).to_be_hidden()
        spec = page.evaluate(
            "async () => (await fetch('/api/jobs/backend-developer-python')).json()"
        )["spec"]
        bank_ids = [q["id"] for q in spec["questions"]]
        plan = {s["name"]: s for s in spec["plan"]["sections"]}
        result["accepted"] = {
            "bank": bank_ids,
            "technical": plan["technical"]["question_ids"],
            "total_minutes": sum(s["minutes"] for s in spec["plan"]["sections"]),
            "target": spec["plan"]["target_minutes"],
        }
        run.shot(page, "accepted")
        run.step("accepted", **result["accepted"])
        assert new_id in bank_ids and (deleted is None or deleted not in bank_ids)
        assert result["accepted"]["total_minutes"] == result["accepted"]["target"]

        page.fill("#tpl-name", "Backend base")
        page.click("#tpl-save-btn")
        expect(page.locator("#tpl-status")).to_contain_text("Saved template")
        run.shot(page, "template_saved", full=False)
        run.step("template_saved", status=page.locator("#tpl-status").inner_text())

        # start an interview: synthetic CV + consent (box ticked by the recruiter)
        page.fill("#iv-candidate", "Synthetic Candidate")
        page.set_input_files("#iv-cv", str(docs["cv"]))
        page.fill("#iv-informed-by", "Recruiter (synthetic)")
        page.fill("#iv-method", "verbal at call start")
        assert not page.is_checked("#iv-agreed"), "consent box must start unticked"
        page.check("#iv-agreed")
        page.click("#iv-form button[type=submit]")
        expect(page.locator("#iv-status")).to_contain_text("Consent recorded")
        expect(page.locator("#iv-status")).to_contain_text("CV stored")
        row = page.locator("#interviews li.item").first
        expect(row).to_contain_text("consent ok")
        run.shot(page, "interview_created")
        run.step("interview_created", status=page.locator("#iv-status").inner_text())

        row.locator('[data-act="tailor"]').click()
        row_status = page.locator("#interviews [data-iv-status]").first
        expect(row_status).to_contain_text(
            re.compile("Tailored questions ready|Tailoring failed"), timeout=run.budget_ms(gen_cap)
        )
        tailor_status = row_status.inner_text()
        if "failed" in tailor_status:
            raise RuntimeError(f"tailoring failed: {tailor_status}")
        page.locator('#interviews [data-act="cv-review"]').click()
        cv_editor = page.locator("#interviews [data-cv-editor] .q")
        expect(cv_editor.first).to_be_visible()
        n_cv = cv_editor.count()
        run.shot(page, "tailor_review")
        cv_editor.first.locator('[data-lang="en"]').fill(
            "Walk me through the payments API you built: what was your part?"
        )
        if n_cv > 1:
            cv_editor.last.locator('[data-cv-act="remove"]').click()
        page.locator('#interviews [data-cv-act="accept"]').click()
        expect(page.locator("#interviews [data-iv-status]").first).to_contain_text("Added")
        run.shot(page, "tailored_accepted")
        run.step(
            "tailored_accepted",
            tailor_status=tailor_status,
            drafted=n_cv,
            status=page.locator("#interviews [data-iv-status]").first.inner_text(),
        )

        with ctx.expect_page(timeout=run.budget_ms(60)) as info:
            page.locator('#interviews [data-act="cockpit"]').click()
        cockpit = info.value
        run.watch(cockpit)
        cockpit.wait_for_url(re.compile(r"http://127\.0\.0\.1:\d+/"), timeout=run.budget_ms(60))
        expect(cockpit.locator("#questions li").first).to_be_visible(timeout=run.budget_ms(30))
        gate_hidden = cockpit.evaluate("document.getElementById('gate').hidden")
        result["cockpit"] = {
            "url": cockpit.url,
            "gate_hidden": gate_hidden,
            "questions": cockpit.locator("#questions li").count(),
            # #2373: one type chip per question
            "kind_chips": cockpit.locator("#questions li.q .kind-chip").all_inner_texts(),
        }
        if len(result["cockpit"]["kind_chips"]) != cockpit.locator("#questions li.q").count():
            raise RuntimeError(f"cockpit: a question without a type chip {result['cockpit']}")
        run.shot(cockpit, "cockpit_child")
        run.step("cockpit_open", **result["cockpit"])
        page.bring_to_front()
        expect(page.locator("#interviews [data-iv-status]").first).to_contain_text(
            "Cockpit running"
        )

        row = page.locator("#interviews li.item").first
        # the row's last <details> ("More") holds purge; the first is the documents / info pack
        row.locator("details").filter(has=page.locator('[data-act="purge"]')).locator(
            "summary"
        ).click()
        row.locator('[data-act="purge"]').click()
        expect(page.locator("dialog")).to_be_visible()
        expect(page.locator("dialog .path")).to_contain_text("interviews")
        run.shot(page, "purge_confirm", full=False)
        page.locator('dialog [data-act="yes"]').click()
        expect(page.locator("#interviews [data-iv-status]").first).to_contain_text("being served")
        run.shot(page, "purge_refused_while_served")
        run.step(
            "purge_refused", status=page.locator("#interviews [data-iv-status]").first.inner_text()
        )

        page.goto(run.base + "/")
        expect(page.locator("#jobs")).to_contain_text("Synthetic Candidate")
        run.shot(page, "home_with_job")
        run.step("home_listing")
        ctx.close()

        # light/dark × wide/narrow
        result["layouts"] = []
        for scheme, w, h in (("dark", 1280, 800), ("light", 390, 844), ("dark", 390, 844)):
            c2 = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale="en-US"
            )
            p2 = c2.new_page()
            run.watch(p2)
            p2.set_default_timeout(run.budget_ms(30))
            p2.goto(run.base + "/")
            expect(p2.locator("#jobs")).to_contain_text("Backend Developer")
            over_home = p2.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            run.shot(p2, f"home_{scheme}_{w}")
            p2.goto(run.base + "/job/backend-developer-python")
            p2.locator('#draft-actions [data-act="edit-bank"]').click()
            expect(p2.locator("#editor")).to_be_visible()
            over_job = p2.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            run.shot(p2, f"job_editor_{scheme}_{w}")
            p2.locator("#ed-body .q").first.scroll_into_view_if_needed()
            run.shot(p2, f"job_editor_view_{scheme}_{w}", full=False)  # readable at real size
            bg = p2.evaluate("getComputedStyle(document.body).backgroundColor")
            result["layouts"].append(
                {
                    "scheme": scheme,
                    "width": w,
                    "overflow_home_px": over_home,
                    "overflow_job_px": over_job,
                    "body_bg": bg,
                }
            )
            c2.close()
        run.step("layouts", layouts=result["layouts"])
        browser.close()
    return result


CREATE_JOB_JS = """
async ([title, offer]) => {
  const post = (url, body) => fetch(url, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const slug = (await (await post("/api/jobs", { title: title, primary: "pl", secondary: "en" })).json()).slug;
  await post("/api/jobs/" + slug + "/paste", { text: offer });
  return slug;
}
"""


def _page_checks(page, lang: str, en_only: list[str]) -> dict:
    """No horizontal overflow; no {placeholder} left; on a Polish page no English-only string."""
    text = page.evaluate("document.body.innerText")
    # W3b: a provider identifier is a name, not interface text (one ends in "-transcription")
    text = text.replace("openai-compatible-transcription", "")
    return {
        "overflow_px": page.evaluate("document.documentElement.scrollWidth - window.innerWidth"),
        "placeholders": re.findall(r"\{[a-z_]+\}", text),
        "untranslated": [s for s in en_only if s in text] if lang == "pl" else [],
    }


def candidate_docs_flow(run: Run, docs: dict[str, Path]) -> dict:
    """#2375/#2376: a CV dropped as an offer → the warning → "Move to candidate documents" → the
    ONE candidate-documents zone pre-filled from the (synthetic) CV → create → the interview row
    with the title and its three documents. EN light 1280 and PL dark 390; every page checked
    for overflow, leftover placeholders and (PL) untranslated strings. No model: the CV is read
    by the rules, the interview is created without drafting."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    cat = PROJECT / "src" / "recruiter_copilot" / "static" / "i18n"
    en = json.loads((cat / "en.json").read_text(encoding="utf-8"))
    pl = json.loads((cat / "pl.json").read_text(encoding="utf-8"))
    en_only = sorted(
        v
        for k, v in en.items()
        if isinstance(v, str) and "{" not in v and len(v) >= 12 and pl.get(k) != v
    )
    result: dict = {"layouts": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in CANDIDATE_DOC_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/")
            slug = page.evaluate(
                CREATE_JOB_JS, [f"Data Engineer {lang.upper()}", "\n".join(OFFER_LINES)]
            )
            page.goto(f"{run.base}/job/{slug}")
            expect(page.locator("#offer-docs [data-offer-remove]")).to_have_count(1)
            checks: dict = {}
            # a CV dropped into the offer zone: stored, then WARNED (nothing moves by itself)
            page.set_input_files("#offer-files", str(docs["cv_offer"]))
            warn = page.locator("[data-cv-warn]")
            expect(warn).to_be_visible()
            expect(page.locator("#offer-docs [data-offer-remove]")).to_have_count(2)
            checks["warning"] = _page_checks(page, lang, en_only)
            run.shot(page, f"cand_offer_warning_{tag}")
            warn.scroll_into_view_if_needed()
            run.shot(page, f"cand_offer_warning_view_{tag}", full=False)
            warn.locator("[data-offer-move]").click()
            page.locator('dialog [data-act="yes"]').click()
            # the move: gone from the offer, now the CV slot; the rules pre-fill the name
            expect(page.locator('[data-slot-file="cv"]')).to_have_text(docs["cv_offer"].name)
            expect(page.locator("#offer-docs [data-offer-remove]")).to_have_count(1)
            expect(page.locator("#iv-candidate")).to_have_value("Jan Testowy")
            expect(page.locator("#cd-found")).to_contain_text("Starszy Inżynier Danych")
            page.set_input_files("#iv-cover", str(docs["cover"]))
            page.set_input_files("#iv-summary", str(docs["summary"]))
            expect(page.locator("#cand-slots .slot.set")).to_have_count(3)
            checks["form"] = _page_checks(page, lang, en_only)
            run.shot(page, f"cand_form_prefilled_{tag}")
            page.locator("#cand-drop").scroll_into_view_if_needed()
            run.shot(page, f"cand_form_prefilled_view_{tag}", full=False)
            # create only (no model): the three documents in one checked request
            page.click("#iv-form button[type=submit]")
            row = page.locator("#interviews li.item").first
            expect(row.locator("[data-iv-title]")).to_contain_text("Starszy Inżynier Danych")
            expect(row.locator(".cand-docs .slot.set")).to_have_count(3)
            expect(row.locator('.cand-docs [data-act="doc-remove"]')).to_have_count(3)
            checks["row"] = _page_checks(page, lang, en_only)
            run.shot(page, f"cand_interview_row_{tag}")
            row.scroll_into_view_if_needed()
            run.shot(page, f"cand_interview_row_view_{tag}", full=False)
            bad = {
                k: v
                for k, v in checks.items()
                if v["overflow_px"] > 0 or v["placeholders"] or v["untranslated"]
            }
            result["layouts"].append({"lang": lang, "scheme": scheme, "width": w, **checks})
            ctx.close()
            if bad:
                raise RuntimeError(f"candidate documents ({tag}): {bad}")
        browser.close()
    run.step("candidate_docs", **result)
    return result


def kinds_flow(run: Run) -> dict:
    """#2373: question types — the job page's generate form with the type-mix inputs (a sum off
    100 refused on the page, nothing sent), a draft generated with the default mix (stub chat),
    the editor's plan grouped by type. EN light 1280 and PL dark 390; every page checked for
    overflow, placeholders and (PL) the new English strings left untranslated."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    cat = PROJECT / "src" / "recruiter_copilot" / "static" / "i18n"
    en = json.loads((cat / "en.json").read_text(encoding="utf-8"))
    pl = json.loads((cat / "pl.json").read_text(encoding="utf-8"))
    new_keys = [k for k in en if k.startswith(("qkind.", "ratio.", "types.", "q.kind"))]
    en_only = _en_only_strings() + sorted(
        en[k] for k in new_keys if isinstance(en[k], str) and "{" not in en[k] and pl[k] != en[k]
    )
    result: dict = {"layouts": []}
    gen_cap = 420 if run.real else 60
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in CANDIDATE_DOC_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/")
            slug = page.evaluate(
                CREATE_JOB_JS, [f"Data Analyst {lang.upper()}", "\n".join(OFFER_LINES)]
            )
            page.goto(f"{run.base}/job/{slug}")
            expect(page.locator("#g-ratio input[data-kind]")).to_have_count(4)
            page.fill("#g-minutes", "30")
            page.fill("#g-questions", "5")
            prefill = page.eval_on_selector_all(
                "#g-ratio input[data-kind]", "els => els.map((e) => Number(e.value))"
            )
            checks: dict = {"prefill": prefill}
            # the page's own check: a mix that does not add up to 100 sends nothing
            page.fill("#g-r-experience", "50")
            off = page.locator("#g-ratio-total").inner_text()
            page.click("#generate")
            refused = page.locator("#gen-status").inner_text()
            checks["refused_on_page"] = {"total": off, "status": refused}
            if refused != off or "110" not in off:
                raise RuntimeError(f"question types ({tag}): the page did not refuse {off!r}")
            page.fill("#g-r-experience", "40")
            prep_card = page.locator('section[aria-labelledby="prep-h"]')
            prep_card.scroll_into_view_if_needed()
            checks["form"] = _page_checks(page, lang, en_only)
            run.shot(page, f"kinds_form_view_{tag}", full=False)
            run.shot(page, f"kinds_form_{tag}")
            page.click("#generate")
            review = page.locator('#draft-actions [data-act="review-draft"]')
            expect(review).to_be_visible(timeout=run.budget_ms(gen_cap))
            draft = page.evaluate(f"async () => (await fetch('/api/jobs/{slug}/draft')).json()")
            checks["draft"] = {
                "kind_ratio": draft.get("kind_ratio"),
                "kind_counts": draft.get("kind_counts"),
                "kinds": [q.get("kind") for q in draft["questions"]],
            }
            review.click()
            types = page.locator("#ed-types")
            expect(types.locator("li.type-group")).to_have_count(4)
            checks["groups"] = types.locator(".type-head").all_inner_texts()
            checks["chips"] = page.locator("#ed-body li.q .q-top .chip.kind").count()
            checks["plan"] = _page_checks(page, lang, en_only)
            types.scroll_into_view_if_needed()
            run.shot(page, f"kinds_plan_view_{tag}", full=False)
            run.shot(page, f"kinds_plan_{tag}")
            page.click("#ed-cancel")
            bad = {
                k: v
                for k, v in checks.items()
                if isinstance(v, dict)
                and (v.get("overflow_px", 0) > 0 or v.get("placeholders") or v.get("untranslated"))
            }
            result["layouts"].append({"lang": lang, "scheme": scheme, "width": w, **checks})
            ctx.close()
            if bad:
                raise RuntimeError(f"question types ({tag}): {bad}")
            if checks["prefill"] != [40, 25, 20, 15] or checks["chips"] != len(
                checks["draft"]["kinds"]
            ):
                raise RuntimeError(f"question types ({tag}): {checks}")
        browser.close()
    run.step("question_kinds", **result)
    return result


def pl_wording_flow(run: Run) -> dict:
    """W4b (#2374), EN light 1280 and PL dark 390: the Settings page's "Polish questions" card
    (register radios + the review tick), then a job draft (stub chat + stub review) and the
    editor's review line. Every view checked for overflow, placeholders and (PL) English left."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    en_only = _en_only_strings()
    result: dict = {"layouts": []}
    gen_cap = 420 if run.real else 60
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in SETTINGS_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/settings")
            _routes_ready(page, run)
            card = page.locator('section[aria-labelledby="pl-h"]')
            card.scroll_into_view_if_needed()
            checks: dict = {"settings": _page_checks(page, lang, en_only)}
            checks["settings_values"] = {
                "register": page.eval_on_selector(
                    'input[name="pl-register"]:checked', "e => e.value"
                ),
                "review": page.locator("#pl-review").is_checked(),
            }
            run.shot(page, f"pl_settings_view_{tag}", full=False)
            run.shot(page, f"pl_settings_{tag}")
            page.goto(run.base + "/")
            slug = page.evaluate(
                CREATE_JOB_JS, [f"Backend PL review {lang.upper()}", "\n".join(OFFER_LINES)]
            )
            page.goto(f"{run.base}/job/{slug}")
            page.fill("#g-minutes", "30")
            page.fill("#g-questions", "5")
            page.click("#generate")
            review = page.locator('#draft-actions [data-act="review-draft"]')
            expect(review).to_be_visible(timeout=run.budget_ms(gen_cap))
            review.click()
            line = page.locator("#ed-review")
            expect(line).not_to_be_empty()
            draft = page.evaluate(f"async () => (await fetch('/api/jobs/{slug}/draft')).json()")
            rec = draft.get("pl_review") or {}
            checks["review"] = {
                "line": line.inner_text(),
                "ran": rec.get("ran"),
                "fell_back": rec.get("fell_back"),
                "changed": rec.get("changed"),
                "register": draft.get("pl_register"),
            }
            checks["editor"] = _page_checks(page, lang, en_only)
            page.locator("#ed-h").scroll_into_view_if_needed()
            run.shot(page, f"pl_editor_review_view_{tag}", full=False)
            page.click("#ed-cancel")
            result["layouts"].append({"lang": lang, "scheme": scheme, "width": w, **checks})
            ctx.close()
            bad = {
                k: v
                for k, v in checks.items()
                if k in ("settings", "editor")
                and (v["overflow_px"] > 0 or v["placeholders"] or v["untranslated"])
            }
            if bad or not rec.get("ran") or rec.get("fell_back"):
                raise RuntimeError(f"pl wording ({tag}): {checks}")
        browser.close()
    run.step("pl_wording", **result)
    return result


NEW_INTERVIEW_JS = """
async ([slug, candidate]) => {
  const r = await fetch("/api/jobs/" + slug + "/interviews", { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candidate: candidate, consent: { informed_by: "Recruiter A",
      method: "verbal at call start", candidate_agreed: true } }) });
  return (await r.json()).name;
}
"""
POST_JS = """
async (url) => (await fetch(url, { method: "POST" })).json()
"""
# W6a (#2371): every page of the top bar, the job page at one interview and the cockpit
NAV_PAGES = (
    ("home", "/", "nav-home"),
    ("interviews", "/interviews", "nav-interviews"),
    ("candidates", "/candidates", "nav-candidates"),
    ("templates", "/templates", "nav-templates"),
    ("settings", "/settings", "nav-settings"),
)


def navigation_flow(run: Run) -> dict:
    """W6a (#2371), EN light 1280 and PL dark 390: the ONE top bar on every page (the right item
    marked; at 390 the menu toggle, opened), the job page at one interview (breadcrumbs Workspace
    › Job › Interview), a rename from the Interviews page (EN), and the cockpit opened from the
    home with its way back (both links point at this home). Every view checked for overflow,
    placeholders and (PL) untranslated strings."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    en_only = _en_only_strings()
    result: dict = {"layouts": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in CANDIDATE_DOC_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/")
            slug = page.evaluate(
                CREATE_JOB_JS, [f"Platform Engineer {lang.upper()}", "\n".join(OFFER_LINES)]
            )
            name = page.evaluate(NEW_INTERVIEW_JS, [slug, f"Nina Przykład {lang.upper()}"])
            cat = PROJECT / "src" / "recruiter_copilot" / "static" / "i18n" / f"{lang}.json"
            loading = json.loads(cat.read_text(encoding="utf-8"))["common.loading"]
            checks: dict = {}
            for key, url, active in NAV_PAGES:
                page.goto(run.base + url)
                expect(page.locator("#topbar nav.topbar")).to_have_count(1)
                if key == "settings":
                    _routes_ready(page, run)
                else:
                    page.wait_for_function(
                        "(t) => !document.body.innerText.includes(t)", arg=loading
                    )
                current = page.eval_on_selector_all(
                    "#topbar [aria-current='page']", "els => els.map((e) => e.id)"
                )
                checks[key] = {**_page_checks(page, lang, en_only), "current": current}
                if current != [active]:
                    raise RuntimeError(f"navigation ({tag}) {url}: current item {current}")
                run.shot(page, f"nav_{key}_{tag}")
            if w <= 640:  # the bar folds into a menu behind one toggle
                page.goto(run.base + "/")
                toggle = page.locator("#topbar-toggle")
                expect(toggle).to_be_visible()
                toggle.click()
                expect(page.locator("#nav-candidates")).to_be_visible()
                checks["menu_open"] = _page_checks(page, lang, en_only)
                run.shot(page, f"nav_menu_open_{tag}", full=False)
            # the job page at one interview: Workspace › Job › Interview
            page.goto(f"{run.base}/job/{slug}?iv={name}")
            expect(page.locator("#crumbs li")).to_have_count(3)
            checks["job"] = {
                **_page_checks(page, lang, en_only),
                "crumbs": page.locator("#crumbs li").all_inner_texts(),
            }
            run.shot(page, f"nav_job_{tag}", full=False)  # the row it opened at, marked
            page.evaluate("window.scrollTo(0, 0)")
            run.shot(page, f"nav_job_crumbs_{tag}", full=False)
            if lang == "en":  # rename from the Interviews page (consent kept, D18)
                page.goto(run.base + "/interviews")
                row = page.locator(f'[data-iv-row="{slug}/{name}"]')
                row.locator('[data-act="rename"]').click()
                expect(page.locator("dialog #pd-note")).to_contain_text("D18")
                page.fill("#pd-input", "Nina Example-Renamed")
                run.shot(page, f"nav_rename_dialog_{tag}", full=False)
                page.locator('dialog [data-act="yes"]').click()
                expect(page.locator("#ivs-status")).to_contain_text("Renamed to")
                name = page.evaluate(
                    f"async () => (await (await fetch('/api/jobs/{slug}')).json())"
                    ".interviews[0].name"
                )
                checks["rename"] = {
                    "status": page.locator("#ivs-status").inner_text(),
                    "name": name,
                }
                run.shot(page, f"nav_renamed_{tag}")
            # the cockpit opened from this home links back to it
            child = page.evaluate(POST_JS, f"/api/interviews/{slug}/{name}/cockpit")
            cockpit = ctx.new_page()
            run.watch(cockpit)
            cockpit.set_default_timeout(run.budget_ms(30))
            cockpit.goto(child["url"] + "#lang=" + lang)
            cockpit.bring_to_front()
            expect(cockpit.locator("#home-nav")).to_be_visible()  # the session view is drawn
            links = cockpit.locator("#home-nav a")
            expect(links).to_have_count(2)
            hrefs = [links.nth(i).get_attribute("href") for i in range(2)]
            checks["cockpit"] = {
                **_page_checks(cockpit, lang, en_only),
                "hrefs": hrefs,
                "crumbs": cockpit.locator("#home-nav li").all_inner_texts(),
            }
            if hrefs != [run.base + "/", f"{run.base}/job/{slug}?iv={name}"]:
                raise RuntimeError(f"cockpit back-link ({tag}): {hrefs}")
            run.shot(cockpit, f"nav_cockpit_{tag}", full=False)
            cockpit.close()  # first: an open tab would log its socket's reconnect attempts
            page.evaluate(POST_JS, f"/api/interviews/{slug}/{name}/cockpit/stop")
            result["layouts"].append({"lang": lang, "scheme": scheme, "width": w, **checks})
            ctx.close()
            bad = {
                k: v
                for k, v in checks.items()
                if isinstance(v, dict)
                and "overflow_px" in v
                and (v["overflow_px"] > 0 or v["placeholders"] or v["untranslated"])
            }
            if bad:
                raise RuntimeError(f"navigation ({tag}): {bad}")
        browser.close()
    run.step("navigation", **result)
    return result


DATED_INTERVIEW_JS = """
async ([slug, candidate, date]) => {
  const r = await fetch("/api/jobs/" + slug + "/interviews", { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candidate: candidate, date: date, consent: { informed_by: "Recruiter A",
      method: "verbal at call start", candidate_agreed: true } }) });
  return (await r.json()).name;
}
"""
PUT_SETTINGS_JS = """
async (fields) => (await fetch("/api/settings", { method: "PUT",
  headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fields: fields }) })).status
"""


def housekeeping_flow(run: Run, workspace: Path) -> dict:
    """W6b (#2382 + #2380), EN light 1280 and PL dark 390: two cockpits started from this home
    (the top bar's badge, the Interviews page's list), two abandoned interviews (dated 3 days
    back: no transcript / 2 synthetic lines written into the folder), the Delete… confirm
    (confirmed → the purge), Stop on one cockpit (its port frees: the child exited), and the
    start-interview form's "Who informed the candidate" pre-filled from the Settings page's
    interviewer name. Every view checked for overflow, placeholders and (PL) untranslated."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    en_only = _en_only_strings()
    back = (date.today() - timedelta(days=3)).isoformat()
    result: dict = {"layouts": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in CANDIDATE_DOC_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/")
            slug = page.evaluate(
                CREATE_JOB_JS, [f"Housekeeping Engineer {lang.upper()}", "\n".join(OFFER_LINES)]
            )
            live = [
                page.evaluate(NEW_INTERVIEW_JS, [slug, f"Kamil Live {lang.upper()} {i}"])
                for i in (1, 2)
            ]
            gone = page.evaluate(DATED_INTERVIEW_JS, [slug, f"Ewa Gone {lang.upper()}", back])
            few = page.evaluate(DATED_INTERVIEW_JS, [slug, f"Olaf Few {lang.upper()}", back])
            (workspace / "jobs" / slug / "interviews" / few / "transcript.json").write_text(
                json.dumps(
                    {
                        "lines": [
                            {
                                "speaker": "interviewer",
                                "t_start": 0.0,
                                "t_end": 1.0,
                                "text": "Hello?",
                            },
                            {"speaker": "candidate", "t_start": 1.5, "t_end": 2.5, "text": "Hi."},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            children = [page.evaluate(POST_JS, f"/api/interviews/{slug}/{n}/cockpit") for n in live]
            checks: dict = {"children": [c.get("port") for c in children]}
            page.goto(run.base + "/interviews")
            # this layout's rows (the EN pass leaves its undeleted abandoned one for the PL pass)
            expect(page.locator(f'#cockpits [data-cockpit^="{slug}/"]')).to_have_count(2)
            expect(page.locator(f'#abandoned [data-abandoned-row^="{slug}/"]')).to_have_count(2)
            expect(page.locator("#nav-cockpits")).to_be_attached()
            checks["interviews"] = {
                **_page_checks(page, lang, en_only),
                "badge": page.locator("#nav-cockpits [aria-hidden=true]").inner_text(),
                "abandoned": page.locator("#abandoned [data-abandoned-row]").evaluate_all(
                    "els => els.map((e) => e.dataset.abandonedRow)"
                ),
            }
            run.shot(page, f"hk_interviews_{tag}")
            # Delete… → the confirm names what goes; confirmed → the purge
            page.locator(f'[data-abandoned-row="{slug}/{gone}"] [data-act="delete"]').click()
            dlg = page.locator("dialog")
            expect(dlg).to_be_visible()
            checks["confirm"] = {
                **_page_checks(page, lang, en_only),
                "text": dlg.locator("p").first.inner_text(),
            }
            run.shot(page, f"hk_delete_confirm_{tag}", full=False)
            dlg.locator('[data-act="yes"]').click()
            expect(page.locator("#ab-status.ok")).to_be_visible()
            checks["deleted"] = {
                "status": page.locator("#ab-status").inner_text(),
                "folder_gone": not (workspace / "jobs" / slug / "interviews" / gone).exists(),
            }
            # Stop one cockpit from the list: the child exits (its port frees)
            first = children[0]
            page.locator(f'[data-cockpit="{slug}/{live[0]}"] [data-act="cockpit-stop"]').click()
            expect(page.locator("#ck-status.ok")).to_be_visible()
            expect(page.locator(f'#cockpits [data-cockpit^="{slug}/"]')).to_have_count(1)
            checks["stopped"] = {
                "status": page.locator("#ck-status").inner_text(),
                "port_free": port_free(first["port"]),
                "badge": page.locator("#nav-cockpits [aria-hidden=true]").inner_text(),
            }
            run.shot(page, f"hk_after_stop_{tag}", full=False)
            page.evaluate(POST_JS, f"/api/interviews/{slug}/{live[1]}/cockpit/stop")
            # the consent default from Settings (D18/D30)
            status = page.evaluate(PUT_SETTINGS_JS, {"interviewer_name": "Ola Rekruterka"})
            page.goto(f"{run.base}/job/{slug}")
            expect(page.locator("#iv-informed-by")).to_have_value("Ola Rekruterka")
            page.locator("#iv-informed-by").scroll_into_view_if_needed()
            checks["consent"] = {
                **_page_checks(page, lang, en_only),
                "settings_put": status,
                "value": page.locator("#iv-informed-by").input_value(),
            }
            run.shot(page, f"hk_consent_prefill_{tag}", full=False)
            result["layouts"].append({"lang": lang, "scheme": scheme, "width": w, **checks})
            ctx.close()
            bad = {
                k: v
                for k, v in checks.items()
                if isinstance(v, dict)
                and "overflow_px" in v
                and (v["overflow_px"] > 0 or v["placeholders"] or v["untranslated"])
            }
            if bad or not checks["deleted"]["folder_gone"] or not checks["stopped"]["port_free"]:
                raise RuntimeError(f"housekeeping ({tag}): {bad or checks}")
        browser.close()
    run.step("housekeeping", **result)
    return result


def _en_only_strings() -> list[str]:
    cat = PROJECT / "src" / "recruiter_copilot" / "static" / "i18n"
    en = json.loads((cat / "en.json").read_text(encoding="utf-8"))
    pl = json.loads((cat / "pl.json").read_text(encoding="utf-8"))
    return sorted(
        v
        for k, v in en.items()
        if isinstance(v, str) and "{" not in v and len(v) >= 12 and pl.get(k) != v
    )


def settings_flow(run: Run, config_dir: Path) -> dict:
    """#2372: the Settings page — EN light 1280 (key kept in memory) and PL dark 390 (key
    remembered); after each save the input is empty and the key is nowhere in the page or
    localStorage; Forget clears it (and the remembered file). Overflow / placeholders / (PL)
    untranslated checked on every view."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    en_only = _en_only_strings()
    result: dict = {"layouts": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        for locale, lang, scheme, w, h in SETTINGS_LAYOUTS:
            tag = f"{lang}_{scheme}_{w}"
            remember = lang == "pl"
            ctx = browser.new_context(
                viewport={"width": w, "height": h}, color_scheme=scheme, locale=locale
            )
            page = ctx.new_page()
            run.watch(page)
            page.set_default_timeout(run.budget_ms(30))
            page.goto(run.base + "/")
            if page.locator("#topbar-toggle").is_visible():  # W6a: at 390 the bar is a menu
                page.click("#topbar-toggle")
            page.click("#nav-settings")  # the top bar's link
            page.wait_for_url(re.compile(r"/settings$"))
            _routes_ready(page, run)
            checks: dict = {"page": _page_checks(page, lang, en_only)}
            run.shot(page, f"settings_{tag}")
            page.fill("#key-anthropic", SETTINGS_DUMMY_KEY)
            if remember:
                page.check("#remember-anthropic")
            page.click("#save")
            expect(page.locator("#save-status.ok")).to_be_visible()
            state = page.locator("#state-anthropic").inner_text()
            echoed = page.locator("#key-anthropic").input_value()
            in_page = SETTINGS_DUMMY_KEY in page.content()
            storage = page.evaluate("JSON.stringify(Object.assign({}, window.localStorage))")
            remembered_file = (config_dir / "keys.json").is_file()
            checks["saved"] = _page_checks(page, lang, en_only)
            run.shot(page, f"settings_saved_{tag}")
            page.click('[data-forget="anthropic"]')
            page.locator('dialog [data-act="yes"]').click()
            expect(page.locator('[data-forget="anthropic"]')).to_be_disabled()
            after = {
                "state": page.locator("#state-anthropic").inner_text(),
                "remembered_file": (config_dir / "keys.json").is_file(),
            }
            row = {
                "lang": lang,
                "scheme": scheme,
                "width": w,
                "remember": remember,
                "state_after_save": state,
                "input_after_save": "empty" if echoed == "" else "NOT EMPTY",
                "key_in_page": in_page,
                "key_in_storage": SETTINGS_DUMMY_KEY in storage,
                "remembered_file_after_save": remembered_file,
                "after_forget": after,
                **checks,
            }
            # W3b: the run-mode table in local / mix / cloud (+ the cockpit's cloud-STT banner)
            row["modes"] = run_modes_flow(run, page, tag, lang, en_only)
            checks.update({f"mode_{k}": v["checks"] for k, v in row["modes"].items()})
            result["layouts"].append(row)
            ctx.close()
            bad = {
                k: v
                for k, v in checks.items()
                if v["overflow_px"] > 0 or v["placeholders"] or v["untranslated"]
            }
            if bad or echoed or in_page or row["key_in_storage"]:
                raise RuntimeError(f"settings ({tag}): {row}")
            if remembered_file is not remember or after["remembered_file"]:
                raise RuntimeError(f"settings ({tag}): remembered file wrong: {row}")
        browser.close()
    run.step("settings", **result)
    return result


def _routes_ready(page, run: Run) -> None:
    """W3b: the run-mode table is drawn and the model listing has answered."""
    page.wait_for_function(
        "document.querySelectorAll('#routes-body tr').length > 0 && "
        "!document.getElementById('models-note').textContent.includes('…')",
        timeout=run.budget_ms(30),
    )


def _save_ok(page) -> None:
    from playwright.sync_api import expect  # noqa: PLC0415

    page.click("#save")
    expect(page.locator("#save-status.ok")).to_be_visible()
    page.wait_for_function("!document.getElementById('models-note').textContent.includes('…')")


def run_modes_flow(run: Run, page, tag: str, lang: str, en_only: list[str]) -> dict:
    """W3b (#2383/#2370) on the Settings page: local (as found) → mix (a DUMMY OpenAI key in
    memory; prep + live STT in the cloud, the analysis model changed, a second local model) →
    cloud; a screenshot + overflow / placeholder / untranslated checks for each; then the
    cockpit of the smoke's interview with live STT in the cloud (the persistent "audio leaves
    this machine" banner; no capture is started, so nothing is sent); back to local, key
    forgotten. The DUMMY key never leaves this machine (no cloud call is made anywhere)."""
    from playwright.sync_api import expect  # noqa: PLC0415

    out: dict = {}

    def view(name: str) -> dict:
        rows = page.evaluate(
            """() => Array.from(document.querySelectorAll('#routes-body tr')).map((tr) => ({
              name: tr.dataset.feature,
              backend: tr.querySelector('select[data-backend]').value,
              model: tr.querySelector('select[data-model]').value,
              warnings: tr.querySelectorAll('.route-warn li').length }))"""
        )
        si1 = page.locator("#runs-si1")
        info = {
            "rows": rows,
            "si1": si1.inner_text() if si1.is_visible() else "",
            "checks": _page_checks(page, lang, en_only),
        }
        run.shot(page, f"settings_{name}_{tag}")
        return info

    out["local"] = view("local")
    if any(r["backend"] != "local" for r in out["local"]["rows"]):
        raise RuntimeError(f"local mode shows a cloud row: {out['local']}")
    page.fill("#key-openai", SETTINGS_DUMMY_KEY)  # memory only (no Remember)
    page.check('input[name="run-mode"][value="mix"]')
    page.select_option("#be-prep", "cloud")
    page.select_option("#be-stt_live", "cloud")
    page.select_option("#mo-matcher_llm", "llama3.1:8b")
    _save_ok(page)
    out["mix"] = view("mix")
    page.check('input[name="run-mode"][value="cloud"]')
    _save_ok(page)
    out["cloud"] = view("cloud")
    if any(r["backend"] != "cloud" for r in out["cloud"]["rows"]) or not out["cloud"]["si1"]:
        raise RuntimeError(f"cloud mode is not all cloud: {out['cloud']}")
    # the cockpit with live STT in the cloud: (re)open the smoke interview's cockpit child
    ids = page.evaluate("""async () => {
          const ws = await (await fetch('/api/workspace')).json();
          const slug = ws.jobs[0].slug;
          const job = await (await fetch('/api/jobs/' + slug)).json();
          return { slug: slug, name: job.interviews[0].name, running: !!job.interviews[0].cockpit_url };
        }""")
    base = f"/api/interviews/{ids['slug']}/{ids['name']}/cockpit"
    if ids["running"]:  # the child opened earlier runs the routes it was started with: stop it
        page.evaluate("async (u) => (await fetch(u, { method: 'POST' })).status", base + "/stop")
    opened = page.evaluate("async (u) => (await fetch(u, { method: 'POST' })).json()", base)
    if not opened.get("url"):
        raise RuntimeError(f"the cloud-STT cockpit did not open: {opened}")
    cockpit = page.context.new_page()
    run.watch(cockpit)
    cockpit.goto(opened["url"])
    expect(cockpit.locator("#questions li").first).to_be_visible(timeout=run.budget_ms(30))
    banner = cockpit.locator("#audio-out")
    expect(banner).to_be_visible()
    out["cockpit"] = {
        "banner": banner.inner_text(),
        "checks": _page_checks(cockpit, lang, en_only),
    }
    run.shot(cockpit, f"cockpit_cloud_stt_{tag}", full=False)
    if SETTINGS_DUMMY_KEY in cockpit.content():
        raise RuntimeError("the dummy key reached the cockpit page")
    cockpit.close()
    page.evaluate("async (u) => (await fetch(u, { method: 'POST' })).status", base + "/stop")
    # back to local only, the key forgotten — the next layout starts from scratch
    page.check('input[name="run-mode"][value="local"]')
    _save_ok(page)
    page.click('[data-forget="openai"]')
    page.locator('dialog [data-act="yes"]').click()
    expect(page.locator('[data-forget="openai"]')).to_be_disabled()
    return out


def _key_hits(paths: list[Path], key: str) -> list[str]:
    """Files under ``paths`` whose bytes hold ``key`` (names only, never the bytes)."""
    hits: list[str] = []
    for root in paths:
        files = [root] if root.is_file() else (root.rglob("*") if root.exists() else [])
        for p in files:
            if p.is_file() and key.encode() in p.read_bytes():
                hits.append(str(p))
    return hits


def keyed_flow(run: Run, docs: dict[str, Path], base: str) -> dict:
    """#2048 F3: the job page served by the keyed child (dummy key, local model unreachable)."""
    from playwright.sync_api import expect, sync_playwright  # noqa: PLC0415

    result: dict = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 800}, color_scheme="light", locale="en-US"
        )
        page = ctx.new_page()
        run.watch(page)
        page.set_default_timeout(run.budget_ms(30))
        page.goto(base + "/job/backend-developer-python")
        expect(page.locator("#dw-gen .draft-with")).to_be_visible()
        if DUMMY_KEY in page.content():
            raise RuntimeError("the api key reached the page")
        job = page.evaluate(
            "async () => (await fetch('/api/jobs/backend-developer-python')).json()"
        )
        if job["prep"]["local"]["reachable"] is not False:
            raise RuntimeError(f"the local model should be unreachable here: {job['prep']}")
        # the prepare form: API + a CV + no tick + no local model → the hint
        page.check('#dw-prep input[value="api"]')
        page.set_input_files("#iv-cv", str(docs["cv"]))
        hint = page.locator("#dw-prep .dw-hint")
        expect(hint).to_be_visible()
        expect(hint).to_contain_text("local model is not reachable")
        label = page.locator("#dw-prep .dw-send").inner_text().strip()
        if "CV" not in label or "candidate documents" in label:
            raise RuntimeError(f"the tick label does not say the CV goes: {label!r}")
        hint_text = hint.inner_text()
        run.shot(page, "keyed_cv_hint")
        page.check("#dw-prep [data-dw-send]")
        expect(hint).to_have_count(0)
        ticked_line = page.locator("#si1-prep").inner_text()
        run.shot(page, "keyed_cv_ticked", full=False)
        # a job draft on the (stub) api provider, built by serve_workspace(prep_chat_factory=…)
        page.check('#dw-gen input[value="api"]')
        gen_line = page.locator("#si1-gen").inner_text()
        page.click("#generate")
        expect(page.locator("#gen-status")).to_contain_text(
            re.compile("Draft ready|No draft"), timeout=run.budget_ms(60)
        )
        status = page.locator("#gen-status").inner_text()
        if "No draft" in status:
            raise RuntimeError(f"keyed generation failed: {status}")
        draft = page.evaluate(
            "async () => (await fetch('/api/jobs/backend-developer-python/draft')).json()"
        )
        run.shot(page, "keyed_draft_ready")
        result = {
            "hint": hint_text,  # shown before the tick; hidden once it is ticked
            "tick_label": label,
            "prep_line_ticked": ticked_line,
            "gen_line_api": gen_line,
            "draft_provider": draft["stats"].get("provider"),
            "draft_model": draft["stats"].get("model"),
        }
        if result["draft_model"] != "stub-api":
            raise RuntimeError(f"the api draft did not come from the api stub: {result}")
        run.step("keyed_picker", **result)
        ctx.close()
        browser.close()
    return result


def start_app(
    out: Path, workspace: Path, port: int, log_name: str, extra: list[str], env: dict | None
) -> tuple[subprocess.Popen, object]:
    """The workspace app as a child of this script (own session; ONE SIGINT stops it). Its
    config dir is always a temp folder under ``out`` (#2372: never ~/.config/second-chair)."""
    explicit_mode = env is not None and "SECOND_CHAIR_MODE" in env
    env = dict(os.environ if env is None else env)
    for var in list(env):  # W3b: routes come from the page / the caller, never the shell
        if var in ("PROFILE", "PREP_PROFILE") or var.startswith(ROUTE_ENV_PREFIXES):
            env.pop(var)
    if not explicit_mode:
        env.pop("SECOND_CHAIR_MODE", None)
    env[CONFIG_DIR_ENV] = str(out / ("config_" + log_name.removesuffix(".log")))
    log = (out / log_name).open("w", encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_serve",
        "--workspace",
        str(workspace),
        "--port",
        str(port),
        *extra,
    ]
    logger.info("workspace app: %s", " ".join(cmd))
    proc = subprocess.Popen(  # noqa: S603 — our own script
        cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
    )
    return proc, log


def wait_started(proc: subprocess.Popen, port: int, log_path: Path) -> None:
    if not procs.wait_listening(port, proc, 30):
        raise RuntimeError(f"workspace app did not start (see {log_path})")


def stop_app(proc: subprocess.Popen, log, port: int, workspace: Path) -> dict:
    """ONE SIGINT (the app stops its cockpit children itself), bounded; then the checks."""
    child_ports = [p for p in range(port + 1, port + 41) if not port_free(p)]
    t_stop = time.monotonic()
    code = procs.stop_process(
        proc, 40, on_escalate=lambda: logger.error("workspace app ignored SIGINT for 40 s; SIGTERM")
    )
    log.close()
    return {
        "exit_code": code,
        "seconds": round(time.monotonic() - t_stop, 1),
        "child_ports_before": child_ports,
        "listening_after": [p for p in [port, *child_ports] if not port_free(p)],
        "serve_locks_left": [str(p) for p in workspace.rglob(".serve.lock")],
    }


def _clean(stop: dict) -> bool:
    return stop["exit_code"] == 0 and not stop["listening_after"] and not stop["serve_locks_left"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="run folder (default: a new temp folder)")
    ap.add_argument("--real-model", action="store_true", help="draft with the local model")
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--_serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--keyed", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--workspace", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args._serve:
        return serve_main(args)

    out = check_out_dir(Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="sc_ui_")))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(out / "smoke.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    workspace = out / "workspace"
    docs = write_docs(out / "docs")
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    proc, server_log = start_app(
        out, workspace, port, "server.log", ["--real-model"] if args.real_model else [], None
    )
    summary: dict = {"out": str(out), "real_model": args.real_model, "port": port, "ok": False}
    run = Run(out, base, args.real_model, args.timeout_s)
    try:
        wait_started(proc, port, out / "server.log")
        summary.update(browser_flow(run, docs, workspace))
        summary["candidate_docs"] = candidate_docs_flow(run, docs)
        summary["question_kinds"] = kinds_flow(run)  # #2373
        summary["settings"] = settings_flow(run, out / "config_server")
        summary["pl_wording"] = pl_wording_flow(run)  # W4b (#2374)
        summary["navigation"] = navigation_flow(run)  # W6a (#2371)
        summary["housekeeping"] = housekeeping_flow(run, workspace)  # W6b (#2382 + #2380)
        summary["ok"] = True
    except Exception as e:  # noqa: BLE001 — record, then always stop the server
        logger.exception("smoke run failed")
        summary["error"] = f"{type(e).__name__}: {e}"
    finally:
        summary["stop"] = stop_app(proc, server_log, port, workspace)
        if args.real_model:
            summary["model_unloaded"] = unload_model()
    # #2372: the page's dummy key — in no log, no workspace file, no config file after Forget
    summary["settings_key_hits"] = _key_hits(
        [out / "server.log", out / "smoke.log", workspace, out / "config_server"],
        SETTINGS_DUMMY_KEY,
    )
    if summary["settings_key_hits"]:
        summary["ok"] = False
        summary["error"] = "the Settings page's dummy key was found on disk or in a log"

    # #2048 F3: the keyed-picker step — a dummy key and an unreachable local model URL in the
    # keyed CHILD's environment only (this process never holds a key)
    keyed_ok = False
    if summary["ok"] and _clean(summary["stop"]):
        k_port = pick_port(port + 45)
        dead = procs.pick_port(range(k_port + 50, k_port + 90))  # nothing listens there
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        # W3b: the cloud "Draft with" choice needs mix mode (a key alone keeps local only)
        env.update(
            OPENAI_API_KEY=DUMMY_KEY,
            OLLAMA_BASE_URL=f"http://127.0.0.1:{dead}/v1",
            SECOND_CHAIR_MODE="mix",
        )
        k_proc, k_log = start_app(out, workspace, k_port, "server_keyed.log", ["--keyed"], env)
        try:
            wait_started(k_proc, k_port, out / "server_keyed.log")
            summary["keyed"] = keyed_flow(run, docs, f"http://127.0.0.1:{k_port}")
            keyed_ok = True
        except Exception as e:  # noqa: BLE001 — record, then always stop the server
            logger.exception("keyed-picker step failed")
            summary["keyed_error"] = f"{type(e).__name__}: {e}"
        finally:
            summary["keyed_stop"] = stop_app(k_proc, k_log, k_port, workspace)
        keyed_ok = keyed_ok and _clean(summary["keyed_stop"])
        if DUMMY_KEY in (out / "server_keyed.log").read_text(encoding="utf-8"):
            summary["keyed_error"] = "the dummy key appeared in the keyed server's log"
            keyed_ok = False
    unexpected = [
        e
        for e in run.http_errors
        if (e["status"], e["method"]) not in EXPECTED_HTTP
        and not e["url"].endswith("/favicon.ico")  # the cockpit page has no icon link
    ]
    summary.update(
        steps=run.steps,
        screenshots=run.shots,
        console_errors=run.console,
        http_errors=run.http_errors,
        unexpected_http_errors=unexpected,
        wall_s=round(time.monotonic() - run.t0, 1),
    )
    clean = _clean(summary["stop"])
    summary["ok"] = bool(
        summary["ok"] and clean and keyed_ok and not run.console and not unexpected
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    logger.info("summary → %s (ok=%s)", out / "summary.json", summary["ok"])
    return 0 if summary["ok"] else 1


def unload_model() -> bool:
    """Real-model runs: unload the chat model (Ollama keep_alive 0) so the GPU is idle again."""
    from recruiter_copilot.config import load_settings  # noqa: PLC0415
    from recruiter_copilot.llm import OllamaProvider  # noqa: PLC0415

    settings = load_settings(env_file=PROJECT / "config" / ".env")
    ok = OllamaProvider(settings).reset_prompt_cache()
    logger.info("model %s unloaded: %s", settings.ollama_model, ok)
    return ok


if __name__ == "__main__":
    os.chdir(PROJECT)
    sys.exit(main())

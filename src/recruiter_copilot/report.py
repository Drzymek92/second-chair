"""Render a :class:`~recruiter_copilot.models.Report` to markdown and self-contained HTML (D17, D18).

The report is the interviewer's deliverable and the project's honesty surface:

- **D17 — evidence-cited or "not evidenced".** Every finding renders its verbatim quote(s) with
  timestamps, its score and confidence; every contradiction renders BOTH sides and names the source
  document; a finding the verifier stripped bare is rendered *as* ``not evidenced``, never hidden.
- **D18 / SI1 — disclosure + consent.** The report states which profile ran (``local``/``api``),
  whether any data left the machine, and the consent record (who informed whom, when, how).
- **D14 / SI1 — self-contained HTML.** The HTML makes NO third-party request: inline CSS only, no
  CDN, no webfont, no external ``src``/``href``. ``tests/test_report.py`` asserts this.

Rendering is **pure** (MOD): ``Report`` in, strings out — no file I/O, no clock, no settings read.
The CLI writes the strings to disk (``output_paths`` names the two files with one shared timestamp),
into the session folder so ``second-chair purge`` removes them (D18). ``build_report`` is the
thin, still-pure assembly seam that turns an ``AnalysisResult`` + ``Settings`` + ``Session`` into a
``Report``; only it reads ``Settings`` (to fill the disclosure), and it takes no I/O either.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .models import (
    DEFAULT_QUESTION_KIND,
    QUESTION_KINDS,
    Profile,
    ProviderDisclosure,
    QuestionState,
    Report,
    Session,
)

if TYPE_CHECKING:  # avoid a runtime import cycle; analysis imports nothing from here
    from .analysis import AnalysisResult
    from .config import Settings


#: Rendered (md + HTML) in place of the CEFR line when ``cefr_estimate`` is empty. The estimate is
#: DEFERRED (D17, OPEN_DESIGN G9, #2008): say so explicitly rather than leave a bare dash that reads
#: like a missing value. A set estimate still renders as ``CEFR estimate: <value>``.
CEFR_NOT_ESTIMATED = "CEFR: not estimated (deferred — see D17)"


# ── assembly (pure; the only place Settings is read) ─────────────────────────────────────────


@dataclass
class RoutedDisclosure(ProviderDisclosure):
    """SI1 + W3b: the D15 ``ProviderDisclosure`` plus what this run's routes were. ``routes``:
    one record per feature (``config.Route.as_record`` + ``used`` = this run used it); ``mode``
    the run mode; ``candidate_docs`` = ``sent`` | ``not_sent`` (a cloud analysis without the
    per-run tick) | ``local`` (read on this machine) | ``""`` (unknown / not analysed)."""

    mode: str = ""
    routes: list[dict[str, object]] = field(default_factory=list)
    candidate_docs: str = ""


def disclosure_from_settings(
    settings: Settings,
    *,
    stt_feature: str = "stt_live",
    candidate_docs_sent: bool | None = None,
) -> RoutedDisclosure:
    """SI1: capture exactly what processed the data, so the report can state the egress honestly.
    W3b: per feature — the analysis and ``stt_feature`` routes fill the old fields; ``routes``
    records every feature (backend, provider, model) and which this run used."""
    from .config import FEATURE_NAMES, effective_mode, feature_in_use, route_for  # noqa: PLC0415

    used = {"analysis", stt_feature}
    if feature_in_use(settings, "matcher_llm"):
        used.add("matcher_llm")
    records = []
    for name in FEATURE_NAMES:
        r = route_for(settings, name)
        records.append({**r.as_record(), "used": name in used})
    chat = route_for(settings, "analysis")
    stt = route_for(settings, stt_feature)
    left = any(rec["backend"] == "cloud" and rec["used"] for rec in records)
    if chat.backend == "local":
        docs = "local"
    elif candidate_docs_sent is None:
        docs = ""
    else:
        docs = "sent" if candidate_docs_sent else "not_sent"
    return RoutedDisclosure(
        profile=Profile.API if left else Profile.LOCAL,
        stt_provider=settings.stt_provider_name(stt_feature),
        chat_provider=chat.provider,
        stt_model=stt.model,
        chat_model=chat.model,
        data_left_machine=left,
        mode=effective_mode(settings),
        routes=records,
        candidate_docs=docs,
    )


def build_report(
    session: Session,
    result: AnalysisResult,
    settings: Settings,
    *,
    generated_at: str | None = None,
    stt_feature: str = "stt_live",
    candidate_docs_sent: bool | None = None,
) -> Report:
    """Assemble a ``Report`` from an ``AnalysisResult`` (disclosure from settings, consent from the
    session). Pure: no file I/O. ``generated_at`` defaults to now (UTC, ISO-8601 to the second).
    ``stt_feature`` = the STT row that made the transcript; ``candidate_docs_sent`` = the per-run
    tick of a cloud analysis (W3b)."""
    when = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    withheld: dict[str, int] = {}
    for m in result.filtered_meta_lines:  # #2007: count + rule only, never the line text
        withheld[m.rule] = withheld.get(m.rule, 0) + 1
    fit = result.fit
    warning = coverage_warning(session)
    if warning:  # #2381: shown next to the score; the deterministic fit has no other summary
        fit = replace(fit, summary=f"{warning} {fit.summary}".strip())
    return Report(
        session_id=session.id,
        generated_at=when,
        disclosure=disclosure_from_settings(
            settings, stt_feature=stt_feature, candidate_docs_sent=candidate_docs_sent
        ),
        consent=session.consent,
        analyses=result.analyses,
        fit=fit,
        language=result.language,
        withheld_meta_lines=withheld,
        question_kinds={q.id: q.kind_or_default() for q in session.questions},  # #2373
    )


#: #2373: a group heading per question type (the report stays English, like the rest of it).
KIND_HEADINGS = {
    "experience": "Experience questions",
    "technical": "Technical questions",
    "knowledge": "Knowledge questions",
    "behavioural": "Behavioural questions",
}


def findings_by_kind(report: Report) -> list[tuple[str, list]] | None:
    """#2373: the per-question findings grouped by question type, in ``QUESTION_KINDS`` order
    (empty groups left out; the findings keep their order inside a group). ``None`` = render
    them ungrouped, as before: an older report without ``question_kinds``, or one whose
    questions are all of ONE type (e.g. every interview prepared before #2373 — its report stays
    byte-identical)."""
    if not report.question_kinds:
        return None
    by: dict[str, list] = {k: [] for k in QUESTION_KINDS}
    for qa in report.analyses:
        kind = report.question_kinds.get(qa.question_id, DEFAULT_QUESTION_KIND)
        by[kind if kind in by else DEFAULT_QUESTION_KIND].append(qa)
    groups = [(k, qas) for k, qas in by.items() if qas]
    return groups if len(groups) > 1 else None


def _group_heading(kind: str, n: int) -> str:
    return f"{KIND_HEADINGS[kind]} ({n})"


COVERAGE_INCOMPLETE = "⚠ Coverage incomplete"


def planned_question_ids(session: Session) -> list[str]:
    """The questions the interview planned to ask: the plan's sections when it names any, else
    the whole bank (in bank order)."""
    bank = [q.id for q in session.questions]
    sections = session.plan.sections if session.plan else []
    planned = {qid for s in sections for qid in s.question_ids}
    return [qid for qid in bank if qid in planned] if planned else bank


def coverage_gaps(session: Session) -> list[str]:
    """#2381: planned questions never marked asked/answered (still pending, or skipped)."""
    states = {q.id: q.state for q in session.questions}
    open_states = (QuestionState.PENDING, QuestionState.SKIPPED)
    return [qid for qid in planned_question_ids(session) if states.get(qid) in open_states]


def coverage_warning(session: Session) -> str:
    """#2381 (field test 12-01: fit 0.32 driven by unasked/unmarked questions): the line shown
    next to the fit score when planned questions were not asked or not marked. ``""`` = none."""
    gaps = coverage_gaps(session)
    if not gaps:
        return ""
    planned = len(planned_question_ids(session))
    return (
        f"{COVERAGE_INCOMPLETE}: {len(gaps)} of {planned} planned questions were not asked or "
        f"not marked asked ({', '.join(gaps)}). The score counts only the requirements that "
        "marked, evidenced answers probed — read it as partial, not as a verdict."
    )


def output_paths(folder: Path, when: datetime | None = None) -> dict[str, Path]:
    """The two report paths for one run, sharing a single ``<YYYYMMDD>_<HHMMSS>`` timestamp
    (house output-naming). Pure — builds paths, touches no disk."""
    when = when or datetime.now()
    stamp = when.strftime("%Y%m%d_%H%M%S")
    base = f"report_{stamp}"
    return {"md": folder / f"{base}.md", "html": folder / f"{base}.html"}


# ── shared helpers ───────────────────────────────────────────────────────────────────────────


def _yn(value: bool) -> str:
    return "yes" if value else "no"


def _span(ev) -> str:
    return f"[{ev.t_start:.2f}–{ev.t_end:.2f}s]"


_SENT_BY_FEATURE = {
    "analysis": "the transcript",
    "matcher_llm": "transcript lines",
    "stt_live": "the live call audio",
    "stt_posthoc": "the recording's audio",
    "prep": "job documents",
}
_DOCS_LINE = {
    "local": "read on this machine (the analysis ran locally)",
    "sent": "SENT to the cloud analysis provider — the recruiter ticked it for this run",
    "not_sent": "NOT sent — the cloud analysis read the transcript only (no per-run tick)",
}


def _egress_line(d: ProviderDisclosure) -> str:
    if not d.data_left_machine:
        return "no — all processing stayed on this machine"
    cloud = [r for r in getattr(d, "routes", []) if r["used"] and r["backend"] == "cloud"]
    if not cloud:  # a disclosure without routes (pre-W3b shape)
        return (
            f"yes — the transcript and candidate documents were sent to "
            f"{d.chat_provider} (chat) / {d.stt_provider} (transcription)"
        )
    parts = []
    for r in cloud:
        what = _SENT_BY_FEATURE.get(str(r["feature"]), "data")
        if r["feature"] == "analysis" and getattr(d, "candidate_docs", "") == "sent":
            what += " and the candidate documents"
        parts.append(f"{r['feature']} → {r['provider']} ({r['model']}): {what}")
    return "yes — " + "; ".join(parts)


def _route_lines(d: ProviderDisclosure) -> list[str]:
    """W3b: one plain line per feature route (+ the mode and the candidate-documents line)."""
    routes = getattr(d, "routes", [])
    if not routes:
        return []
    out = [f"Run mode: {getattr(d, 'mode', '') or '—'}"]
    for r in routes:
        unused = "" if r["used"] else " (not used in this run)"
        out.append(f"Route {r['feature']}: {r['backend']} — {r['provider']} ({r['model']}){unused}")
    docs = _DOCS_LINE.get(getattr(d, "candidate_docs", ""))
    if docs:
        out.append(f"Candidate documents: {docs}")
    return out


def _withheld_line(withheld: dict[str, int]) -> str:
    """#2007 audit line: how many candidate lines the meta/tool-talk filter withheld, and by which
    rule(s). Count + rule only — never the withheld text. ``""`` when nothing was withheld."""
    total = sum(withheld.values())
    if total <= 0:
        return ""
    rules = ", ".join(f"{rule} ×{n}" for rule, n in sorted(withheld.items()))
    noun = "line" if total == 1 else "lines"
    label = "rule" if len(withheld) == 1 else "rules"
    return f"{total} {noun} withheld as meta/tool talk ({label}: {rules}) — not analysed."


def _derived_line(qa) -> str:
    """#2066 (opt-in derivation): the per-question label for an answer read from a DERIVED span.
    ``""`` for a saved or matched answer — nothing is shown, so the off report is unchanged."""
    if not qa.derived:
        return ""
    span = ""
    if len(qa.derived_span) == 2:
        span = f" [{qa.derived_span[0]:.2f}–{qa.derived_span[1]:.2f}s]"
    return (
        f"Answer span derived from the asked-mark, not saved live{span} — lower confidence "
        "than a saved answer"
    )


def _derived_summary(report: Report) -> str:
    """#2066: one line under the findings when any answer came from a derived span."""
    n = sum(1 for qa in report.analyses if qa.derived)
    if not n:
        return ""
    noun = "answer span was" if n == 1 else "answer spans were"
    return (
        f"{n} {noun} derived from asked-marks, not saved live (DERIVE_UNSAVED_SPANS) — each "
        "runs from its question's asked-mark to the line before the next asked-mark (or to the "
        "end of the transcript)."
    )


def _confidence_label(qa) -> str:
    return f"confidence {qa.confidence:.2f}" + (", derived span" if qa.derived else "")


def _truncation_line(signals: list[str]) -> str:
    """#2026: one reader-facing line when a model call for this question was truncated, naming
    the signal(s) that fired. ``""`` when none did (nothing is shown)."""
    if not signals:
        return ""
    label = "signal" if len(signals) == 1 else "signals"
    return f"⚠ Prompt truncated ({', '.join(signals)} {label}) — this finding may be incomplete"


# D27: reports carry the public product name (markdown heading, HTML <title> and <h1>).
PRODUCT_NAME = "Second Chair"


def report_title(session_id: str) -> str:
    """The report title (unescaped) — one source for the markdown heading and the HTML title/h1."""
    return f"{PRODUCT_NAME} · Interview analysis — {session_id}"


# ── markdown ─────────────────────────────────────────────────────────────────────────────────


def render_markdown(report: Report) -> str:
    d = report.disclosure
    c = report.consent
    lines: list[str] = [
        f"# {report_title(report.session_id)}",
        "",
        f"_Generated {report.generated_at}. Decision support only — not an automated "
        "hiring decision (SI2); every finding is editable before use._",
        "",
        "## Disclosure (D18 / SI1)",
        "",
        f"- Runtime profile: **{d.profile.value}**",
        f"- Data left this machine: **{_egress_line(d)}**",
        f"- Transcription: {d.stt_provider}" + (f" ({d.stt_model})" if d.stt_model else ""),
        f"- Analysis model: {d.chat_provider}" + (f" ({d.chat_model})" if d.chat_model else ""),
        *[f"- {line}" for line in _route_lines(d)],
        "",
        "## Consent (SI3)",
        "",
        f"- Candidate agreed to recording: **{_yn(c.candidate_agreed)}**",
        f"- Informed by: {c.informed_by or '—'}",
        f"- Informed at: {c.informed_at or '—'}",
        f"- Method: {c.method or '—'}",
    ]
    if not c.is_complete:
        lines.append(
            "- ⚠ Consent record is INCOMPLETE — recording must not begin until it is "
            "filled (D18)."
        )
    lines += ["", "## Fit assessment", ""]
    lines += _fit_md(report)
    lines += ["", "## Per-question findings", ""]
    groups = findings_by_kind(report)
    if groups is None:
        for qa in report.analyses:
            lines += _question_md(qa)
    else:  # #2373: one "### <Type> questions (n)" group per type, the findings one level down
        for kind, qas in groups:
            lines += [f"### {_group_heading(kind, len(qas))}", ""]
            for qa in qas:
                lines += _question_md(qa, level=4)
    if derived := _derived_summary(report):
        lines += ["", f"_{derived}_"]
    if withheld := _withheld_line(report.withheld_meta_lines):
        lines += ["", f"_{withheld}_"]
    if report.language is not None:
        lines += ["", "## Language assessment (indicative)", ""]
        lines += _language_md(report.language)
    if report.interviewer_summary:
        lines += ["", "## Interviewer summary", "", report.interviewer_summary]
    return "\n".join(lines).rstrip() + "\n"


def _fit_md(report: Report) -> list[str]:
    fit = report.fit
    score = "not computed" if fit.weighted_score is None else f"{fit.weighted_score:.2f} / 1.00"
    out = [f"- Weighted requirement score: **{score}**"]
    if fit.summary:
        out.append(f"- {fit.summary}")
    if fit.coverage:
        out += ["", "| Requirement | Coverage |", "| --- | --- |"]
        out += [f"| {rc.requirement_id} | {rc.coverage.value} |" for rc in fit.coverage]
    return out


def _question_md(qa, level: int = 3) -> list[str]:
    hashes = "#" * level
    if qa.not_evidenced:
        head = f"{hashes} {qa.question_id} — NOT EVIDENCED"
    else:
        score = "n/a" if qa.score is None else f"{qa.score}/5"
        head = f"{hashes} {qa.question_id} — score {score} ({_confidence_label(qa)})"
    out = [head, ""]
    if derived := _derived_line(qa):
        out += [f"_{derived}._", ""]
    if truncated := _truncation_line(qa.truncation):
        out += [f"**{truncated}**", ""]
    if qa.interviewer_edit:
        out += [f"> Interviewer edit: {qa.interviewer_edit}", ""]
    if qa.summary:
        out += [qa.summary, ""]
    if qa.not_evidenced:
        out += [
            "_No transcript evidence survived grounding verification for this question " "(D17)._",
            "",
        ]
    if qa.evidence:
        out.append("**Evidence:**")
        out += [f'- "{ev.quote}" {_span(ev)}' for ev in qa.evidence]
        out.append("")
    for con in qa.contradictions:
        out += [
            f"**Contradiction ({con.severity.value}):** {con.claim}",
            f'- Transcript: "{con.transcript_quote.quote}" {_span(con.transcript_quote)}',
            f'- {con.source_doc}: "{con.source_quote}"',
        ]
        if con.explanation:
            out.append(f"- {con.explanation}")
        out.append("")
    if qa.compared_answers:  # #2015: ids only, never the answer text
        out += [f"Compared with earlier answers: {', '.join(qa.compared_answers)}", ""]
    return out


def _language_md(language) -> list[str]:
    cefr = language.cefr_estimate
    out = [
        f"- Language: {language.language}",
        f"- CEFR estimate: **{cefr}**" if cefr else f"- {CEFR_NOT_ESTIMATED}",
    ]
    for obs in language.observations:
        out.append(f"- {obs}")
    if language.evidence:
        out += ["", "**Evidence:**"]
        out += [f'- "{ev.quote}" {_span(ev)}' for ev in language.evidence]
    out += ["", f"_{language.disclaimer}_"]
    return out


# ── HTML (self-contained: inline CSS, no external request — D14 / SI1) ──────────────────────

# CSS uses only /* */ comments and carries no url() / import, so the page pulls nothing.
_STYLE = """
:root { color-scheme: light dark; }
body { font: 15px/1.5 system-ui, sans-serif; max-width: 52rem; margin: 2rem auto;
       padding: 0 1rem; color: #1a1a1a; background: #fff; }
h1 { font-size: 1.6rem; } h2 { font-size: 1.2rem; margin-top: 2rem;
     border-bottom: 1px solid #ddd; padding-bottom: .2rem; }
h3 { font-size: 1.02rem; margin-bottom: .2rem; }
.meta { color: #555; font-size: .9rem; }
.egress-yes { color: #a0410a; font-weight: 600; }
.egress-no { color: #1a6f2b; font-weight: 600; }
.warn { color: #a0410a; font-weight: 600; }
blockquote { margin: .3rem 0 .3rem .5rem; padding-left: .7rem;
             border-left: 3px solid #bbb; color: #333; }
.ts { color: #777; font-size: .82rem; }
.notev { color: #777; font-style: italic; }
.truncated { color: #a0410a; }
.sev-high { color: #a0410a; font-weight: 600; }
.sev-medium { color: #9a6a00; font-weight: 600; }
.sev-low { color: #555; font-weight: 600; }
table { border-collapse: collapse; margin: .5rem 0; }
th, td { border: 1px solid #ccc; padding: .25rem .6rem; text-align: left; }
.disclaimer { color: #555; font-size: .88rem; font-style: italic; }
section { margin-bottom: .5rem; }
"""


def _esc(text: str) -> str:
    return html.escape(text or "")


def _span_html(ev) -> str:
    return f'<span class="ts">[{ev.t_start:.2f}–{ev.t_end:.2f}s]</span>'


def render_html(report: Report) -> str:
    d = report.disclosure
    c = report.consent
    body: list[str] = [
        f"<h1>{_esc(report_title(report.session_id))}</h1>",
        f'<p class="meta">Generated {_esc(report.generated_at)}. Decision support only '
        "— not an automated hiring decision (SI2); every finding is editable before use.</p>",
        "<h2>Disclosure (D18 / SI1)</h2>",
        "<ul>",
        f"<li>Runtime profile: <strong>{_esc(d.profile.value)}</strong></li>",
        f'<li>Data left this machine: <span class="{"egress-yes" if d.data_left_machine else "egress-no"}">'
        f"{_esc(_egress_line(d))}</span></li>",
        f"<li>Transcription: {_esc(d.stt_provider)}"
        + (f" ({_esc(d.stt_model)})" if d.stt_model else "")
        + "</li>",
        f"<li>Analysis model: {_esc(d.chat_provider)}"
        + (f" ({_esc(d.chat_model)})" if d.chat_model else "")
        + "</li>",
        *[f"<li>{_esc(line)}</li>" for line in _route_lines(d)],
        "</ul>",
        "<h2>Consent (SI3)</h2>",
        "<ul>",
        f"<li>Candidate agreed to recording: <strong>{_yn(c.candidate_agreed)}</strong></li>",
        f"<li>Informed by: {_esc(c.informed_by) or '—'}</li>",
        f"<li>Informed at: {_esc(c.informed_at) or '—'}</li>",
        f"<li>Method: {_esc(c.method) or '—'}</li>",
        "</ul>",
    ]
    if not c.is_complete:
        body.append(
            '<p class="warn">⚠ Consent record is INCOMPLETE — recording must not begin '
            "until it is filled (D18).</p>"
        )
    body += ["<h2>Fit assessment</h2>", *_fit_html(report)]
    body.append("<h2>Per-question findings</h2>")
    groups = findings_by_kind(report)
    if groups is None:
        for qa in report.analyses:
            body += _question_html(qa)
    else:  # #2373: grouped by question type, the findings one heading level down
        for kind, qas in groups:
            body.append(f"<h3>{_esc(_group_heading(kind, len(qas)))}</h3>")
            for qa in qas:
                body += _question_html(qa, level=4)
    if derived := _derived_summary(report):
        body.append(f'<p class="meta">{_esc(derived)}</p>')
    if withheld := _withheld_line(report.withheld_meta_lines):
        body.append(f'<p class="meta">{_esc(withheld)}</p>')
    if report.language is not None:
        body += ["<h2>Language assessment (indicative)</h2>", *_language_html(report.language)]
    if report.interviewer_summary:
        body += [
            "<h2>Interviewer summary</h2>",
            f"<p>{_esc(report.interviewer_summary)}</p>",
        ]
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(report_title(report.session_id))}</title>\n"
        f"<style>{_STYLE}</style>\n</head>\n<body>\n" + "\n".join(body) + "\n</body>\n</html>\n"
    )


def _fit_html(report: Report) -> list[str]:
    fit = report.fit
    score = "not computed" if fit.weighted_score is None else f"{fit.weighted_score:.2f} / 1.00"
    out = [f"<p>Weighted requirement score: <strong>{_esc(score)}</strong></p>"]
    if fit.summary:
        warn = ' class="warn"' if fit.summary.startswith(COVERAGE_INCOMPLETE) else ""
        out.append(f"<p{warn}>{_esc(fit.summary)}</p>")
    if fit.coverage:
        out.append("<table><thead><tr><th>Requirement</th><th>Coverage</th></tr></thead><tbody>")
        out += [
            f"<tr><td>{_esc(rc.requirement_id)}</td><td>{_esc(rc.coverage.value)}</td></tr>"
            for rc in fit.coverage
        ]
        out.append("</tbody></table>")
    return out


def _question_html(qa, level: int = 3) -> list[str]:
    h = f"h{level}"
    if qa.not_evidenced:
        head = f"<{h}>{_esc(qa.question_id)} — NOT EVIDENCED</{h}>"
    else:
        score = "n/a" if qa.score is None else f"{qa.score}/5"
        head = (
            f"<{h}>{_esc(qa.question_id)} — score {_esc(score)} "
            f"({_esc(_confidence_label(qa))})</{h}>"
        )
    out = ["<section>", head]
    if derived := _derived_line(qa):
        # existing classes only: the off report's stylesheet stays byte-identical (#2066)
        out.append(f'<p class="notev">{_esc(derived)}.</p>')
    if truncated := _truncation_line(qa.truncation):
        out.append(f'<p class="truncated"><strong>{_esc(truncated)}</strong></p>')
    if qa.interviewer_edit:
        out.append(f"<p><em>Interviewer edit:</em> {_esc(qa.interviewer_edit)}</p>")
    if qa.summary:
        out.append(f"<p>{_esc(qa.summary)}</p>")
    if qa.not_evidenced:
        out.append(
            '<p class="notev">No transcript evidence survived grounding verification for this '
            "question (D17).</p>"
        )
    if qa.evidence:
        out.append("<p><strong>Evidence:</strong></p>")
        out += [
            f"<blockquote>“{_esc(ev.quote)}” {_span_html(ev)}</blockquote>" for ev in qa.evidence
        ]
    for con in qa.contradictions:
        out.append(
            f'<p><strong>Contradiction (<span class="sev-{con.severity.value}">'
            f"{_esc(con.severity.value)}</span>):</strong> {_esc(con.claim)}</p>"
        )
        out.append(
            f"<blockquote>Transcript: “{_esc(con.transcript_quote.quote)}” "
            f"{_span_html(con.transcript_quote)}</blockquote>"
        )
        out.append(f"<blockquote>{_esc(con.source_doc)}: “{_esc(con.source_quote)}”</blockquote>")
        if con.explanation:
            out.append(f"<p>{_esc(con.explanation)}</p>")
    if qa.compared_answers:  # #2015: ids only, never the answer text
        ids = ", ".join(_esc(qid) for qid in qa.compared_answers)
        out.append(f"<p>Compared with earlier answers: {ids}</p>")
    out.append("</section>")
    return out


def _language_html(language) -> list[str]:
    cefr = language.cefr_estimate
    out = [
        "<ul>",
        f"<li>Language: {_esc(language.language)}</li>",
        (
            f"<li>CEFR estimate: <strong>{_esc(cefr)}</strong></li>"
            if cefr
            else f"<li>{_esc(CEFR_NOT_ESTIMATED)}</li>"
        ),
    ]
    out += [f"<li>{_esc(obs)}</li>" for obs in language.observations]
    out.append("</ul>")
    if language.evidence:
        out.append("<p><strong>Evidence:</strong></p>")
        out += [
            f"<blockquote>“{_esc(ev.quote)}” {_span_html(ev)}</blockquote>"
            for ev in language.evidence
        ]
    out.append(f'<p class="disclaimer">{_esc(language.disclaimer)}</p>')
    return out

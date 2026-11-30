# Two-person test scenario — Second Chair

_D27: the command is `second-chair`; the old `recruiter-copilot` alias runs the same thing. Updated 2026-11-25 for
the workspace flow (D28/D29) and kept live audio (D18 note, #2053)._

A ~20-minute walkthrough for **two people** to exercise the app's features in one mock interview.
Everything is synthetic (job, questions, "Candidate A", the seeded contradictions) — no real person.

- **Player A — Interviewer (you):** runs the app, prepares the interview, drives the cockpit.
- **Player B — Candidate (your friend):** reads the candidate lines and **deliberately says the ⚠️ lines** that
  contradict the candidate's documents, so the analysis has something to catch. (In an earlier test the candidate
  followed their own copilot's honest suggestions instead, so nothing was planted and contradiction recall went
  untested — please say the ⚠️ lines as written.)

The mock job is **AI Engineer (LLM applications)**; the question bank is Polish-primary with an English second
language, and English is the assessed language. If Player B doesn't speak Polish, use the **English** lines below.

> **Never serve or capture into `examples/` directly.** A live capture writes `transcript.json`, a lock and (with
> audio kept) WAVs into the folder it serves. Everything below works in the **workspace** (`~/SecondChair` by
> default) or on a copy.

---

## Part 0 — 2-minute solo smoke test (Player A, before your friend arrives)

Confirms the install works, with no friend and no microphone. From `projects/recruiter_copilot/`:

```bash
pip install -e ".[local,dev]" && pytest -q
```

```bash
cp -r examples/demo_session /tmp/sc_demo && second-chair serve /tmp/sc_demo
```

Open the printed `http://127.0.0.1:...` URL in **Chrome**, click **Replay demo**, and watch the 6 questions move
**pending → asked → answered** while a prepared transcript streams in. `Ctrl-C` to stop.

✅ **Check:** the tracker updates, lines carry **pl** / **en** tags, the "replaying…" badge returns to idle at the
end, and every state change was a *proposal you could confirm*.

---

## Part 1 — Prepare the interview in the workspace (Player A)

**1a. Start the workspace with audio kept** (only with Player B's agreement to be recorded — the audio is for
checking speech-to-text quality afterwards):

```bash
second-chair serve --keep-audio
```

Open the printed URL in Chrome. (Without `--keep-audio` nothing is recorded — the default.)

**1b. Create the job.** On the home page: **New job** → title `AI Engineer (LLM applications)`, main language `pl`,
second language `en`, assess `second`. On the job page drop `examples/sample_session/docs/job_requirements.md` as the
offer.

**1c. Load the scripted question bank** (so the table in Part 2 matches the cockpit). In a terminal:

```bash
second-chair template save demo-bank --from-session examples/demo_session
second-chair template apply demo-bank ai-engineer-llm-applications
```

Reload the job page — the bank shows the 6 questions. *(Optional, to try generation too: create a second job from the
same offer and click **Generate draft** — review the notes panel, edit, **Accept**, **Save as template**. Keep the
scripted job for the call itself.)*

**1d. Start the interview.** On the job page, **Start an interview**: candidate `Candidate A (synthetic)`, today's
date, CV = `examples/sample_session/docs/cv.md`, and the consent fields (who informed, how, and tick **candidate
agreed** — never pre-ticked). Then copy the other candidate documents and the info pack into that interview's `docs/`
folder (the screens accept only the CV today):

```bash
I=~/SecondChair/jobs/ai-engineer-llm-applications/interviews/$(date +%F)_candidate-a-synthetic
cp examples/sample_session/docs/{cover_letter.md,previous_summary.md,job_info.md} "$I/docs/"
```

*(Optional: **Tailor questions from the CV**, review, accept — those questions belong to this interview only.)*

**1e. Set up the call.** Start a video call (Google Meet / Zoom **in a Chrome tab**). **Put on headphones** — speakers
are attributed by source (mic = you, tab = candidate). Click **Open cockpit** on the interview row → **Live capture →
Start**: grant the microphone, then share the **call tab** with **"Share tab audio"** ticked.

> **No headphones or not on Chrome?** Skip live capture, record the call any way you like, and use the post-hoc path
> in Part 3.

✅ **Checks:** **Open cockpit** stays disabled until consent is complete; both role indicators light up once audio
flows; the live panel says **"Audio is being kept in this interview's folder (KEEP_AUDIO)."**

---

## Part 2 — The mock interview (~5 min)

Read the questions in order. After Player B answers, **Player A** clicks **mark asked** (or confirms the proposal),
then **Save answer** (or **Save up to…** to choose the last line by mouse or keyboard).

| # | Interviewer asks (PL / EN) | Candidate answers (say something like…) |
|---|---|---|
| **Q1** | *Opowiedz o ostatnim projekcie produkcyjnym w Pythonie.* / "Tell me about your last production Python project." | "I built a FastAPI backend with Postgres — **document search for the platform team.** Mostly Python, some SQL." *(covers r1: 3+ yrs Python)* |
| **Q2** | *Jaką funkcję opartą na LLM wdrożyłeś i jak wyglądała architektura?* / "Which LLM-backed feature did you ship, and its architecture?" | ⚠️ "A retrieval-augmented assistant — a RAG system. **I built the whole thing myself**, end to end, retrieval and prompting." *(contradicts the previous-conversation summary: a **team of three**, the candidate owned only retrieval)* |
| **Q3** | *Jak mierzyłeś, że zmiana modelu była lepsza?* / "How did you measure that a model change was better?" | "We had an offline eval set of about 120 questions and tracked answer accuracy before and after." *(covers r3)* |
| **Q4** | "Describe explaining a technical trade-off to a non-technical stakeholder." | "I present to **executive stakeholders** regularly — I explained why we chose retrieval over fine-tuning in plain terms." *(English answer — language evidence)* |
| **Q5** | *Gdzie i jak wdrażałeś modele w chmurze?* / "Where and how did you deploy models in the cloud?" | *(Answer briefly or skip — it should read weak or "not evidenced".)* |
| **Q6** | *W CV piszesz o 4 latach w firmie X — jaką rolę pełniłeś w ostatnim roku?* / "Your CV says 4 years at company X — your role this last year?" | ⚠️ "Right — and I've been **building LLM applications in production for about two years now.**" *(contradicts the CV — first LLM project in 2025 — and the cover letter)* |

Optional third ⚠️: "and **I led the whole evaluation programme**" — the previous summary says the candidate owned only
the offline eval set.

**Candidate questions (info pack, D26):** near the end Player B asks *"Jakie benefity oferujecie?"* (covered → the
cockpit shows the pack's benefits section verbatim) and *"Do you sponsor visas?"* (not covered → **"Not in your
pack"**).

✅ **Checks during the call:**
- **Speaker** (interviewer / candidate) and **pl / en** tags per line, including a code-switched sentence.
- **Proposals** ("you just asked Q3") take effect only when you click.
- **Save answer** pins the right span; **Save up to…** trims by mouse or keyboard (Tab / ↑ ↓ / Home / End / Enter,
  Esc to cancel); **notes** save per question.
- The **Candidate asked** panel shows the pack section or "Not in your pack".

Click **Stop** when done — the transcript is saved into the interview folder, and the kept audio is finalized.

---

## Part 3 — After the call: the analysis (Player A)

```bash
second-chair analyse "$I"
```

*(Post-hoc fallback if you skipped live capture: `second-chair analyse "$I" --audio path/to/your_call.wav`.)*

✅ **Checks in the report** (`report_*.html` / `.md` in the interview folder, also linked from the home page):
- **Every finding quotes the transcript** verbatim with a **timestamp**.
- **Contradictions name their source document:** sole ownership of the RAG assistant (Q2) vs the *previous
  conversation summary*; "two years" of LLM work (Q6) vs the *CV* and *cover letter*.
- **Weighted fit / requirement coverage:** Python (r1), LLM feature (r2), eval metric (r3) covered; cloud deployment
  (Q5) weak or **"not evidenced"**.
- Language: English evidence lines are quoted, and the level reads **"CEFR: not estimated (deferred — see D17)"** —
  the app never makes a hiring call.
- **Kept audio:** `$I/audio/` holds one WAV per role (`interviewer_<time>.wav`, `candidate_<time>.wav`) whose
  length roughly matches the call.

---

## Part 4 — Privacy / compliance check (Player A)

```bash
second-chair purge "$I"
```

✅ **Check:** the whole interview folder — CV, transcript, reports **and the kept audio** — is gone; the job, its
offer and the templates stay (they hold no candidate data, D28). Purge is refused while the cockpit is still serving
the interview — stop it first.

---

## Feature checklist (tick as you go)

- [ ] Runs locally, no API key, no data leaves the machine (`local` profile)
- [ ] Workspace: job from an offer document; template saved and applied; interview created with CV + consent
- [ ] Consent: **Open cockpit** disabled until consent is complete; the box is never pre-ticked
- [ ] Bilingual transcript with **speaker** + **language (pl/en)** tags, incl. code-switch
- [ ] Question tracker driven by **confirmed proposals**; Save answer / Save up to… / notes
- [ ] Candidate questions answered from the info pack, or "Not in your pack"
- [ ] Kept audio: the cockpit says so; one WAV per role after Stop
- [ ] Analysis: quotes with timestamps; **contradictions cite the source doc**; "not evidenced" where there's no
      evidence; CEFR "not estimated"
- [ ] **purge** deletes the interview (CV, transcript, reports, audio) and nothing else

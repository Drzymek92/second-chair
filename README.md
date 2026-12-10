# Second Chair

**Second Chair is a disclosed, local-first copilot for the person running the interview** — the
second interviewer in the room who keeps notes, tracks questions and checks claims while you
decide. It transcribes a
bilingual call, keeps the question bank in view (asked / answered / left), pins the candidate's
answers to the questions, and after the call writes an **evidence-cited** analysis: contradictions
against the CV, cover letter and earlier conversations, weighted job-fit coverage, and, only when
the role needs it, an indicative language estimate.

![Second Chair cockpit replaying a synthetic bilingual interview: questions move from pending to
answered, and two candidate questions are answered from the info pack — one verbatim, one "Not in
your pack"](docs/demo.gif)

<sub>The demo is synthetic (no real person) and runs with no microphone: `cp -r
examples/demo_session /tmp/sc_demo && second-chair serve /tmp/sc_demo`, then click **Replay demo**.</sub>

Runs in one of two profiles behind a single setting:

| `PROFILE` | Speech-to-text | Reasoning | Needs |
|---|---|---|---|
| `local` | faster-whisper on your GPU (or CPU) | Ollama | no keys, no data leaves the machine |
| `api` | any OpenAI-compatible transcription endpoint | OpenAI-compatible or Anthropic | an API key; the egress is shown on screen and in the report |

`PROFILE` is the short form of the **run mode** (D31): *Local only* (the default), *Cloud only*,
or *Mix*, where each feature (prep, the Polish wording review, analysis, the answer matcher, live
and recording transcription) runs on this machine or in the cloud on its own — see
[Settings](#settings).

Design principles, in order: **local by default · consent-gated recording · decision support, never
decision making · every finding quotes its evidence.**

> **Name (D27):** formerly **recruiter-copilot**, this repository was renamed to `second-chair`.
> The command is now `second-chair`; `recruiter-copilot` still works as an alias for every command
> below, and the Python package is still imported as `recruiter_copilot`. Links to the old
> repository name redirect.

> Status: **early preview (v0.0.1).** Built and working: the post-hoc pipeline (a recording becomes
> a bilingual, speaker-tagged transcript with question proposals), the live cockpit with in-browser
> capture, the evidence-cited post-call analysis, the workspace (jobs, interviews, candidates,
> templates) with interview prep (Polish or English interface, a Polish wording review), a
> Settings page with per-feature run modes and API keys, opt-in audio keeping, and Docker compose
> on CPU. The GPU compose file builds but is **untested on a GPU**. Design reasoning:
> `design/DECISIONS.md`.

## Install (from a clone)

Needs **Python 3.11+** and **Chrome** (live capture uses the browser's mic + tab-audio sharing).

```bash
# Linux / macOS
git clone https://github.com/Drzymek92/second-chair.git
cd second-chair
python -m venv .venv
source .venv/bin/activate
pip install -e ".[local]"            # GPU/CPU-local profile (add ,dev for pytest)
cp config/.env.example config/.env   # then edit if needed
```

```powershell
# Windows (PowerShell)
git clone https://github.com/Drzymek92/second-chair.git
cd second-chair
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[local]"
copy config\.env.example config\.env
```

**`PROFILE=local` (recommended with an NVIDIA GPU):** install [Ollama](https://ollama.com) and
build the analyser model once: `ollama pull qwen3:14b && ollama create qwen3-16k:14b -f
docker/ollama/qwen3-16k.Modelfile` (the default `qwen3-16k:14b` is `qwen3:14b` with a 16384-token
window baked in, ~11 GB loaded — see "Models" under Docker below; `OLLAMA_MODEL=llama3.1:8b` is the
measured lighter fallback). No key, nothing leaves the machine. On Windows the GPU
speech-to-text also needs the CUDA 12 cuBLAS + cuDNN 9 runtime DLLs on `PATH` (see the
faster-whisper README); without them set `STT_DEVICE=cpu` and `STT_MODEL=small`.

**`PROFILE=api`:** `pip install -e ".[api]"`, then in `config/.env` set `PROFILE=api` and
`OPENAI_API_KEY` (+ `OPENAI_CHAT_MODEL`, `OPENAI_STT_MODEL`, e.g. `gpt-4o-mini` / `whisper-1`).
Transcription needs an **OpenAI-compatible** key; an Anthropic key alone covers only the analysis.
Prefer exporting the key in your shell over writing it to disk.

Two-person walkthrough with planted contradictions: [`examples/TEST_SCENARIO_two_person.md`](examples/TEST_SCENARIO_two_person.md).

## Install with pipx (recommended)

[pipx](https://pipx.pypa.io) installs the app into its own virtual environment and puts both
commands (`second-chair`, and the alias `recruiter-copilot`) on your `PATH`. From a clone of this
repository:

```bash
# Linux / macOS
pipx install ".[local]"           # GPU/CPU-local profile (faster-whisper + Ollama)
pipx install ".[api]"             # or: API-only profile (no speech model on this machine)
second-chair --version
second-chair info examples/sample_session
```

```powershell
# Windows (PowerShell; install pipx first: py -m pip install --user pipx; py -m pipx ensurepath)
pipx install ".\[local]"
second-chair --version
```

Run the commands from the folder that should hold your `sessions/` and `config/.env` — both are
looked up relative to where you start them (or set `SESSIONS_DIR`). Measured on Linux (Ubuntu
24.04, Python 3.12, pip cache disabled): `pipx install ".[local]"` took **32 s** and the cockpit
was serving **under a second** after that — well inside a five-minute fresh install. The speech
model itself downloads on the first live or `analyse` run, not at install time. The Windows lines
follow pipx's documented usage and have not been run on Windows yet.

## Run with Docker compose (app + a bundled Ollama)

`compose.yaml` runs two containers: the app (the workspace home, `second-chair serve`) and its own
Ollama, which is **not published to the host** — it is reachable only on the compose network, so
an Ollama you already run on the host (port 11434) is left alone. CPU is the default.

```bash
mkdir -p workspace                                  # your jobs, interviews and reports (host folder)
docker compose up -d --build                        # build the image, start both containers
docker compose exec ollama ollama pull qwen3:14b    # the analyser's base model, once — kept in a volume
docker compose exec ollama ollama create qwen3-16k:14b -f /modelfiles/qwen3-16k.Modelfile  # the analyser (D23)
# open http://127.0.0.1:8765/  → workspace home; "Open cockpit" opens http://127.0.0.1:8766/ …
docker compose exec app second-chair analyse /workspace/<path-to-interview> --audio /workspace/call.wav
docker compose down                                 # clean stop (see below)
```

- **Where your data lives.** Jobs, interviews, live sessions and reports are written to the host
  folder `./workspace` (bind-mounted at `/workspace`; `SECOND_CHAIR_HOST_WORKSPACE=/some/dir` picks
  another). It must exist before `up` and be writable by UID 1000, the image's non-root user
  (build with `--build-arg APP_UID=$(id -u) --build-arg APP_GID=$(id -g)` for another UID).
  Because the files are on the host, `second-chair purge` (or deleting the folder) really deletes
  them (D18). Ollama models and the speech-model cache are named volumes (`ollama-models`,
  `whisper-cache`); `docker compose down` keeps them, `down -v` deletes them.
- **Models.** `OLLAMA_MODEL` picks the analyser (default `qwen3-16k:14b`: `qwen3:14b` with a
  16384-token window baked in, ~11 GB loaded). Ollama's OpenAI endpoint ignores a per-request
  window, and stock `qwen3:14b` loads at 4096 tokens — too small for a real call's analysis
  prompts — so the model is BUILT once from the repo's `docker/ollama/qwen3-16k.Modelfile`
  (`FROM qwen3:14b` + `PARAMETER num_ctx 16384`), as above; compose mounts `docker/ollama/`
  read-only at `/modelfiles` in the Ollama container. Without Docker:
  `ollama pull qwen3:14b && ollama create qwen3-16k:14b -f docker/ollama/qwen3-16k.Modelfile`.
  When the configured model is missing, `second-chair info` and `analyse` print the one line that
  builds (or pulls) it. On a small CPU box, `OLLAMA_MODEL=llama3.1:8b` is the measured lighter fallback.
  `llama3.2:3b` (~2 GB) is enough to check the plumbing but finds nothing useful (recall 0). The
  CPU file decodes speech with Whisper `small` (`STT_MODEL` changes it); it downloads on the first
  `analyse` or live capture.
- **Loopback only (D14).** Every port is published on the host's **127.0.0.1 only**: `8765` for
  the workspace home and `8766-8775` for the cockpits it opens (the same numbers inside and out,
  set by `COCKPIT_PORT_FIRST` / `COCKPIT_PORT_COUNT`). Nothing is reachable from your LAN. Inside
  the container the app binds `0.0.0.0`. It may do that only because the image sets
  `SECOND_CHAIR_IN_CONTAINER=1`. Without that flag (any `serve` outside the image), every
  non-loopback host is still refused, and even with the flag a LAN address is refused.
  `tests/test_compose.py` checks that every published port starts with `127.0.0.1:` and that
  Ollama publishes none.
- **Stopping.** `docker compose down` (or `stop`) sends one SIGTERM. The workspace app stops each
  open cockpit the clean way (transcript saved, `.serve.lock` removed) and exits 0. Compose
  allows `stop_grace_period: 30s`, more than serve's 5 s + 4 s bound (see the stop timeouts under
  "Server host").
- **The bundled Ollama (CPU).** `--build` builds it too, from `docker/ollama-cpu/Dockerfile`: the
  official Ollama release archive for Linux, sha256-checked, with the GPU runtimes left out. It is
  **274 MB** instead of the 9.4 GB official `ollama/ollama` image. It runs the same `ollama`
  binary, so the analysis report came out identical on the test recording.
- **The build warning** `Docker Compose is configured to build using Bake, but buildx isn't
  installed` is harmless. Compose 2.40 hands builds to `docker buildx bake` by default. Some
  distro packages (Ubuntu's `docker.io` + `docker-compose-v2`) ship without the buildx plugin, so
  Compose falls back to its built-in BuildKit builder and builds the same images. To silence it,
  install buildx (`sudo apt install docker-buildx` on Ubuntu). `COMPOSE_BAKE=false` does not
  help: Compose 2.40 then prints a different warning, that its built-in builder will be removed in
  the next release. So a later Compose will need buildx to build at all.

**GPU.** `compose.gpu.yaml` builds the image's `gpu` target (adds cuBLAS 12 + cuDNN 9 for
faster-whisper on CUDA), sets `STT_DEVICE=cuda` with `large-v3-turbo`, and reserves the NVIDIA GPU
for both containers. It needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) on
the host:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
docker compose exec app second-chair info           # should list a CUDA device for STT
docker compose -f compose.yaml -f compose.gpu.yaml down
```

The GPU file runs the official `ollama/ollama` image for Ollama (9.4 GB, it carries the CUDA
runtimes) instead of the CPU build.

**Pinned images.** Every build input is pinned. The Python base and the Dockerfile frontend are
pinned by digest. The CPU Ollama is pinned by its release archive's sha256, so the build fails if
the download does not match. The GPU Ollama image is pinned by digest. `tests/test_compose.py`
checks all of this, and checks that both Ollama paths run the same version. To bump a digest,
pull the tag and read its digest:
`docker pull python:3.12-slim-bookworm && docker inspect --format '{{index .RepoDigests 0}}' python:3.12-slim-bookworm`.
Then put `tag@sha256:<digest>` into `ARG PYTHON_IMAGE` in `Dockerfile` and `ARG BASE` in
`docker/ollama-cpu/Dockerfile`. For `ollama/ollama:<version>` in `compose.gpu.yaml`, do the same.
To bump Ollama, change `OLLAMA_VERSION` and `OLLAMA_SHA256` in `docker/ollama-cpu/Dockerfile`
together. Take the sha256 from the `ollama-linux-amd64.tar.zst` line of that release's
`sha256sum.txt`. For the `# syntax=` frontend, take the `docker/dockerfile:1@sha256:…` digest
from the build log.

Measured on Linux (Ubuntu 24.04, Docker 29.1, Ryzen 7 9700X, CPU file, 2026-11-24): a cold build
of both images took **100 s**. That covers the app (919 MB) and the CPU Ollama (274 MB,
including the 1.4 GB release download). The first `up --wait` took 36 s and later ones about
13 s, both containers healthy. Ollama is ready 0.3 s after its container starts. Opening a
cockpit from the workspace page took 0.7 s. `analyse` of the 106 s fixture recording took
**68 s** with `llama3.2:3b` and a warm speech-model cache. The CPU decode took 18 s (rtf 0.18).
The model ran at about 24 tokens/s. The first `analyse` also downloads Whisper `small` (486 MB).
`stop` took 1.3 s, exit 0, no lock left. The GPU image builds (4.0 GB) but has **not been run on
a GPU yet**. The test machine has no NVIDIA Container Toolkit.

## Install (dev)

```bash
pip install -e ".[local,dev]"     # GPU/CPU-local profile
pip install -e ".[api,dev]"       # API-only profile
pytest
```

## Try it now, with no interview and no API key

The repo ships a synthetic bilingual mock interview: Polish with an English code-switch, two
speakers on two channels, and answers that deliberately contradict the sample CV. Nothing about it
is a real person.

```bash
second-chair analyse examples/sample_session --audio tests/fixtures/mock_interview.wav
```

On an RTX 5060 Ti that transcribes 105 seconds of audio in about 6 seconds and prints a
speaker-tagged transcript plus a proposal for each of the six bank questions it heard being asked.
Every proposal waits for your click — the app never marks a question asked by itself.

## How it will work

1. **Before the call** — load a session bundle (`examples/sample_session/` shows the shape): job
   requirements, question bank in both languages, CV / cover letter / previous-conversation summary,
   primary + secondary language, and the consent record.
2. **During the call** — the browser captures your mic and the call tab's audio and streams it to a
   local server (`127.0.0.1` only). You see the transcript with speaker and language tags, the
   question tracker, and proposals like "you just asked Q3" that you confirm with one click.
   "Save answer" pins the transcript span to the question — from its asked-mark to the next
   question's asked-mark (or to now while it is the latest one); "Save up to…" lets you pick the
   answer's last line in the transcript by mouse or keyboard instead. A late click does not cut
   the answer short: the window starts at the interviewer line the matcher matches to the question,
   searched back up to `ANSWER_ANCHOR_LOOKBACK_SECONDS` (default 120) from the click — no matched
   line, the click itself.
   When the *candidate* asks a question — about benefits, salary, remote work — and the bundle
   has an info pack (`docs/job_info.md`, D26), the cockpit shows the matching `##` section of your
   pack word for word, or "Not in your pack". Nothing is generated and nothing changes until you
   speak; text above the first `##` is ignored, and without the file the panel does not appear. The
   pack is never used as evidence: it stays out of the analysis and the report. The match threshold
   (`INFO_PACK_MIN_CONFIDENCE`, default 0.36) was measured with `python scripts/bench_info_pack.py`.
   `examples/sample_session/docs/job_info.md` shows the shape.
3. **After the call** — Stop saves the live transcript to `<session>/transcript.json` (inside the
   bundle, so `purge` removes it) and `second-chair analyse <session>` — no `--audio` —
   produces the report from it: per question a summary, verbatim quotes with
   timestamps, contradictions naming the source document, a score with confidence, or "not
   evidenced". Requirement coverage rolls up into a fit summary. You edit before export.
   `--derive-unsaved` (`DERIVE_UNSAVED_SPANS`) also reads an asked question you never saved from
   the window a save would have pinned; a question you never marked asked also gets one when
   its matched interviewer line scores at least `--unmarked-span-min-confidence` /
   `UNMARKED_SPAN_MIN_CONFIDENCE` (default `0.85`, never below `MATCHER_MIN_CONFIDENCE`), as if you
   had clicked it there — only in a session with asked-marks. `off` turns that back off (only
   marked questions get a window).

## Moving around the workspace

One top bar on every workspace page: **Jobs & interview packages** (`/`), **Interviews** (`/interviews` —
every interview across jobs, newest first, with its state: prepared / consent recorded / captured /
analysed), **Candidates & reports** (`/candidates` — each candidate's interviews and reports across
jobs, grouped by name), **Templates** (`/templates`) and **Settings**. The job page shows breadcrumbs
(Workspace › Job › Interview); a cockpit opened from the workspace links back to its job and the
workspace (one started by hand with `second-chair serve <folder>` shows no link).

- **Rename.** **Rename…** on an interview row (the job page under "More", the Interviews page, or
  the workspace home) changes the candidate's name and the interview folder (date kept). It is
  refused while a cockpit has the interview open or when the new folder name is taken, and the
  consent record is left exactly as it was recorded. From the command line:
  `second-chair interview rename <job-slug> <interview-folder-name> --candidate "New Name"` (the
  same function, the same refusals).
- **One home per workspace folder.** The running home leaves a run file,
  `.second-chair-home.json` (0600), in the workspace folder. `second-chair serve` (no folder) on a
  workspace whose run file names a live home refuses with one line naming its URL — open that
  instead of starting a second server; a stale run file (the process is gone) still starts. A
  shortcut or script of your own can read the same file to reopen the running home. The
  Interviews page lists the cockpits the home opened with **Open** / **Stop** (Stop frees their
  GPU memory).
- **Housekeeping.** The Interviews page lists abandoned interviews (under 5 transcript lines, no
  report, no kept audio, no running cockpit, at least a day old), each with **Delete…** — a
  confirm, then the same purge as `second-chair purge`; nothing is deleted on its own. The two
  numbers are `ABANDONED_MAX_LINES` (default 5) and `ABANDONED_AFTER_DAYS` (default 1) in the
  environment or `config/.env`.
- **Consent.** The start-interview form's "Who informed the candidate" starts with the
  interviewer name from Settings; you can change it before the consent is recorded.
- **Question-type mix.** Question drafting on the job page takes a mix of question types
  (experience, technical, knowledge, behavioural). From the command line: `second-chair job generate <job-slug>
  --kind-ratio experience=40,technical=25,knowledge=20,behavioural=15` (whole percents adding up
  to 100, the web form's rule; a bad value is refused before any model call).

## Interview prep and languages

- **Interface language.** The pages (workspace home, job page, cockpit) speak **English or
  Polish**. Pick it in **Display settings**; the first default is your browser's language and the
  choice is stored with your other display preferences in the browser. Server messages shown on a
  page come in the same language. Reports keep the session's report language, and the CLI stays
  English.
- **Session languages.** A job's primary and secondary language are picked from one dropdown list
  of languages that both the speech-to-text and the analyser handle well (Polish, English, German,
  Czech, Slovak, Ukrainian, Romanian, Hungarian, Spanish, French, Italian, Portuguese, Dutch).
  Each question can carry an **ask-in language**, set in the prep editor: the cockpit shows that
  wording first.
- **Info pack per job.** A job can hold its own info pack (`jobs/<job>/job_info.md`: company and
  role answers, never candidate data). Each new interview gets a copy in `docs/job_info.md`, and
  you can refresh it from the job. An interview can also take the candidate's cover letter and a
  previous-conversation summary next to the CV.
- **Prep in the cloud.** Interview prep (drafting requirements, questions and a plan from the
  offer) can run in the cloud while live speech-to-text and the analysis stay on this machine:
  the *Mix* run mode with prep's row set to cloud (see [Settings](#settings)); the older
  `PREP_PROFILE=api` / `--prep-profile api` means the same. On a cloud prep run the job documents
  go to the provider, but the **CV is sent only when you tick "Send the candidate's CV to …"** for
  that run on the job page (or pass `--send-candidate-docs`); otherwise CV-based questions are
  drafted on the local model. Prep's cloud model is its row's model, else `PREP_CHAT_MODEL`.
- **`PREP_THINKING`.** Local prep drafts with the model's thinking on (default). `PREP_THINKING=off`
  (or `--no-prep-thinking`) is an opt-in speed setting: drafts come back faster, but more closed
  questions slip in, so check them.
- **Opt-in live speech-to-text settings.** All off by default; at the defaults the decode is
  unchanged. They help with short segments in a bilingual call: `STT_CONTEXT_PROMPT=1` primes a
  short segment with the tail of the same speaker's previous line; `STT_MODEL_INTERVIEWER` /
  `STT_MODEL_CANDIDATE` load a different model per role; `STT_LANGUAGE_UNSURE_MODE=sticky|rescore`
  handles a short or unsure language vote; `SEGMENT_MERGE_SHORT_SECONDS` holds a very short
  segment to join the same speaker's next one (adds up to `SEGMENT_MERGE_MAX_WAIT_SECONDS` of
  latency). Each has a matching `second-chair serve --stt-…` / `--segment-merge-…` flag; see
  `config/.env.example`. `scripts/eval_live_stt.py` measures live transcript quality against kept
  audio and writes numbers only.

## Settings

The workspace home and every job page link to **Settings** (`/settings`, D30). It holds:

- **API keys** (Anthropic, OpenAI) — only needed for the features you set to run in the cloud.
  A key you type there is kept **in the workspace's memory only** and is gone when it stops.
  Tick **Remember on this machine** to save it in `~/.config/second-chair/keys.json` (folder
  0700, file 0600, readable by you only); **Forget** removes it from memory and from disk. A key
  in the environment (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, or `config/.env`) always wins: the
  page then says "set by the environment" and cannot change it. The page and its API never show
  a key back — only whether one is set and where it is kept. Cockpits opened from the workspace
  get the key through their environment, never their command line. Adding a key **switches
  nothing** and sends nothing: *Local only* stays the default and works without any key. The
  base URL stays in the environment / `config/.env` only.
- **Interviewer name** (pre-fills "Who informed the candidate" in the consent record), **default
  session languages** (the New job form starts with them) and **Keep audio** (the `KEEP_AUDIO`
  default for cockpits opened from the workspace). They are saved in
  `~/.config/second-chair/settings.json` and sit between the environment and `config/.env`:
  command line > environment > Settings page > `config/.env` > defaults. A value set on the
  command line or in the environment is shown as such and locked.
- **Interface language** — the same choice as the Display menu (kept in your browser).
- **Polish questions** — how drafted Polish questions address the candidate: **formal**
  (the default: Pan / Pani, "Proszę opowiedzieć…") or **informal** (ty, "Opowiedz…"); both
  prefer gender-neutral phrasing ("udało się", "trzeba było") and never write slash forms such as
  "opisał/a". **Review the Polish wording** (on by default): after a valid draft one more model
  call rewrites only the Polish wording (register, gender-neutral forms, terms) and keeps every
  question's id and type; a reply that changes them is not used, the draft keeps its own wording
  and the editor says so. It runs on the "Polish wording review" row below (default: prep's own
  model on this machine); CV questions reach a cloud row only with the per-run candidate-documents
  tick, otherwise they are reviewed on this machine. A short, editable term list
  (`src/recruiter_copilot/pl_terms.json`, e.g. ticket → zgłoszenie) goes into the prompts, and any
  hit left in a Polish wording is a draft note — the text is never rewritten in code. Command line
  / environment (shown locked): `--pl-register formal|informal` / `PREP_PL_REGISTER`,
  `PREP_PL_REVIEW=on|off`; `PREP_PL_REVIEW_THINKING=on|off` / `--no-pl-review-thinking` (default
  on) runs the local review call without the model's thinking while the draft keeps it.
- **How it runs** (D31) — the run mode and one table, one row per feature (interview prep, the
  Polish wording review, post-call analysis, the llm/hybrid answer matcher, live transcription,
  recording transcription):
  - **Local only** (the default): every row runs on this machine; the cloud choices are off.
  - **Cloud only**: every row runs on the cloud provider.
  - **Mix**: you choose each row's place (this machine / cloud) and its model.
  - Models: local chat models are read from your Ollama (`/api/tags` + `/api/show`: size and the
    baked context window); local transcription offers the faster-whisper sizes; cloud models come
    from a configured list per provider (`anthropic:<model>` / `openai:<model>`) plus "Other
    model…" — no request is made to a provider to list them. The page warns when a local model
    will not fit the free GPU memory (or the free memory is unknown), when the analysis model reads
    fewer than 16384 tokens, and when prep, the Polish review or the matcher would load a second
    large model next to the analysis one.
  - A cloud row needs a usable key: a chat row an Anthropic or OpenAI key; a transcription row an
    OpenAI-compatible key (Anthropic has no transcription endpoint — the page says so when only an
    Anthropic key is set). Without one the save is refused with the reason; nothing is ever moved
    to this machine or the cloud silently.
  - The page's warning line names exactly which features run in the cloud; with live
    transcription in the cloud the cockpit shows a persistent "audio leaves this machine" banner.
    Every report and every draft records each feature's place, provider and model.
  - Candidate documents (CV, cover letter, previous summary) reach a cloud feature only with the
    per-run tick: the job page's tick for prep; for a cloud analysis the cockpit's tick on the
    `analyse` command, or `second-chair analyse <bundle> --send-candidate-docs`. Without it the
    analysis reads the transcript only and the report says the documents were not sent.
  - The same from the command line / environment (shown locked on the page):
    `--mode local|mix|cloud` / `SECOND_CHAIR_MODE`; `--feature-backend analysis=cloud` /
    `SECOND_CHAIR_BACKEND_ANALYSIS=cloud`; `--feature-model analysis.cloud=openai:gpt-4o` /
    `SECOND_CHAIR_CLOUD_MODEL_ANALYSIS=…` / `SECOND_CHAIR_LOCAL_MODEL_<FEATURE>=…`. `PROFILE=api`
    still means Cloud only, and `PROFILE=local` + `PREP_PROFILE=api` means Mix with prep (and its
    Polish review) in the cloud. Saved in `settings.json` (schema 2; a schema-1 file is read as is).

`SECOND_CHAIR_CONFIG_DIR` (process environment only) moves that folder; it must not be inside
the workspace. Saving from another site is refused: a change must come from the Settings page
itself (same origin, D14).

## Server host (loopback only, D14)

The cockpit binds loopback only. Set the bind host with **`RECRUITER_COPILOT_HOST`** (default
`127.0.0.1`); a non-loopback value there is **refused** at settings load — the deliberate bind is
still blocked. Bare **`HOST`** is consulted only as a fallback, and only when it parses as an
address (an IP literal or `localhost`): any other `HOST` value is **ignored** with one INFO line.
That is why `second-chair serve` starts inside a conda environment whose compiler activation
exports `HOST=x86_64-conda-linux-gnu` — the build triple is ignored, not read as a bind address.
Precedence is unchanged: CLI flag > env > `config/.env` > default — the CLI flag is
`second-chair serve --host <addr>`, which overrides `RECRUITER_COPILOT_HOST` and is refused
the same way for a non-loopback value (D14, no bypass).

The port works the same way: **`PORT`** in the env or `config/.env` (default `8765`), overridden by
`second-chair serve --port <n>` at highest precedence (range-checked 1-65535 like `PORT`) —
e.g. `second-chair serve sessions/demo --port 9001` when 8765 is taken.

One session folder is served by one process at a time: `serve` writes a `.serve.lock` (its PID)
into the session folder and removes it on shutdown (one Ctrl-C or SIGTERM, e.g. `docker stop`,
also with a cockpit tab still open — at most ~5 s for in-flight requests to drain, plus up to 4 s
to decode a live capture's backlog), so a second `serve` on the same folder — on
any port — refuses to start with a message naming the holder; a lock left by a crashed process
(dead PID) is taken over with a warning, and `purge` deletes it with the rest of the folder.

**Stop timeouts for a supervisor (Docker, compose, systemd).** One SIGTERM is a clean stop:
`serve` lets in-flight requests drain for at most `GRACEFUL_SHUTDOWN_S` = **5 s**, removes
`.serve.lock`, and exits 0. If a live capture is streaming (`/audio` open mid-speech), the open
segment is flushed and the STT backlog is decoded for at most `LIVE_DRAIN_TIMEOUT_S` = **4 s**
before `transcript.json` is written, so speech already captured is saved. Segments still not
decoded by then are left out with one WARNING (`shutdown: N live segment(s) not decoded within
4.0 s …`); a decode (or model load) still running then is abandoned, not waited for — the
transcript is already saved and the lock removed before the process exits (one WARNING:
`shutdown: abandoning N in-flight STT call(s) …`). A SIGKILL skips all of that and **leaks the lock**. What the next
`serve` on that folder then does is decided by `session_lock.py`: the leftover lock is taken over
(one WARNING) when it was written on this same hostname and its PID is no longer running, when
its PID is the new `serve`'s own PID but that process never took the lock (a restarted container
where `serve` gets the same PID back, often PID 1), or when the file is unreadable. Otherwise the
new `serve` refuses to start, naming the recorded PID, host and start time, and the path to
delete. The container case that still ends up refused is a new container with a different
hostname (its lock is another host's, so liveness cannot be checked): delete `.serve.lock` by hand. To
avoid the SIGKILL in the first place, give the supervisor a stop timeout above 5 s + 4 s:
`docker stop -t`, compose `stop_grace_period`, systemd `TimeoutStopSec`. Docker's default of
10 s already qualifies, so don't lower it — however slow the STT model, an in-flight decode no
longer adds to that bound.

## Live capture — browser support (G4)

The cockpit captures audio **in the browser** (D13): your microphone via `getUserMedia` and the
call tab via `getDisplayMedia` with audio, resampled to 16 kHz in an `AudioWorklet` and streamed to
the local server over `ws://127.0.0.1/audio` — one socket per role, nothing leaves the machine.
That makes the app installable without PortAudio/PipeWire, at the price of depending on what each
browser lets a page capture:

| Browser (desktop) | Mic (`getUserMedia`) | Call-tab audio (`getDisplayMedia` audio) | Live verdict |
|---|---|---|---|
| **Chrome / Chromium** | yes | **yes** — share a *tab* and tick **"Share tab audio"**. Whole-screen audio only on Windows/ChromeOS | **supported** (the developed-on path; the author's real bilingual call on Linux is the acceptance test) |
| **Edge** (Chromium) | yes | same as Chrome | supported (vendor docs; not verified here) |
| **Firefox** | yes | **no** — tab/system audio is not offered by its screen-share picker | mic only: the candidate side is missing, use post-hoc |
| **Safari** | yes | **no** audio through `getDisplayMedia` | not supported live, use post-hoc |
| Mobile browsers | partial | `getDisplayMedia` unavailable | not supported |

The support facts come from vendor documentation and are unverified in this project until the
real call runs (Chrome on Linux first); the matrix is re-checked as other seats try it. Two more constraints:

- **Wear headphones (G5).** Speakers are attributed by *source*: the mic socket is you, the tab
  socket is the candidate. On loudspeakers the mic also hears the candidate and speaker tags degrade.
- `AudioWorklet` needs Chrome 66+, Firefox 76+, Safari 14.1+; older browsers fall back to a
  `ScriptProcessorNode` resampler automatically (deprecated but functional).

**Post-hoc upload stays the universal path**: record the call with anything you like and run
`second-chair analyse <session> --audio call.wav` — the same segmenter, STT and analyser, on
every OS and browser.

## Privacy & compliance

Audio is discarded after transcription unless you keep it. `second-chair purge <session>`
deletes a candidate's data.

To keep a live call's audio (SI3/D18), start the cockpit with `second-chair serve <interview> --keep-audio`
or set `KEEP_AUDIO=1` (the flag wins; the workspace home passes its value to every cockpit it opens).
Each role is then saved as it arrives to `<interview>/audio/<role>_<start-UTC>.wav` (16 kHz mono
16-bit; a second capture adds new files), the cockpit shows "Audio is being kept in this interview's
folder", and `purge` removes the folder with the rest. Off by default. Disk: ~32 KB/s per role, about
115 MB per role per hour. Recording cannot start before the consent record is filled. The tool
never ranks or rejects; it is built as human-in-the-loop support with the EU AI Act's treatment of
recruitment AI in mind.

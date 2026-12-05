# LocalDeploy roadmap (2026-12-03)

The goal: someone installs LocalDeploy and never needs another tool to find, get, run, compare and connect a local model, whatever engine runs it.

Each work package names its owner. **Opus** does the UI rewrite, the videos and the website. **Sonnet** does everything else. Every package ends with a "done when" that is checked on a real machine, not only in tests.

## Where things stand

Built and verified on the RTX 5090, and part of `main` since PR #112 (see [HUB.md](HUB.md)):

- **Engines and models.**
  - Five engines behind one plug-in interface: Ollama, llama.cpp (official build, checksum-verified), Strata, Afterimage (WSL), vLLM (WSL).
  - Names (`local/coder`, `local/fast`, `local/embed`, `local/rerank`, `local/vision`, `local/exact`) served on `/v1/chat/completions`, `/v1/messages`, `/v1/embeddings` and `/v1/rerank`, loaded on the first request.
- **Running models.**
  - A scheduler that runs several models side by side and evicts the least recently used one.
  - Idle unload, and vLLM sleep and wake.
  - Exclusive Strata.
  - Groups.
  - Measured footprints.
- **Library and online search.**
  - A library across Ollama, Strata, the Hugging Face cache, GGUF folders and the WSL stores.
  - Hugging Face GGUF search with per-quant fit badges and verified downloads.
- **Tools.** Doctor, setup wizard, tuning, quality check, client set-up (Kilo, OpenCode, a Claude Code launcher) and Ollama settings.

## Status of the Sonnet packages (2026-12-03, merged into `main` with PR #112)

All five Sonnet packages are done. What is left needs the new UI (Opus, W2) or hardware this project does not have.

| Package | Done and checked | Left |
| --- | --- | --- |
| W1 Discover | Catalog sources: Hugging Face, the Ollama library, LM Studio's picks (its `lmstudio-community` GGUF builds; its old JSON catalog stopped changing in 2024), Strata, llmfit and a curated list. Recommender, Get & run, a download queue that survives restarts, pick-best. Get & run checked live for an Ollama tag, a Hugging Face GGUF, a Strata catalog entry and a safetensors repo on vLLM | The pages are Opus's (W2) |
| W4 Engines | Ollama-compatible API (the real `ollama` CLI works against it); `localdeploy status / recommend / pick / get / run / ...`; your own OpenAI-compatible servers as the `external` engine (LM Studio, Docker Model Runner, TabbyAPI and others are found on their ports; LM Studio, vLLM and Docker profiles appear there too); one scheduler for every server LocalDeploy starts, with request leases; `stop.ps1` stops only what LocalDeploy started; crash restarts, log viewer, plain failure reasons. Continue checked for real (extension 2.0.0 and its CLI): this found and fixed invalid YAML on a fresh install. ik_llama.cpp measured both ways: slower when the model fits the GPU, 1.5–1.7× faster at reading prompts with MoE experts in RAM (HUB.md). ExLlamaV3/TabbyAPI: installed (ExLlamaV3 1.6.9 with CUDA 12.8 wheels for Windows, so the RTX 5090 is supported) with Qwen3.8 27B at 4.0 bpw ready next to its GGUF; it already works through the `external` engine. The speed comparison waits for a free GPU. MLX measured on GitHub's virtual M1 (3 cores, 7 GB): it generated 67–75 tok/s on Qwen3 0.6B and 14–18 on Qwen3 4B where llama.cpp's Metal build managed 3.8 and 1.7 (prompts: 170–339 and 81–106 against 80 and 19). The virtual GPU exaggerates the gap, so adding MLX as a Mac engine should be decided on a real Mac | The TabbyAPI speed comparison (needs the GPU for a few minutes); an MLX engine, if a real Mac confirms the result |
| W5 Measure | Quick check (speed on every engine, five graded questions; embed and rerank throughput), N-way compare, results stored and used by the recommender | The model-card display is Opus's (W2) |
| W6 Cleanup | One client writer, one job runner, one request forwarder, one llama.cpp lifecycle (main's managed profiles run on the hub scheduler), one llama-server lookup, one tool-calling path (`/v1/messages` on main's chat route), exact fit estimates from the model file; every profile is a deployment; docs rewritten, API.md and RECOMMENDED_MODELS.md generated, a doc checker in the tests | Main's `/registry/recommend` and `/registry/search-models` still sit next to `/hub/recommend` and `/hub/discover`, because the current UI calls them; they go when the React UI (W2) uses `/hub/*` |
| W7 Release | CI: pytest on Linux (3.11–3.13) and Windows, the launcher contract, docs and egress checks, Docker, the wheel, `start.ps1`/`stop.ps1` on a fresh Windows runner and on one without Python (it says what to install), and the end-to-end clean install (install llama.cpp, Get & run a 135M model, chat through the OpenAI and Ollama APIs) on `ubuntu:24.04` with the CPU build, on `ubuntu:24.04` with the Vulkan build on Mesa's software Vulkan, and on macOS with the Metal build. Offline mode covers every hub download. Packaging: `pip install localdeploy` and main's experimental desktop builds (decision 6) | Vulkan on a real AMD or Intel GPU and Metal on a real Mac, when someone has one |

## Status of the Opus packages (2026-12-04)

| Package | Done and checked | Left |
| --- | --- | --- |
| W0 Website videos | The card loops play with reduced motion on, pause off screen, and have a remembered pause button; checked in Chromium with reduced motion (oney-erge.github.io PR #51) | Merging the site PR |
| W2 React UI | Every page in the table below, built from `ui/` and committed in `localdeploy/web/`; the old UI is gone. `tests/test_ui_playwright.py` covers each page's flows against the real gateway with no console errors, and regenerates the screenshots. ModelScope, URL import and CPU/GPU placement moved over from the old UI | |
| W3 Launch | Recorded on the RTX 5090 with real models (`scripts/journey.py --story demo --record`), cut with Remotion: a 41 s Product Hunt video, a 59 s tour, the website card loop (399 KB) and poster, the README animation (0.86 MB), seven gallery images, a thumbnail and a social preview. README rewritten. Website: oney-erge.github.io PR #53 | Upload the Product Hunt video to YouTube; the 0.8.0 release to PyPI (owner); merging the PRs |
| W8 New-user testing | `scripts/journey.py` and the New-user journey workflow on five install paths, plus the RTX 5090 (passes there end to end). Over twenty problems found and fixed; see CHANGELOG | Green on every CI path |

Found by the clean-machine tests and CI, and fixed: `start.sh` was not executable in git; a fresh install named a default model that was not installed; with no GPU the recommender suggested a dense 27B for chat; a missing system library (`libgomp1`) was reported as a missing model file; on a Mac every model was refused for lack of VRAM (unified memory) and a 6 GB RAM reserve left a 7 GB machine nothing; Windows served the UI's JavaScript with the registry's MIME type; a GitHub rate limit crashed the llama.cpp installer; main's `start.sh` could not start on a Mac (bash 3.2); `OFFLINE=true` still let the llama.cpp installer reach GitHub; installing another build of an installed llama.cpp release changed nothing.

What a user could not do before W1–W7:

| Question | Before |
| --- | --- |
| Browse every marketplace from the UI? | Hugging Face GGUF only. The Ollama library has no browser (you type a name). The Strata catalog lives in a separate card. There is no search for safetensors (vLLM, Afterimage). |
| Get and run a model in one click? | No. Download, then dialogs, then start. |
| Get a list of models worth trying on my hardware? | Only for models already installed (wizard, Auto-pick). Nothing recommends models to download. |
| "Pick the best model for me"? | Only among installed models. |
| Chat with a model in LocalDeploy? | Only the old text chat. No streaming playground with tools, images or side-by-side comparison. |
| Is the UI good? | Six tabs of server-rendered tables in plain JavaScript (`app.js` alone is 3,500 lines). Works, but it is not a product. |

## Architecture (built vs planned)

```
             Kilo · OpenCode · Claude Code · Continue · scripts · any OpenAI / Anthropic / Ollama client
                │ OpenAI /v1 · Anthropic /v1/messages · /v1/embeddings · /v1/rerank          [built]
                │ Ollama-compatible /api/*  ·  localdeploy CLI  ·  MCP server                 [planned]
┌───────────────▼──────────────────────── LocalDeploy :8000 ─────────────────────────────────────┐
│ React UI (Vite + TypeScript + Tailwind/shadcn + assistant-ui)                       [planned]  │
│   Home · Discover · Library · Run · Chat · Benchmark · Clients · Settings                      │
│   (replaces web/app.js, strata.js, hub.js)                                                     │
│────────────────────────────────────────────────────────────────────────────────────────────────│
│ Gateway: name → deployment, load on first request, guardrails, unchanged pass-through [built] │
│ /hub API                                                                                       │
│   Discover (catalog sources) + Recommender + One-click "get & run"                 [planned]  │
│   Library · Estimator (GGUF header) · Scheduler · Supervisor · Jobs                [built]    │
│   Doctor · Wizard · Tune · Quality check · Clients · Ollama settings               [built]    │
│ Engine plug-ins:                                                                               │
│   Ollama · llama.cpp · Strata · Afterimage (WSL) · vLLM (WSL)                      [built]    │
│   ik_llama.cpp (WSL build)                                                         [planned]  │
│   ExLlamaV3/TabbyAPI · LM Studio · MLX (Mac)                                    [to evaluate] │
│ State: config.json (deployments, names, groups) · hub.sqlite3 (runs, measurements, events)    │
│ Legacy, to fold in: profiles, control/models|fit|recommend|registry, strata_api, backends/*   │
└──────────┬──────────────────────────────┬────────────────────────────────┬───────────────────┘
 start/adopt│                         scan │                          fetch │ (cached; OFFLINE=true blocks)
   engine processes :8100+       Ollama blobs · HF cache · Strata   Hugging Face API · ollama.com library
   Ollama :11434 · Strata :8080  GGUF folders · WSL stores          Strata catalog · LM Studio catalog
                                                                    llmfit model DB · LocalDeploy curated list
```

## Work packages

### W0. Website videos freeze (Opus, small, first)

**Root cause (verified 2026-12-03):** `src/components/looping-video.tsx` pauses every video and shows controls when the browser reports `prefers-reduced-motion: reduce`. Windows reports that whenever Settings → Accessibility → Visual effects → Animation effects is off, and it is off on this PC. With the default setting, headless Chromium plays all five videos on oneyerge.com; with reduced motion, all five sit at 0:00.

- **Fix:**
  - Always autoplay the short, muted, looping clips.
  - Add `autoPlay` so playback starts before hydration.
  - Pause clips that are off screen (IntersectionObserver).
  - Add a small pause/play button on each video, as WCAG 2.2.2 requires for moving content, and remember the choice.
- **Done when:** a Playwright run with `reduced_motion="reduce"` shows every video playing and the button pausing it. Shipped through the site's normal PR.

### W1. Discover: every marketplace, recommendations, one click (Sonnet backend, Opus UI)

**Catalog sources** are plug-ins like the engines. Each returns the same model card: id, family, sizes, formats and quants, license, gated or not, which engines can run it, use-case tags and a quality signal.

| Source | Access | Notes |
| --- | --- | --- |
| Hugging Face | Official public API (`/api/models`, `/api/models/{repo}/tree`) | GGUF repos (llama.cpp, Ollama `hf.co/...` pulls) and safetensors repos (vLLM, Afterimage). Gated repos need the user's HF token, stored locally |
| Ollama library | No official API: parse ollama.com search and tag pages, cached | Fragile by nature: keep a bundled snapshot as a fallback |
| Strata catalog | `localdeploy/strata/catalog.json` + `strata` CLI | Move out of the Strata card into Discover |
| LM Studio catalog | Public `lmstudio-ai/model-catalog` repo (JSON) | Curated staff picks: a good "recommended" signal |
| llmfit model DB | `hf_models.json` from the MIT-licensed llmfit repo | Hardware sizing data for hundreds of models; check its license and schema before bundling |
| LocalDeploy curated list | `localdeploy/hub/catalog/curated.json` | Hand-maintained picks per use case and hardware tier, with results measured here |

**Recommender:**

- **Inputs:** the hardware (VRAM, RAM, disk, GPU architecture, WSL), the use case (coding agent, chat, vision, long documents, embeddings, rerank, exact) and a speed-versus-quality slider.
- **Ranking:** catalog quality signal × predicted fit and speed. Fit comes from the estimator, using an exact GGUF header read for the top candidates; speed is predicted from memory bandwidth, later replaced by measured numbers.
- **Output:** the top three per use case, each with one sentence of why and the exact quant and engine.

**One click "Get & run":**

1. Download, with disk-space check, queue, pause and resume.
2. Create the deployment and give it a name.
3. Start it.
4. Run a 60-second quick check: speed plus five quality questions.
5. Optionally make it the default for a client.

The "Pick the best model for me" button runs this for the chosen use case.

**API (Sonnet writes the contract first, so Opus can build the UI in parallel):**

- `GET /hub/discover?q=&source=&use_case=&format=`
- `GET /hub/discover/{source}/{id}`
- `GET /hub/recommend?use_case=&prefer=`
- `POST /hub/get-and-run`
- `GET/POST /hub/downloads` (queue)
- `POST /hub/quickcheck/{dep}`

**Done when:** on this PC, "Pick the best coding model" returns three sensible candidates with reasons, one click ends with the model answering through its name, and the same flow works for an Ollama tag, a Hugging Face GGUF, a Strata catalog entry and a safetensors repo on vLLM.

### W2. New UI in React (Opus)

**Stack:**

- Vite + React + TypeScript;
- Tailwind + shadcn/ui;
- **assistant-ui** for chat: an open-source React chat library with streaming, tool calls, attachments and branching, and a custom-backend runtime that can talk to the gateway's OpenAI-compatible API;
- TanStack Query (polling and jobs) and TanStack Table;
- Recharts for charts;
- Playwright end-to-end tests.

Never Open WebUI. The build output is committed, so users do not need Node (see decision 2).

**Pages:**

| Page | Purpose |
| --- | --- |
| Home | What is running, VRAM/RAM bars, doctor issues, "Pick the best model for me" |
| Discover | Search across all sources, recommendation shelves per use case, model detail pages with a per-quant fit for this machine, "Get & run" |
| Library | Every model on disk, used-by, duplicates, delete preview, disk per drive |
| Run | Deployments, names (drag a name onto a deployment), groups, start/stop, per-model logs, tuning |
| Chat | assistant-ui playground on any name: streaming, reasoning toggle, images, tool-call viewer, tok/s, side-by-side compare of two names |
| Benchmark | Existing suites + quick check + speed test + quality check, leaderboard and history |
| Clients | One-click connect for Kilo, OpenCode, Continue, Claude Code; copyable snippets for anything OpenAI/Ollama-compatible |
| Settings | Engines (install/update), Ollama settings, budget and reserves, model folders, API token, offline mode, events |

Also first-run onboarding (hardware scan → install missing engines → "Pick the best model for me"), light and dark themes, and keyboard access.

**Migration:** the React app is served at `/ui/` and the old one at `/ui/classic/` until the new one matches it feature for feature; then the old one is deleted (W6). Screenshots are regenerated by the Playwright suite.

**Done when:** every flow in the table above is covered by a Playwright test against the real gateway, there are no console errors, and the old UI is gone.

### W3. Launch: videos, README, website, Product Hunt (Opus, after W2)

One recording pipeline makes every video, so a UI change means re-running a command, not re-editing a cut.

- **Recording:** `scripts/journey.py` drives the real UI in Chromium through a real new-user journey (the same script W8 runs as a test). With `--record` it slows to a readable pace, shows the pointer and saves frames plus a timeline of each step.
  - It records on this PC with real models on the RTX 5090, from a demo data folder: no usernames, local paths, tokens or email in any frame.
  - The final takes need the GPU and about 12 GB of RAM for an hour, so they wait for a window when Strata can be stopped.
- **Composition:** Remotion (free for individuals) cuts the recordings into the videos below: title and end cards, captions, zoom-ins, the measured numbers. It renders locally; nothing is uploaded.
- **The videos:**

  | Video | Where | Length and format | Story |
  | --- | --- | --- | --- |
  | Card loop | oneyerge.com project card | 20–25 s, silent, MP4 under 1 MB, poster WebP | Recommended for this machine → Get & run → chat streaming with tok/s → names in a client |
  | README hero | top of README.md | 12–15 s animated WebP under 5 MB (GitHub plays WebP and GIF, not MP4); links to the tour | The same story, tighter |
  | Tour | project page on oneyerge.com, linked from the README | 60–75 s, captions, about 6 MB, VideoObject data | Install → onboarding → Discover → Get & run → chat and compare → monitor → stop → clients |
  | Product Hunt | the launch's video slot (a YouTube link) | 40–50 s, 16:9 1080p, burned-in captions, works with sound off | Below |

- **Product Hunt video.** Product Hunt's own guide asks for a bold hook, the problem, a quick specific demo, one tip and a call to action; launch write-ups agree on under a minute and captions on. Adapted:
  1. 0–3 s, hook: "Which local model actually runs well on your PC?"
  2. 3–7 s, the problem: Q4 or Q8? 8B or 27B? Ollama or llama.cpp? Will it fit?
  3. 7–20 s, demo: recommendations for this machine with fit badges → Get & run → download, deploy, speed check done.
  4. 20–30 s: chat streaming with measured tok/s; two models side by side.
  5. 30–38 s: names such as `local/coder` in Kilo, Continue or Claude Code with one click; several models in VRAM and RAM.
  6. 38–45 s, call to action: `pip install localdeploy`, free and open source (MIT), no telemetry, the GitHub URL.
- **Product Hunt kit** (kept outside the repository): name, tagline (60 characters), description (500), maker comment, three launch tags, five gallery images at 1270×760, a 240×240 thumbnail, a 1280×640 social preview for the repository, and a launch-day checklist.
- **README:** shorter and sharper. One line on what it is, the hero animation, three ways to install (pip, launcher, Docker), what it does in six bullets, one table of ways in, links. Detail moves to `docs/`.
- **Website:** the new card loop and poster, card text for the new capabilities, the tour on the project page. Through the site's PR workflow, on top of W0.
- **Before launch (owner decisions):** PyPI has 0.7.0 from 2026-11-20, before the hub and the new UI, so `pip install localdeploy` would install the old app. A 0.8.0 release and PyPI upload need the owner's go. Merging #113, this package's PR and the site PRs too.
- **Done when:** the README and oneyerge.com show the new videos, playing on their own, including with reduced motion (W0); the Product Hunt kit is complete and every file in it is checked at its final size.

### W4. Engines and runtime (Sonnet)

- **ik_llama.cpp:** build it in WSL with cmake and ninja from pip or conda in a user environment (no root needed). Miniconda and the vLLM environment are already there, and CUDA 12.8's nvcc is in `/usr/local/cuda-12.8`.
  - Then expose it as a llama.cpp variant: `settings.runtime: "wsl"`, flavor `ik_llama.cpp`.
  - Tune it against the Windows build on the 35B-A3B MoE.
- **LocalDeploy as a provider:**
  - Add an Ollama-compatible API (`/api/tags`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/ps`), so every app that only speaks Ollama can use any engine through LocalDeploy.
  - Add a `localdeploy` CLI (`ld run`, `ld pull`, `ld ps`, `ld stop`, `ld bench`).
  - Writing our own inference engine is not worth it: llama.cpp, vLLM and Strata are where the speed comes from. LocalDeploy's value is choosing, scheduling and connecting.
- **More engines:** evaluate them one at a time, each only if it beats an existing engine on this PC for some model class.
  - ExLlamaV3/TabbyAPI (EXL3 quants, single-GPU speed);
  - LM Studio (as an engine when installed);
  - MLX (Mac);
  - Docker Model Runner (when Docker Desktop is installed).
- **Bug: `scripts/stop.ps1` kills every `llama-server` process on the machine.** That includes hub deployments and Ollama's own runners, which are also named `llama-server`. Make it stop only what the hub state says LocalDeploy started.
- **Remove Open WebUI from the Clients list and docs.** Replace it with "other OpenAI- or Ollama-compatible apps".
- **Continue:** verify for real (installing the extension needs the owner's OK).
- **Robustness:**
  - auto-restart crashed deployments (with a back-off);
  - a log viewer per deployment;
  - explain out-of-memory failures in plain words;
  - a download queue that survives a gateway restart.
- **Done when:** each item is exercised live once and has a test.

### W5. Quick benchmark and compare (Sonnet backend, Opus UI)

- `POST /hub/quickcheck/{dep}`: 60 s, speed (prompt and generation tok/s at 2K and 16K) plus a five-question quality sample, stored as measurements and shown on Discover and Run cards.
- Compare two or more names on the same prompts in Chat (side by side) and in Benchmark (scored).
- The quality check against BF16 (Afterimage) stays as the "how much does this quant lose" tool.
- **Done when:** after "Get & run", the model card shows measured speed and a quality score from this machine.

### W6. Remove redundancy, update every doc (Sonnet)

**Code that does the same thing twice:**

| Twice | Keep |
| --- | --- |
| Kilo/OpenCode writers: `strata/kilo.py` and `hub/clients.py` | One client module (`hub/clients.py`); Strata reached through names |
| Job runner: `strata/jobs.py`, used by the hub | Move to `localdeploy/jobs.py` |
| Proxies: `strata_api.py` and `hub/proxy.py` | One pass-through; profiles become deployments |
| Estimators: `control/fit.py` (GB per billion parameters) and `hub/estimator.py` (from the file); Strata's own stays as an engine detail | `hub/estimator.py` |
| Lifecycle: `control/models.py` serve/stop/switch/free and `hub/scheduler.py` | Old routes call the scheduler |
| llama.cpp: `backends/llamacpp.py` (fixed port, `ENABLE_LLAMA_CPP`, prompt flattening) + `scripts/start_llamacpp.ps1`, and the hub engine | The hub engine; delete the old path |
| Recommendations: `control/recommend.py`, `control/registry.py` check-updates and `hub/presets.py` | One recommender (W1) |
| Profiles (25 in `config.json`) and deployments + names | Migrate profiles to deployments + names; keep `/profiles` as a compatibility view |
| Ollama tool and Anthropic translation (`agent_api.py`, `anthropic_api.py`) | Pass through to Ollama's own OpenAI-compatible endpoint where it covers the case; keep translation only where it does not |
| Old UI (`app.js`, `strata.js`, `hub.js`, CSS) | The React UI (W2) |

**Docs:**

- **README rewrite:** what it is, the 90 s video, quick start, Discover, run several models, connect apps, benchmark. It currently says `/v1/embeddings` is not implemented and does not mention the hub. It also has someone else's uncommitted paragraph calling the hub "experimental"; resolve it.
- **Merges:**
  - `AGENT_CLIENTS.md` + `OPENCODE.md` into `CLIENTS.md`; `OPENCODE.md` names a Q5 model that is not installed.
  - Strata's Kilo and long-running sections into `CLIENTS.md`.
- **Rewrites and regenerations:**
  - `UI.md` describes two tabs.
  - `SCREENSHOTS.md` (regenerated by Playwright).
  - `MODELS.md`, a stale Gemma table, regenerated from the curated catalog.
  - `API_OPTIONS.md` has no `/hub`, `/v1/rerank` or names; generate it from OpenAPI.
- **New:** `ARCHITECTURE.md` (the diagram above) and `docs/README.md` as an index.
- **Housekeeping:** update `CHANGELOG.md` per package; keep `CLAUDE.md` short.

**Done when:** no doc contradicts the code (a script checks that every route, flag and file a doc names exists), and no function or module does what another one does.

### W7. Release quality (Sonnet)

- **CI:**
  - Python tests;
  - the UI build and its Playwright tests against a fake gateway;
  - the doc checker.
- **Clean-machine installs:**
  - Windows without Python;
  - Ubuntu.
- **Packaging:** consider a Windows installer with a tray icon (start on login, open the UI) so users need no Python.
- **Hardware beyond NVIDIA:**
  - llama.cpp Vulkan builds for AMD and Intel;
  - the Metal build on Mac;
  - CPU-only.
  - Multi-GPU is out of scope until someone has one.

### W8. New-user testing, end to end (Opus)

The question: a person who has never seen LocalDeploy installs it, finds a model, runs it, watches it and removes it. Where does that go wrong?

- **How:** `scripts/journey.py` opens the UI in Chromium, the way a person would, against a fresh install. Nothing is stubbed: real downloads, real search, a real engine and model.
  - For each step it records the time, a screenshot, console errors and failed requests, then writes a report. A step fails on an error, not on a slow network.
  - The model is small (SmolLM2 135M on llama.cpp; an Ollama tag in Docker), so a CPU runner finishes in minutes.
- **Paths, each on a clean machine:**

  | Install path | Where |
  | --- | --- |
  | `run.bat` on a fresh copy | GitHub's Windows runner, then this PC (CUDA) |
  | `run.sh` | `ubuntu:24.04` container, CPU |
  | `run.command` | GitHub's macOS runner, Metal |
  | `docker compose up` | GitHub's Ubuntu runner, Ollama inside the container |
  | `pip install` of the built wheel | GitHub's Ubuntu runner |

- **The journey:**
  1. Install: time from a clean checkout until the UI answers; is the launcher's output clear?
  2. First open: the welcome card appears; the hardware line is right; no console errors.
  3. Engine: install llama.cpp from the welcome card; the progress is readable.
  4. Browse: recommendations load for each use case; a search across every source; a source filter; a model's variants with fit badges; Check fit.
  5. Get & run a small model from Discover; the job log says what happened.
  6. Chat: a streamed answer with tok/s.
  7. Monitor: the model under Running now with its memory; samples in the chart; the request in the list.
  8. Stop and remove: stop it on Home; delete the deployment on Run; delete the file in the Library; the disk space comes back.
  9. Restart: stop and start LocalDeploy; deployments and names survive.
  - Error paths: offline mode, the port already in use, no GPU, LocalDeploy stopped while the UI is open.
- **Then:** read every screenshot as a new user would, list the friction, fix it, run again. The journey stays in CI as a job, so it keeps the fixes.
- **Done when:** every path passes twice in a row; the friction list is fixed or written down with the reason it stays; the report is in the PR.

## Order

| Step | Opus | Sonnet |
| --- | --- | --- |
| 1 | W0 website fix; W2 scaffold, design system, Home/Library/Run/Clients/Settings on today's API | W1 API contract, catalog sources, recommender; W4 stop.ps1 bug, Open WebUI removal |
| 2 | W2 Discover, Chat (assistant-ui), Benchmark pages | W1 get-and-run + download queue; W5 quickcheck; W4 ik_llama.cpp, Ollama API facade, CLI |
| 3 | W2 Playwright suite, old UI removed | W6 redundancy refactors behind tests, profile migration |
| 4 | W3 videos, README hero, website PR | W6 docs rewrite; W7 CI and clean-machine installs |
| 5 | W8 new-user journey and fixes; W3 Product Hunt kit | |

Each step ends with a PR the owner merges.

## Decisions for the owner

1. **Website:** autoplay the silent loops for everyone with a pause button (recommended), or keep pausing for reduced motion.
2. **UI build:** commit the built React bundle so users need no Node (recommended), or build at install. Note: `AGENTS.md` (from main) says the frontend is native ES modules with no npm build step; a committed bundle keeps that true for users, but `AGENTS.md` then needs a line on building the React source.
3. **Video tooling:** Remotion (recommended; free for individuals), or the Playwright + Pillow pipeline YBM uses.
4. **Ollama library browsing** depends on parsing ollama.com pages (no official API). Done that way, with a bundled snapshot when the site changes or cannot be reached.
5. **Installing Continue** in VS Code to test it: allowed on 2026-12-03, and done (Continue 2.0.0 and its CLI).
6. **Packaging:** settled by main: `pip install localdeploy` from PyPI, `git clone` with the `run.*` launchers, Docker, and main's experimental desktop builds ([PACKAGING.md](PACKAGING.md)). A portable Windows zip or a signed installer is worth it only once people ask; it needs the React UI (W2) first.

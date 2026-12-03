# LocalDeploy roadmap (2026-12-03)

The goal: someone installs LocalDeploy and never needs another tool to find, get, run, compare and connect a local model, whatever engine runs it.

Each work package names its owner. **Opus** does the UI rewrite, the videos and the website. **Sonnet** does everything else. Every package ends with a "done when" that is checked on a real machine, not only in tests.

## Where things stand

Built and verified on the RTX 5090 (branch `agent/model-hub`, see [HUB.md](HUB.md)):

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

## Status of the Sonnet packages (2026-12-03, branch `agent/sonnet-roadmap`)

| Package | Done and checked live | Not done, blocked or deferred |
| --- | --- | --- |
| W1 Discover | Catalog sources: Hugging Face, Ollama library, Strata, llmfit, curated. Recommender, Get & run, persistent download queue, pick-best. Get & run verified live for an Ollama tag, a Hugging Face GGUF, a Strata catalog entry and a safetensors repo on vLLM; on this PC coding gives Strata, Qwen3.8 27B, Qwen3.6 35B | LM Studio's catalog is not a source yet. The UI is Opus's (W2) |
| W4 Engines | Ollama-compatible API (the real `ollama` CLI works against it); the `ld` CLI; your own OpenAI-compatible servers as the `external` engine; `stop.ps1` stops only what LocalDeploy started; Open WebUI removed; crash restarts with back-off, log viewer, plain failure reasons, download queue that survives restarts; ik_llama.cpp builds in WSL without root | ik_llama.cpp built and benchmarked: on the 35B-A3B fully on the GPU, mainline on Windows is 2.2× faster at generating and 3.3× at reading prompts (HUB.md, Known limits), so mainline stays the default; ik with experts in RAM is untested. Continue: config writing is tested, but installing the extension to try it for real needs the owner's OK. ExLlamaV3/TabbyAPI and MLX not evaluated |
| W5 Measure | Quick check (speed on every engine, five graded questions; embed and rerank throughput), N-way compare | UI is Opus's |
| W6 Cleanup | One client writer, one job runner, one forwarder for names and Strata profiles, exact fit estimates from the file, lifecycle through the scheduler, the old llama.cpp path removed; every doc rewritten; API.md and MODELS.md generated; a doc checker in the tests | Deferred until the old UI is gone (W2): migrating profiles to deployments and names, and removing `/system/recommend` and the registry check-updates routes, which only the old UI uses. Kept on purpose: the Ollama translation for Ollama profiles, because Ollama's OpenAI endpoint cannot set a per-profile context. Screenshots wait for the new UI |
| W7 Release | CI, all green on GitHub: pytest on Linux and Windows, docs check, `start.ps1`/`stop.ps1` on a fresh Windows runner, Docker, and an end-to-end clean install (`scripts/install_check.py`: start, llama.cpp install, Get & run a 135M model, chat through the OpenAI and Ollama APIs) on `ubuntu:24.04` without a GPU (CPU build) and on macOS arm64 (Metal build). llama.cpp builds for CUDA, Vulkan, Metal and CPU on Windows, Linux and macOS. The recommender and scheduler handle machines without a GPU, Apple's unified memory and 7–8 GB of RAM | Vulkan is not tried on real AMD or Intel hardware, and Metal only on GitHub's virtual Mac. Windows without Python is not tested (`start.ps1` offers winget). Packaging: see decision 6 |

Found by the clean-machine tests and CI, and fixed: `start.sh` was not executable in git; a fresh install named a default model that was not installed; with no GPU the recommender suggested a dense 27B for chat; a missing system library (`libgomp1`) was reported as a missing model file; on a Mac every model was refused for lack of VRAM (unified memory) and a 6 GB RAM reserve left a 7 GB machine nothing; Windows served the UI's JavaScript with the registry's MIME type; a GitHub rate limit crashed the llama.cpp installer.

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

### W3. Videos, README and website (Opus, after W2)

- **Tooling:**
  - Playwright records the real React UI on this PC, driving real models. The same split as YBM: recording is separate from timing.
  - **Remotion** composes the cut: title and end cards, captions, zoom-ins, measured numbers. It is free for individuals and ships its own ffmpeg.
  - No usernames, local paths, tokens or email appear in any frame: record with a demo data folder.
- **Deliverables:**
  1. A 20–30 s silent loop for the website card: `public/media/localdeploy-demo.mp4` (under 1 MB like the other cards) and `localdeploy-poster.webp`.
     Story: hardware detected → recommended → Get & run → chat streaming with tok/s → several models running → Kilo/Claude Code connected.
  2. A 60–90 s tour with captions (about 6–7 MB like the other tours) for the README and the LocalDeploy project page, with VideoObject data (the site's `check:seo` validates it).
  3. An animated WebP or GIF at the top of the README (GitHub autoplays those, not MP4) linking to the tour.
- **Website:** new clips and poster, the card text updated to the new capabilities, and the tour on the project page. Through the site's PR workflow.
- **Done when:** the README and oneyerge.com show the new videos, playing on their own, including with reduced motion (W0).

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

## Order

| Step | Opus | Sonnet |
| --- | --- | --- |
| 1 | W0 website fix; W2 scaffold, design system, Home/Library/Run/Clients/Settings on today's API | W1 API contract, catalog sources, recommender; W4 stop.ps1 bug, Open WebUI removal |
| 2 | W2 Discover, Chat (assistant-ui), Benchmark pages | W1 get-and-run + download queue; W5 quickcheck; W4 ik_llama.cpp, Ollama API facade, CLI |
| 3 | W2 Playwright suite, old UI removed | W6 redundancy refactors behind tests, profile migration |
| 4 | W3 videos, README hero, website PR | W6 docs rewrite; W7 CI and clean-machine installs |

Each step ends with a PR the owner merges.

## Decisions for the owner

1. **Website:** autoplay the silent loops for everyone with a pause button (recommended), or keep pausing for reduced motion.
2. **UI build:** commit the built React bundle so users need no Node (recommended), or build at install.
3. **Video tooling:** Remotion (recommended; free for individuals), or the Playwright + Pillow pipeline YBM uses.
4. **Ollama library browsing** depends on parsing ollama.com pages (no official API). OK, with a bundled fallback?
5. **Installing Continue** in VS Code to test it: OK?
6. **Packaging:** keep `git clone` plus the start scripts and Docker for now (recommended), and after W2 ship a portable Windows zip: embedded Python, the built UI, and a start shortcut, with no installer and no admin rights. A real installer with a tray icon needs a code-signing certificate, or Windows SmartScreen warns every user. That is worth it only once people ask for it.

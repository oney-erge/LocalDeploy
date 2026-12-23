# Web UI

LocalDeploy serves its UI at `http://127.0.0.1:8000/ui` by default. It is a React app (source in `ui/`) whose build ships inside the package, so running it needs no Node and loads nothing from the internet.

Use `localdeploy --no-browser` to run the API without opening a browser. Setting
`ENABLE_WEB_UI=false` also disables the model hub and its client-facing names.

## Start it

On Windows:

```powershell
.\run.bat
```

On macOS and Linux:

```bash
./run.command  # macOS
./run.sh       # Linux
```

To start without opening a browser, use `.\run.ps1 -NoBrowser` on Windows or `./run.sh --no-browser` on macOS and Linux. The lower-level `.\scripts\start.ps1 -Foreground` command exposes development-specific foreground logging.

The launchers read `API_HOST` and `API_PORT` from `.env`. When the server binds to `0.0.0.0`, the local browser link still uses `127.0.0.1`. On macOS and Linux, `start.sh` starts an installed Ollama server when needed. Use `START_OLLAMA=false` when Ollama is managed elsewhere, and `./scripts/stop.sh --ollama` to stop a server started by the launcher.

llama.cpp is optional: install it from **Settings → Engines** (or point `LLAMACPP_SERVER_PATH` at your own `llama-server`). LocalDeploy then starts `llama-server` itself for managed llama.cpp profiles and for deployments, on the first request.

## Pages

| Page | What it is for | Main endpoints |
| --- | --- | --- |
| **Home** | What is running, VRAM and RAM in use, a setup check, and a live monitor. First-run setup shows detected hardware, engine readiness, and a recommendation you can review before downloading. | `GET /hub/running`, `GET /hub/doctor`, `POST /hub/doctor/fix`, `GET /system/monitor`, `GET /hub/recommend`, `POST /hub/get-and-run` |
| **Discover** | Recommendations for this machine per use case, and a search across Hugging Face, the Ollama library, LM Studio's picks, ModelScope, Strata, llmfit and the curated list. A model's page lists its quants with a fit check for this machine and **Get & run**. | `GET /hub/recommend`, `GET /hub/discover`, `GET /hub/discover-estimate`, `POST /hub/get-and-run` |
| **Library** | Every model on disk, what uses it, shared files, and what deleting it frees (with a preview). Runs a GGUF on llama.cpp, adds a model file from a path, imports a GGUF URL into Ollama, and shows the download queue. | `GET /hub/library`, `POST /hub/library/delete-preview`, `POST /hub/library/delete`, `POST /models/import-url`, `GET /hub/downloads` |
| **Run** | Deployments (start, stop, quick check, tune, log), names, groups, the setup wizard, a form for any other deployment, and manifests: a deployment written down, to set it up the same way on another computer. Profiles appear here too, with enable and default. | `GET /hub/deployments`, `POST /hub/names`, `POST /hub/groups`, `GET /hub/wizard`, `POST /system/manifest/export` |
| **Something better?** (next to each name on Run) | Finds a model that may serve the name better on this computer, asks both the same questions, and switches the name or goes back with one click. | `GET /hub/better`, `POST /hub/better/try`, `POST /hub/names/undo` |
| **Chat** | Chat with any name or profile: streaming, reasoning, images, a tool-call viewer, tokens per second for each answer, and two models side by side. The bookmark next to a message keeps it as a question for comparing models. | `POST /v1/chat/completions` |
| **Decide** | Ask a decision model a typed question (one of several options, yes or no, or a score) about a text, and see each option's probability and the answer time. Presets for routing, reasoning and prompt-injection checks. | `GET /v1/models`, `POST /v1/systemone` |
| **Routing** | Routers such as `local/auto`: one name that sends each request to the right model, chosen by a decision model. Build one from a suggestion, test it on sample messages, see where requests went, and evaluate it on a labeled file. | `GET /hub/routers`, `POST /hub/routers`, `POST /hub/routers/test`, `POST /hub/routers/evaluate` |
| **Benchmark** | Graded test suites with a leaderboard and saved history, the one-minute quick check, side-by-side comparison, how much quality a quantization loses, and how close LocalDeploy's memory and speed estimates came on this computer. | `POST /benchmark/run`, `POST /hub/quickcheck/{dep_id}`, `POST /hub/compare`, `POST /hub/quality`, `GET /hub/accuracy` |
| **Clients** | The gateway's addresses, one click to connect Kilo Code, OpenCode and Continue or write the Claude Code launcher, and copyable settings for any other app. Also what agents may change: ask me, always allow or never. Their requests show on every page until you answer. | `GET /hub/clients`, `POST /hub/clients/{client_id}/configure`, `GET /system/integration-snippets` |
| **Settings** | Engines (install or update llama.cpp and vLLM), Ollama's server settings, the memory budget, the API token, Strata, servers you run yourself, and recent events. | `GET /hub/engines`, `GET /hub/ollama/settings`, `POST /hub/budget`, `GET /hub/events`, `GET /hub/external` |

**Activity** in the navigation shows active background jobs and the five latest jobs to finish. Open it from any page or after a browser refresh to see progress, logs, or request cancellation. This view covers jobs since the gateway started. Leaving a graded benchmark suite cancels the browser's stream. Finished and saved runs appear in History.

## Estimated and measured memory

In **Discover**, open a GGUF model and select **Check fit** next to a file. The table compares the GPU and system memory estimates at different context lengths. For example, a file can fit in GPU memory at 8K and require some layers to run on the CPU at 32K.

For models such as GPT-OSS, some layers keep only the recent tokens in the KV cache. The estimate accounts for these layers when the window size, layer pattern and llama.cpp settings are known. The context length stays the same.

In **Run**, expand **Measured here** to see when the measurement was taken, the GPUs detected and the launch settings available for that run. With automatic placement, llama.cpp can change the number of layers on the GPU. LocalDeploy uses the estimate when the previous measurement cannot be matched to the hardware and settings.

## Themes and keyboard

The UI follows the system's light or dark setting until you pick one with the button at the bottom of the menu; the choice is kept in the browser. Every control is a button, link or form field, so the keyboard reaches all of them (Tab, Enter, Space). In Chat, Enter sends and Shift+Enter starts a new line.

## Token and offline settings

When `API_TOKEN` is set, open `/ui/?token=<secret>` once, or enter it in **Settings → API token**. The UI keeps the token in that browser and sends it with every request; a 401 answer asks for it again.

This is a shared local token sent over HTTP. Keep the service on loopback. See [../SECURITY.md](../SECURITY.md) before changing network exposure.

`OFFLINE=true` disables LocalDeploy's model search, catalog and download requests. It does not configure a separately started inference runtime. The Docker setup and local launchers set `OLLAMA_NO_CLOUD=true` when they start Ollama. Run `python scripts/egress_selftest.py` to check this mode.

## Changing the UI

The source is in `ui/`; see [CONTRIBUTING.md](../CONTRIBUTING.md) for `npm run dev` and `npm run build`. `pytest tests/test_ui_playwright.py` drives every page in Chromium against the real gateway.

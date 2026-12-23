# Architecture

```
    Kilo · OpenCode · Continue · Claude Code · ollama CLI · SDKs · scripts · localdeploy CLI
        │ OpenAI /v1 · Anthropic /v1/messages · embeddings · rerank · Ollama /api/*
┌───────▼────────────────────────────── LocalDeploy :8000 ───────────────────────────────┐
│ api_server.py: guardrails (token, loopback, prompt/output limits), routing by name     │
│ web/: the React UI from ui/ (Home · Discover · Library · Run · Chat · Benchmark · …)    │
│ localdeploy/hub/                                                                        │
│   proxy.py        names and Strata profiles → their engine, unchanged pass-through      │
│   ollama_api.py   Ollama-compatible API (pass-through to Ollama, translation otherwise) │
│   scheduler.py    admission against VRAM/RAM, LRU eviction, groups, idle unload,        │
│                   crash restarts, measured footprints                                   │
│   estimator.py    memory from the GGUF tensor table (gguf.py), MoE-aware placement      │
│   library.py      every model store, used-by, duplicates, safe delete                   │
│   catalog/        Discover sources: Hugging Face, Ollama library, Strata, llmfit,       │
│                   curated                                                               │
│   recommender.py  best models for this machine per use case                             │
│   getrun.py       one click: download (downloads.py queue) → deploy → name → start →    │
│                   check                                                                 │
│   quickcheck.py · quality.py · tune.py   measuring on this machine                      │
│   doctor.py · presets.py · clients.py · ollama_settings.py                              │
│   engines/        ollama · llamacpp (+ WSL builds) · strata · afterimage (WSL) ·        │
│                   vllm (WSL) · external                                                 │
│ localdeploy/machine/  GPUs, RAM, processes and local ports, read once for everyone      │
│ localdeploy/strata/   Strata's control plane (catalog, downloads, deploy, monitor,      │
│                       bench)                                                            │
│ localdeploy/control/  profile-era routes (fit-check, serve/switch/free, benchmark,       │
│                       registry)                                                         │
└──────┬──────────────────────────────┬──────────────────────────────┬───────────────────┘
 start/adopt│                     scan │                        fetch │ cached; OFFLINE=true blocks
  llama-server :8100+           Ollama blobs · HF cache · Strata   Hugging Face API · ollama.com
  Ollama :11434 · Strata :8080  GGUF folders · WSL stores          · registry.ollama.ai · llmfit
  vLLM / Afterimage (WSL)
```

## Concepts

| Concept | Where | Notes |
| --- | --- | --- |
| Model file | found by `library.py` | never configured by hand |
| Deployment | `config.json` → `hub.deployments`, plus one per enabled profile | engine, model reference, context, settings, idle timeout, pin, exclusive |
| Name | `hub.names` | what clients ask for; bare names (old profile ids) are kept as aliases |
| Group | `hub.groups` | `shared` (side by side) or `exclusive` |
| Run | `hub.sqlite3` → `runs` | PID, port, status (`running`, `sleeping`, `crashed`, `failed`), footprint, last use |
| Measurement | `hub.sqlite3` → `measurements` | keyed by deployment and a hash of its effective settings, so a changed setting is measured again |

## One owner for each fact

| Fact | Owner | Kept by |
| --- | --- | --- |
| GPUs, memory in use, which program holds it, whether a local port answers | `localdeploy/machine/`. Live readings come from the drivers' libraries and are always fresh; facts that do not change, and the few that need a separate program, are remembered for a limited time | `tests/test_machine.py` |
| What agents may change, and the user's answers | `localdeploy/hub/approvals.py`: every change an MCP tool asks for goes through `POST /hub/agents/requests` |
| Which older routes go away, and what replaces them | `localdeploy/retired.py`, one table for `/docs`, `docs/API.md`, the answers' headers and Doctor | `tests/test_retired.py` |
| Every request LocalDeploy sends | `localdeploy/machine/loopback.py` to programs on this computer (one that is not running fails at once), `localdeploy/internet.py` to the internet (none with `OFFLINE=true`). No other module calls `requests` | `tests/test_requests.py`, `scripts/egress_selftest.py` |
| Where the gateway is (address, process, version, token file) | `localdeploy/discovery.py`: the gateway writes `gateway.json` while it runs, and the CLI, `localdeploy-mcp` and other local tools read it. A file whose process is gone is ignored | `tests/test_discovery.py` |
| LocalDeploy's own files: `.env`, `config.json`, logs, reports | `utils.app_home()`, never the package folder | `tests/test_discovery.py`, `scripts/wheel_check.py` |
| Reading and replacing a file that several programs share (`config.json`, `gateway.json`, other apps' settings) | `utils.read_shared` and `utils.write_shared` | `tests/test_utils.py` |
| Hub state, managed models, engine builds, tokens | `hub/paths.py`, in the data folder | |
| Which model servers run | `hub/scheduler.py` (below) | `tests/test_hub.py` |
| What a name pointed at before | `hub/config.py: save_hub`, for every write, so that any change to a name can be undone | `tests/test_better.py` |
| How a model is asked when models are measured or compared | `hub/quickcheck.py: ask`; `hub/quality.py: ask_all` puts a list of questions to several models | `tests/test_better.py` |

`gateway.json` for other tools: `{"format": 1, "url", "pid", "process_started", "version", "home", "token_file"}`. New fields may be added; `format` changes only when an existing one does. Check that `pid` still runs before trusting it.

## A request for a name

1. **Guardrails.** `api_server.py` applies the token check, then resolves the name to a deployment (`hub/config.py`).
2. **Load if needed.** `scheduler.ensure_ready` returns the running server. When the deployment is not running, it first makes room:
   - Deployments that free the memory in short supply are stopped, least recently used first.
   - vLLM is put to sleep instead of stopped, unless the incoming deployment runs alone.
   - Then the deployment is started and its footprint measured.
3. **Waiting, not restarting.** A self-managed engine (Strata, Ollama) that reports the model as loaded but misses a health check is waited for, not restarted.
4. **Forward.** `proxy.forward` strips LocalDeploy-only fields, sets the engine's model id, applies limits and defaults, and relays the answer unchanged (server-sent events included).

## Engines

`engines/base.py` defines the interface; adding an engine means adding one module. Each engine declares what it serves and how it behaves:
- what it serves (`kinds`);
- whether LocalDeploy starts its processes (`managed_process`);
- whether it runs alone (`exclusive_default`);
- whether it speaks Anthropic natively (`supports_anthropic`);
- whether it can sleep (`supports_sleep`);
- whether weights load at start or on the first request (`loads_at_start`).

## Lifecycle boundaries

- One scheduler (`localdeploy.hub.scheduler`) owns every model server LocalDeploy starts: hub deployments and `"managed": true` llama.cpp profiles, which `localdeploy.backends.llamacpp_managed` maps onto it. A request holds a lease on its deployment until its response is handled (for a stream, until it ends). A deployment with an active request or an uncertain request outcome is not evicted to make room, stopped when idle, or replaced; when nothing else can make room, the new model is refused with that reason.
- A timeout or lost connection can leave server-side generation running. Status exposes `outcome_uncertain`; the scheduler refuses automatic switch/stop until the process is known dead (stopped by force, or found exited). LocalDeploy stops the managed profiles' servers during shutdown; hub deployments keep running and are adopted by the next start. A stop failure retains the run record rather than claiming memory was released. Free memory leaves a busy server running and names it.
- Native Serve/Stop/Switch use the same owner for managed profiles. Stop checks the requested profile under the owner lock and never stops a different or externally managed server. Ollama and externally managed profiles retain their own lifecycle and existing controls.
- Installed runtime, reachable server, loaded model, active request, and observed unload are different facts. `GET /health` includes the managed runtime snapshot; compatible inference routes retain their existing response shape.

Focused coverage lives in `tests/test_llamacpp_managed.py`, `tests/test_hub.py` and model-control tests. Leases are process-local: multiple LocalDeploy processes are not coordinated. Real llama.cpp, GPU release, and behavior after a disconnected client require target-platform verification.

## Safety rules in the code

- **Processes:** LocalDeploy stops only processes it recorded (by PID) or whose command line it has checked; `scripts/stop.ps1` follows the same rule.
- **Machine changes:** every change outside LocalDeploy's own files goes through `hub/system.py`. That covers processes, the user environment, Ollama restarts and writes to other apps' configs. Tests turn this off (`tests/conftest.py`), so a test run cannot touch the developer's machine, Ollama, Strata, Kilo or WSL.
- **Looking starts nothing:** pages, scans and start-up read what is already running. Any command sent to WSL starts its virtual machine, so `hub/engines/wsl.py` answers reads from the last look while WSL is off (`installed: null` when nobody has looked), and only a person's action or a model start wakes it.
- **Other programs' files:** they are only changed with a timestamped backup, and never when they cannot be parsed.
- **Network:** catalog searches, downloads, update checks, and engine installation may contact their respective providers. `OFFLINE=true` disables these requests. Local runtimes can have their own network settings.

## Tests and docs

- `pytest` uses local fakes for engine and catalog behavior. The Playwright suite runs Chromium against the bundled React UI and a real gateway. `scripts/strata_e2e.py` can check a live deployment for streaming, tools, repository edits, Anthropic compatibility, and long context.
- `scripts/gen_docs.py` generates [API.md](API.md) and [RECOMMENDED_MODELS.md](RECOMMENDED_MODELS.md) from the code. `scripts/check_docs.py` fails when a doc names a route, file or module that does not exist; both run in the test suite.
- `scripts/install_check.py` checks a fresh install end to end against a running gateway: install llama.cpp, Get & run a 135M model, chat through the OpenAI and Ollama APIs.
- CI (`.github/workflows/ci.yml`) runs pytest on Linux and Windows, `start.ps1` and `stop.ps1` on Windows, the install check on a clean `ubuntu:24.04` container and on macOS, and the Docker image.

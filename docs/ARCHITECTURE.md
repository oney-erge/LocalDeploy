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

## Safety rules in the code

- **Processes:** LocalDeploy stops only processes it recorded (by PID) or whose command line it has checked; `scripts/stop.ps1` follows the same rule.
- **Machine changes:** every change outside LocalDeploy's own files goes through `hub/system.py`. That covers processes, the user environment, Ollama restarts and writes to other apps' configs. Tests turn this off (`tests/conftest.py`), so a test run cannot touch the developer's machine, Ollama, Strata, Kilo or WSL.
- **Other programs' files:** they are only changed with a timestamped backup, and never when they cannot be parsed.
- **Network:** catalog searches, downloads, update checks, and engine installation may contact their respective providers. `OFFLINE=true` disables these requests. Local runtimes can have their own network settings.

## Tests and docs

- `pytest` uses local fakes for engine and catalog behavior. The Playwright suite runs Chromium against the bundled React UI and a real gateway. `scripts/strata_e2e.py` can check a live deployment for streaming, tools, repository edits, Anthropic compatibility, and long context.
- `scripts/gen_docs.py` generates [API.md](API.md) and [RECOMMENDED_MODELS.md](RECOMMENDED_MODELS.md) from the code. `scripts/check_docs.py` fails when a doc names a route, file or module that does not exist; both run in the test suite.
- `scripts/install_check.py` checks a fresh install end to end against a running gateway: install llama.cpp, Get & run a 135M model, chat through the OpenAI and Ollama APIs.
- CI (`.github/workflows/ci.yml`) runs pytest on Linux and Windows, `start.ps1` and `stop.ps1` on Windows, the install check on a clean `ubuntu:24.04` container and on macOS, and the Docker image.

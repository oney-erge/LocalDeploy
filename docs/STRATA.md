# Strata backend

[Strata](https://github.com/Niko1221/Strata) runs very large mixture-of-experts models on one consumer GPU. It splits each model three ways:

- the GPU holds the dense layers, the KV cache and a cache of the most-used experts;
- system RAM holds the experts;
- the SSD holds a large n-gram embedding table, which is memory-mapped.

Strata serves OpenAI- and Anthropic-compatible APIs on `http://127.0.0.1:8080`. LocalDeploy treats it as a third backend next to Ollama and llama.cpp. You can download, check memory, deploy, monitor, benchmark and switch Strata models from the same UI and API, and the existing Ollama features are unchanged.

## How it fits together

| Piece | What it does |
| --- | --- |
| `localdeploy/strata/` | Control plane: finds the `strata` CLI, maps a profile to `strata launch` flags, plans, downloads, deploys, stops, monitors and benchmarks |
| `localdeploy/control/strata.py` | `/strata/*` routes used by the UI and scripts |
| `localdeploy/backends/strata.py` | Talks to a running Strata server |
| `localdeploy/hub/engines/strata.py` | Strata as a hub engine: it runs alone, and a request for its name or profile starts it. `localdeploy/hub/proxy.py` forwards `/v1/chat/completions` and `/v1/messages` unchanged, so streaming, tool calls and `reasoning_content` pass through. |
| `ui/src/pages/Settings.tsx` | The **Strata** card on the Settings page (status, stop) |

The existing routes dispatch on the profile's backend. `/models/serve`, `/models/stop`, `/models/switch`, `/models/free`, `/system/status`, `/system/fit-check`, `/chat` and the benchmark tab all work for Strata profiles.

## Profiles

A Strata profile is a normal `config.json` profile with `"backend": "strata"` and a `strata` block. Every key in the block maps to one `strata launch` flag, so any model Strata supports works without code changes:

```json
"strata": {
  "family": "qwen", "model": "IQ3_S",
  "context": 131072, "kv": "int8", "parallel": 1, "vision": "on",
  "drafting": "auto", "port": 8080, "access": "local", "tune": "skip",
  "ple_io": "mmap",
  "set": {},
  "target_tps": 50, "fallback": "strata_qwen38_flash_next_iq3_xxs_128k",
  "long_running": true
}
```

- `ple_io: mmap` memory-maps the n-gram embedding table (`--set ple-io=mmap`). Strata's default reads it unbuffered.
- `set` passes any other engine setting through as `--set KEY=VALUE`.
- `model_path` (with an optional `custom_label`) uses GGUF files you already have instead of a catalog download.

You can create a profile from the catalog in the UI (**Strata model catalog → Create profile**), with `POST /strata/profiles {"catalog_id": "qwen/IQ3_XXS"}`, or with `python -m localdeploy.strata profile qwen/IQ3_XXS`.

The catalog is `localdeploy/strata/catalog.json`. It holds only the figures Strata documents. To add a model without changing code, put an entry in `strata_catalog.local.json` (or point `STRATA_CATALOG_PATH` at a file). To check whether a Hugging Face repo can run on Strata before downloading it, use **Inspect** (`POST /strata/inspect {"source": "hf:owner/repo"}`), which reads only the file headers.

## Memory estimate

`/system/fit-check` with a Strata profile uses Strata's own rules:

- The GPU needs the dense layers, the KV cache (about 13.7 KB per token at INT8 for Qwen3.8-Flash-Next, so about 1.8 GB at 128K) and some buffers. The rest of the GPU becomes expert cache.
- RAM needs the experts plus about 10 GB. Below that, Strata reads experts from the SSD, which works but is much slower.

The answer separates "does not fit this machine" from "fits, but not right now". In the second case it lists the blockers, such as another program holding VRAM, or less free RAM than the experts take. A deploy refuses to start while a VRAM blocker exists and names the processes holding the GPU. `force: true` deploys anyway.

When free RAM is only a little above the experts, the answer says "RAM is tight" instead of blocking. On a 64 GB machine with 49 GB available, IQ3_S starts at full speed: Strata only turns off its conversation cache and reads long prompts in smaller chunks. While a Strata server is running on the profile's port, the memory it holds is not counted against it: the answer starts with "Strata is serving" and judges the fit on the machine's totals.

## Command line

```powershell
.\.venv\Scripts\python.exe -m localdeploy.strata status     # installed? serving? GPU/RAM, GPU holders
.\.venv\Scripts\python.exe -m localdeploy.strata install    # install the Strata Terminal (SHA-256-checked installer)
.\.venv\Scripts\python.exe -m localdeploy.strata plan       # Strata's plan + LocalDeploy's memory estimate
.\.venv\Scripts\python.exe -m localdeploy.strata download   # fetch the model; resumes a paused download
.\.venv\Scripts\python.exe -m localdeploy.strata deploy     # start, wait until it answers, warm up, register in Kilo
.\.venv\Scripts\python.exe -m localdeploy.strata bench      # prompt/decode tok/s per context + needle retrieval
.\.venv\Scripts\python.exe -m localdeploy.strata stop
python scripts\strata_e2e.py --gateway                       # end-to-end agent checks (streaming, tools, repo edit, long context)
```

Without a profile argument, these commands use the default profile if it is a Strata profile, otherwise the first enabled Strata profile.

## Kilo Code

When a deploy succeeds, the Strata model gets a gateway name (`local/coder` when it has that name, otherwise `local/<model id>`), which is added to Kilo's `localdeploy` provider. The name becomes Kilo's main and small model; Strata runs alone, so background tasks never stop it. Requests then go through the gateway, which also starts Strata on the first request when it is not running. Other providers are left alone and a backup is kept. The button **Register in Kilo Code**, `POST /strata/kilo/sync` and `python -m localdeploy.strata kilo [--default]` do the same on demand; `POST /strata/kilo/remove` takes the names out again (and an older direct `strata` provider, if one is there). Details for every client: [CLIENTS.md](CLIENTS.md).

## Long-running agent sessions

Agents usually stop "for no reason" because of a timeout, an idle unload, runaway thinking, or a tool call the client cannot see. Deploys set the following (turn it off with `"long_running": false`):

| Where | Setting | Why |
| --- | --- | --- |
| Strata `run-defaults.json` (`%APPDATA%\Strata\`) | `engine_silence_s: 3600` | the default of 300 s can end a long request |
| | `idle_unload_s: 0`, `lazy_load: false` | the model never unloads between agent steps |
| | `reasoning_budget_tokens: 32768` | thinking cannot eat the whole context; the server wraps it up and answers |
| | `undeclared_tool_calls: "call"` | a misnamed tool call reaches Kilo, which answers with its tool list, instead of silently ending the turn |
| | `fit_max_tokens: true` | an oversized `max_tokens` is shortened, not refused |
| Kilo | timeouts off except for a stalled stream, `limit.input` = context − output, long-session compaction | see [CLIENTS.md](CLIENTS.md#kilo-code) |
| LocalDeploy | Windows keep-awake while serving; profile `timeout_seconds: 86400` | the PC does not sleep mid-task |

## Measured: Qwen3.8-Flash-Next IQ3_S on an RTX 5090 with 64 GB RAM

Strata 0.2.24, engine 0.1.72, 128K context, KV INT8, `ple-io=mmap`, vision on, DFlash2 drafting, one slot (2026-12-02).

| What | Result |
| --- | --- |
| Start to first answer | 44–76 s (model files already on disk) |
| Memory | about 21 GB of experts cached on the GPU (45% of expert slots), all 50 GB of experts in RAM, about 2.5–4 GB of RAM left for everything else |
| Decode, coding and writing prompts | 165–207 tok/s (reasoning on: 165–175; off: 178–207) |
| Decode, speed test at 1K–120K context | 198–261 tok/s; drafts accepted about 60% |
| Prompt reading | about 1,200 tok/s for a fresh 20K-token Kilo prompt; 3,400–6,900 tok/s on the speed test's 8K–120K prompts; later agent turns reuse the cached prompt (about 0.1 s) |
| Needle retrieval | 5 of 5, up to 122K tokens |
| `scripts/strata_e2e.py --gateway` | 8 of 8 checks pass; the repository-editing loop fixes the test repo in 5 steps |
| Kilo Code (`kilo run`) | fixed the same repo in 26 s with its default model `strata/qwen38-flash-next-iq3_s-128k` |

The 50 tok/s target is met with a wide margin, so the IQ3_XXS fallback is not needed on this machine.

## Limits

LocalDeploy applies its own guardrails to Strata requests:

- enabled profile;
- prompt characters: the profile's `max_prompt_chars`, or `GLOBAL_MAX_PROMPT_CHARS` when it is set and lower;
- image count and size;
- API token;
- loopback only.

An oversized `max_tokens` is clamped to the limit rather than rejected (the `X-LocalDeploy-Max-Tokens-Clamped` header reports it). The context window, which Strata enforces, is the real prompt limit.

## Troubleshooting

- **Download is slow.** Check `(Get-NetAdapter).LinkSpeed`. Strata already downloads over 16 connections. A 100 Mbps link caps it at about 11.6 MB/s.
- **Deploy refuses because of VRAM.** The message names the processes holding the GPU, for example ComfyUI or an Ollama runner. Free them, or deploy with `force`.
- **Kilo does not list the model.** Run `python -m localdeploy.strata kilo`, then reload the VS Code window. If you opened a workspace with its own `opencode.json`, its `enabled_providers` must include `strata`.
- **Logs.** `logs/strata-launch-<profile>.log` (start), `logs/strata-download-*.err.log` (installer), `reports/strata-bench-*.json`, `reports/strata-e2e-*.json`.

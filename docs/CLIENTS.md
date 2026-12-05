# Connecting apps

Apps reach every model through one address and stable names. The gateway at `http://127.0.0.1:8000` speaks three protocols:

| Protocol | Base URL | Used by |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8000/v1` | Kilo Code, OpenCode, Continue, most SDKs and chat apps |
| Anthropic Messages | `http://127.0.0.1:8000` | Claude Code, Anthropic SDKs |
| Ollama | `http://127.0.0.1:8000` (as the Ollama host) | Apps that only support Ollama |

Ask for a **name** such as `local/coder`, `local/fast`, `local/vision`, `local/embed` or `local/rerank` (see [HUB.md](HUB.md)). The model behind a name can change without touching any app, and a name loads its model on the first request. Profile names from `config.json` keep working too.

The **Clients** tab, or `POST /hub/clients/{id}/configure`, writes the settings below for you. It merges a `localdeploy` provider into each app's config and keeps the app's other providers. A backup is saved first, and nothing is written when nothing changed.

## Kilo Code

LocalDeploy adds a `localdeploy` provider to `~/.config/kilo/kilo.jsonc`, with one model per name. Then it checks the result with Kilo's own CLI (`kilo models localdeploy`).

Settings that keep long agent sessions running:

| Setting | Value | Why |
| --- | --- | --- |
| `timeout`, `headerTimeout` | `false` | Loading a model on the first request, long thinking, and reading a 100K-token prompt are not cut off |
| `chunkTimeout` | 30 minutes | Only a stalled stream is treated as dead |
| Model `limit.input` | context − output (98,304 at 128K with 32K output) | The output already has room, so Kilo needs only a small margin below this |
| `compaction` | `auto: true`, `reserved: 4096`, `preserve_recent_tokens: 6000` | Compaction starts at `limit.input` − 4096 (94,208 at 128K) and keeps about 6K tokens of recent turns, so each compaction frees most of the window. Kilo ends a run at its fourth compaction in one prompt ("Compaction exhausted"), so this matters for long runs |
| `compaction` defaults | `threshold_percent: 75`, `prune: true`, `tail_turns: 1` | Set only when missing; your own values are kept |
| `tool_output` defaults | `max_lines: 500`, `max_bytes: 20480` | Longer command output goes to a file with a preview instead of into the context. Set only when missing |

Earlier versions wrote `keep.tokens` and `buffer` under `compaction`. Kilo never read them; registering again removes them.

Deploying a Strata model also registers its name and makes it Kilo's main model. Strata runs alone, so it is also Kilo's small model, and background tasks never stop it.

After registering, reload the VS Code window. A workspace with its own `opencode.json` must list `localdeploy` in `enabled_providers`.

## OpenCode

LocalDeploy writes the same provider to `~/.config/opencode/opencode.jsonc`. This repository's own [opencode.json](../opencode.json) uses only the standard names (`local/coder`, `local/fast`, ...) and defaults to `localdeploy/local/coder`, so a checkout works on any machine whose names are set up.

## Continue

LocalDeploy merges its names into `~/.continue/config.yaml` as `openai` models with `apiBase: http://127.0.0.1:8000/v1`: chat names get the chat, edit and apply roles, and embedding names (such as `local/embed`) the embed role, for codebase indexing. Entries pointing at the gateway are LocalDeploy's and are replaced on the next run; your other models and settings stay. The file is parsed and written as YAML, so comments in it are not kept (a backup is made first), and a file that is not valid YAML is left alone. Continue must be installed first. With `API_TOKEN` set, add `apiKey` to these entries yourself.

Checked with Continue 2.0.0 for VS Code and its CLI 1.5.47 (`cn -p ... --config ~/.continue/config.yaml`): a fresh install writes `models: []`, and the merged file answers through the gateway.

## Claude Code

Claude Code's global settings are not changed. Instead, `scripts/claude-local.ps1` starts one Claude Code session against the gateway, with:

- `ANTHROPIC_BASE_URL` set to the gateway;
- its model aliases (opus, sonnet, haiku) mapped to local names;
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` set to the model's real context window.

```powershell
.\scripts\claude-local.ps1 -p "Reply with OK"   # every argument goes to Claude Code
```

`LOCALDEPLOY_CLAUDE_MODEL` and `LOCALDEPLOY_CLAUDE_SMALL_MODEL` choose other names. When the main model runs alone (Strata), the helper model is the same name.

## Ollama-only apps

Set the app's Ollama host to `http://127.0.0.1:8000`. It sees the names (plus the models installed in Ollama) and can use any engine:

- **Names on Ollama:** requests are passed to Ollama unchanged.
- **Names on llama.cpp, Strata, vLLM or Afterimage:** requests are translated, including streaming, tool calls, images and thinking.

The `ollama` CLI itself works this way:

```powershell
$env:OLLAMA_HOST = "127.0.0.1:8000"
ollama list
ollama run local/coder "hello"
```

The Ollama-compatible API needs no token, so keep `API_TOKEN` unset if Ollama-only apps must connect (the gateway listens on 127.0.0.1 only by default).

## Other OpenAI-compatible apps

Use base URL `http://127.0.0.1:8000/v1` and any API key (or the LocalDeploy token when `API_TOKEN` is set: send it as `Authorization: Bearer`, `X-API-Token` or `x-api-key`). The names appear in `/v1/models`.

## Tool calling and limits

LocalDeploy never runs tools. The model proposes tool calls; the app runs them and sends the results back.

- **Names and Strata profiles:** requests pass through unchanged, with streaming, tools and `reasoning_content`.
- **Ollama profiles:** requests are translated to Ollama's native API, which is how each profile's own context size and options are applied.

Prompt text, tool definitions and tool history all count against the prompt limit; an oversized `max_tokens` is shortened, and the `X-LocalDeploy-Max-Tokens-Clamped` header says so. See [API_OPTIONS.md](API_OPTIONS.md).

## Keeping the gateway up (Windows)

`scripts/start-agent-gateway.ps1` starts Ollama and the gateway in the background and waits until both answer, without stopping anything already using the port. The optional VS Code extension in `integrations/vscode-gateway` runs that check when VS Code starts and retries if the gateway goes down:

```powershell
python integrations/vscode-gateway/build_vsix.py "$env:TEMP/localdeploy-gateway.vsix"
code --install-extension "$env:TEMP/localdeploy-gateway.vsix"
```

Set `localdeploy.gateway.scriptPath` in VS Code's user settings to the absolute path of `start-agent-gateway.ps1`.

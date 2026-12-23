# Connecting apps

Apps reach every model through one address and stable names. The gateway at `http://127.0.0.1:8000` speaks three protocols:

| Protocol | Base URL | Used by |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8000/v1` | Codex, Kilo Code, OpenCode, Continue, most SDKs and chat apps |
| Anthropic Messages | `http://127.0.0.1:8000` | Claude Code, Anthropic SDKs |
| Ollama | `http://127.0.0.1:8000` (as the Ollama host) | Apps that only support Ollama |

Ask for a **name** such as `local/coder`, `local/fast`, `local/vision`, `local/embed` or `local/rerank` (see [HUB.md](HUB.md)). The model behind a name can change without touching any app, and a name loads its model on the first request. Profile names from `config.json` keep working too.

In a terminal, one command connects an app to a running LocalDeploy:

```bash
localdeploy connect claude              # starts Claude Code with your models, for this session only
localdeploy connect codex               # the same for Codex
localdeploy connect opencode            # adds your models to OpenCode (also: kilo, continue)
```

`--model local/fast` picks another name, and what follows `--` goes to Claude Code or Codex: `localdeploy connect claude -- -p "Reply with OK"`.

The **Clients** page, or `POST /hub/clients/{id}/configure`, writes the settings below for you. It merges a `localdeploy` provider into each app's config and keeps the app's other providers. A backup is saved first, and nothing is written when nothing changed.

The **Test connection** button checks the selected name and asks the model for a short streaming reply through the gateway. The first request may take time while the model loads.

## Compatibility

| Client | Setup | Verification scope |
| --- | --- | --- |
| Kilo Code | Clients writes its provider configuration | Registration can be checked with the Kilo CLI; verify tool use with your model. |
| OpenCode | Clients writes a provider for detected v1 or v2 | v1 is supported by the existing integration; v2 configuration is covered by a local configuration test. Verify your installed version and tool use. |
| Continue | Clients writes `config.yaml` | Chat has been checked with Continue 2.0.0 and CLI 1.5.47. Agent mode requires a suitable tool-capable model. |
| Claude Code | `localdeploy connect claude`, or a session launcher from Clients | How it is started is tested. Verify chat and tools with your installed Claude Code version. |
| Codex | `localdeploy connect codex`, or a session launcher from Clients | How it is started and the shapes of its requests, tools and results are tested against Codex 0.149. Verify tool use with your model. |
| Open WebUI, Cline and SDKs | Copy the connection settings from Clients | OpenAI-compatible connection settings; verify the features your app needs. |

The gateway implements Chat Completions, a subset of Responses, Anthropic Messages and Ollama-compatible routes. Support for streaming, tool calls, and images depends on the selected engine and model. See [API options](API_OPTIONS.md).

## MCP tools in an agent

LocalDeploy supplies the model. The agent application connects to MCP servers, executes their tools according to its permissions, and returns tool results to the model. LocalDeploy does not execute those tools. An MCP server can contact external services independently of LocalDeploy's offline setting.

To try a local time tool with OpenCode:

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) so `uvx` is on your PATH. The first run downloads the time server.
2. Start LocalDeploy, create a name for a model that supports tool calling, and connect OpenCode on the Clients page.
3. Add the time server to OpenCode. In OpenCode v2, merge the following into `opencode.jsonc`:

```json
{"mcp":{"servers":{"time":{"type":"local","command":["uvx","mcp-server-time","--local-timezone=Etc/UTC"]}}}}
```

   In OpenCode v1, put `time` directly under `mcp`, without the `servers` level. Keep your existing provider and MCP entries.
4. Restart OpenCode and ask, “Use the time tool to tell me the current time in UTC.” The agent should call `get_current_time`, receive the result, and include it in its reply. If it does not, check the MCP connection in OpenCode and try a tool-capable model.

The same time server can be configured in [Claude Code](https://code.claude.com/docs/en/mcp) or [Continue agent mode](https://docs.continue.dev/customize/deep-dives/mcp). See the [time server documentation](https://github.com/modelcontextprotocol/servers/tree/main/src/time) for its tools and options.

### LocalDeploy's own MCP tools

LocalDeploy serves MCP tools at `http://127.0.0.1:8000/mcp` (streamable HTTP), so an agent can look up your models, what fits this machine and what is running. Nothing needs to be installed; the Clients page shows the address with a copy button. In Claude Code:

```bash
claude mcp add --transport http localdeploy http://127.0.0.1:8000/mcp
```

With `API_TOKEN` set, add `--header "X-API-Token: <token>"`. Other clients take the same URL as a streamable HTTP (remote) server.

For clients that launch a command over stdio instead, the command is `localdeploy mcp` (`localdeploy-mcp` is the same program); it reads a running gateway. For OpenCode v2:

```json
{"mcp":{"servers":{"localdeploy":{"type":"local","command":["localdeploy","mcp"]}}}}
```

Use the executable's full path if it is not on the client application's PATH. It finds the gateway on any port, also when LocalDeploy starts later. `LOCALDEPLOY_URL` (a loopback address) and `API_TOKEN` in its environment override that.

The tools:

| Tool | Answers |
| --- | --- |
| `status` | Is the gateway up, and which engines can it reach? |
| `list_models` | The names clients can call, such as `local/coder` (`detail=true` for every field) |
| `running_models` | What runs now, and the GPU and RAM budget left |
| `hardware` | GPUs and their memory, RAM, CPU, disk |
| `library` | Models already on this machine: size, quantization, what uses each (`detail=true` for paths and digests) |
| `search_models` | Search Hugging Face, the Ollama library, ModelScope, LM Studio's picks and the curated list |
| `recommend_models` | Models that fit this machine for a use case (coding, chat, vision, long, embed, rerank, fast) |
| `find_better_model` | Whether another model probably serves a name such as `local/coder` better on this machine |
| `check_fit` | Whether one GGUF file fits, from its header, before downloading it |
| `decide` | Ask a decision model a typed question about a text: each option's probability, without writing text |
| `get_and_run` | **Asks you first.** Downloads, sets up and starts a model |
| `start_model`, `stop_model` | **Ask you first.** Run or stop a model that is set up |
| `job_status` | Whether you have answered a request, and how far the work is |

When an agent wants to change something, the request appears on every page of LocalDeploy: what it does, how much it downloads and from whom, whether an engine is installed for it, which model would be stopped, which name it gets and what answered for that name before, and the reason the agent gives. Nothing happens until you answer: **Allow once**, **Always allow** for that kind of change, or **No**. If something changes while the request waits (another model would have to stop), the card changes too, and an answer to the old card does nothing. The tool waits 45 seconds for the answer; after that the agent tells you where to look and asks again with `job_status`. A request is gone after an hour, or when LocalDeploy restarts.

The Clients page has the rule for each kind of change: ask me (the default), always allow, or never. On a computer without a screen, `LOCALDEPLOY_MCP_ALLOW_CHANGES=true` in the gateway's environment (or the stdio server's) allows every kind that has no rule of its own. The reading tools are marked as such (`readOnlyHint`), so a client that asks before each tool can let them pass. This guards the tools, not the computer: an agent that may run commands can call LocalDeploy's HTTP API like any other program here, unless you set `API_TOKEN` and keep it from the agent.

Searches, recommendations and fit checks reach model catalogs through the gateway, so they follow its `OFFLINE` setting. If LocalDeploy is not running, the stdio tools say so. `ENABLE_MCP=false` removes the `/mcp` endpoint.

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

LocalDeploy writes the provider to `~/.config/opencode/opencode.jsonc`. It detects OpenCode v2 when its executable is on PATH and writes the v2 provider schema; otherwise it writes the v1 schema. The optional project configuration is created in the checkout when requested and uses the standard names available on that machine.

## Continue

LocalDeploy merges its names into `~/.continue/config.yaml` as `openai` models with `apiBase: http://127.0.0.1:8000/v1`: chat names get the chat, edit and apply roles, and embedding names (such as `local/embed`) the embed role, for codebase indexing. Entries pointing at the gateway are LocalDeploy's and are replaced on the next run; your other models and settings stay. The file is parsed and written as YAML, so comments in it are not kept (a backup is made first), and a file that is not valid YAML is left alone. Continue must be installed first. With `API_TOKEN` set, add `apiKey` to these entries yourself.

Checked with Continue 2.0.0 for VS Code and its CLI 1.5.47 (`cn -p ... --config ~/.continue/config.yaml`): a fresh install writes `models: []`, and the merged file answers through the gateway.

## Claude Code

`localdeploy connect claude` starts it with your models; Claude Code's global settings are not changed. Without the command, choose a model on the Clients page: it writes a launcher that does the same into the LocalDeploy data directory and shows a command to copy. The session has:

- `ANTHROPIC_BASE_URL` set to the gateway;
- its model aliases (opus, sonnet, haiku) mapped to local names;
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` set to the model's real context window.

Run the launcher's command in PowerShell on Windows or a shell on macOS and Linux; its arguments go to Claude Code. `LOCALDEPLOY_CLAUDE_MODEL` and `LOCALDEPLOY_CLAUDE_SMALL_MODEL` choose other names for it. When the main model runs alone (Strata), the helper model is the same name.

Give the model a context window of at least 32,768 tokens: the instructions and tools Claude Code sends with your first question take about 19,000. `connect` says so when the window is smaller.

## Codex

`localdeploy connect codex` starts Codex with your models and leaves `~/.codex` alone; the launcher from the Clients page does the same. It passes options for this session: a `localdeploy` provider on the Responses API, the model's name and its real context window. The tools of apps connected to a ChatGPT account are off for the session, because they add several hundred thousand characters to every request. Codex's own tools and your MCP servers work; `web_search` does not, since OpenAI runs it on its side.

Codex needs about 16,000 tokens for its first request, so 32,768 is the smallest useful window here too. `LOCALDEPLOY_CODEX_MODEL` chooses another name for the launcher.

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

Requests for names and for profiles take the same path: they pass through to the engine, with streaming, tools and `reasoning_content`, and what the deployment or the profile sets is used where the app says nothing.

Prompt text, tool definitions and tool history all count against the prompt limit; an oversized `max_tokens` is shortened, and the `X-LocalDeploy-Max-Tokens-Clamped` header says so. See [API_OPTIONS.md](API_OPTIONS.md).

## Keeping the gateway up (Windows)

`scripts/start-agent-gateway.ps1` starts Ollama and the gateway in the background and waits until both answer, without stopping anything already using the port. The optional VS Code extension in `integrations/vscode-gateway` runs that check when VS Code starts and retries if the gateway goes down:

```powershell
python integrations/vscode-gateway/build_vsix.py "$env:TEMP/localdeploy-gateway.vsix"
code --install-extension "$env:TEMP/localdeploy-gateway.vsix"
```

Set `localdeploy.gateway.scriptPath` in VS Code's user settings to the absolute path of `start-agent-gateway.ps1`.

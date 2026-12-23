# Terminal usage

Use these commands to find, run and check models, chat, or compare models without the browser.

Start the server first if it is not already running:

```powershell
.\run.ps1 -NoBrowser
```

On macOS or Linux, use `./run.sh --no-browser`.

## Model commands

`localdeploy <command>` talks to the running gateway (`localdeploy` with no command starts it). From a source checkout, run `.\scripts\ld.ps1 <command>` (Windows), `./scripts/ld <command>` (macOS/Linux), or `python -m localdeploy <command>`.

| Command | What it does |
| --- | --- |
| `localdeploy recommend coding` | The best models for this machine for a use case (`coding`, `chat`, `vision`, `long`, `fast`, `embed`, `rerank`), with a reason for each |
| `localdeploy pick coding [--client kilo]` | Download, deploy, name and check the best one in one go; optionally make it Kilo's default |
| `localdeploy search qwen3 --source ollama` | Search Hugging Face, the Ollama library, LM Studio's picks, Strata's catalog, llmfit's model list and the curated list |
| `localdeploy get <ref> --engine llamacpp --use-case embed` | Get and run one model: an Ollama tag, `hf:<repo>/<file>.gguf`, `strata:<catalog id>`, or a Hugging Face repo for vLLM |
| `localdeploy run local/coder "fix the failing test"` | Ask a name something (streamed); without a prompt, start it |
| `localdeploy chat [local/chat]` | A conversation in the terminal. `/new` starts over, `/bye` ends |
| `localdeploy status` | What is running, with VRAM and RAM |
| `localdeploy names` | Client-facing names and the deployments behind them |
| `localdeploy better local/coder` | Whether another model would probably serve that name better here |
| `localdeploy better local/coder --try <model>` | Set the other model up next to it and ask both the same questions; the name does not change |
| `localdeploy questions local/coder [--add "..." --expect "..."]` | The questions a name's models are compared on |
| `localdeploy use local/coder <deployment>` | Point a name at another deployment |
| `localdeploy undo local/coder` | Point it back at the one before |
| `localdeploy stop local/coder` | Stop the deployment behind a name |
| `localdeploy check local/fast` | One-minute speed and quality check |
| `localdeploy library [--unused]` | Every model on disk, what uses it, and its size |
| `localdeploy downloads` | The download queue |
| `localdeploy doctor [--fix all]` | Configuration problems, and their fixes |
| `localdeploy mcp` | LocalDeploy's MCP tools over stdio, for an [agent that starts a command](CLIENTS.md#localdeploys-own-mcp-tools) |

**For scripts and agents.** Every command except `mcp` takes `--json` and then prints the gateway's answer as JSON on stdout, with progress on stderr. A failure is one line on stderr and exit code 1.

**Finding the gateway.** A running gateway writes its address to `gateway.json` in LocalDeploy's data folder (`%LOCALAPPDATA%\LocalDeploy` on Windows, `~/.local/share/localdeploy` elsewhere), so these commands work on any port and with an API token. `LOCALDEPLOY_URL` and `API_TOKEN` override what it says.

## Tools that go away

`scripts\chat.ps1` with `chat_cli.py`, and `compare_models.py`, still work and are removed in 0.12. `localdeploy chat` and
`localdeploy run` replace the first, `localdeploy better local/chat --try <model>` the second.

## Calling the API by hand

`POST /v1/chat/completions` takes what OpenAI's API takes. This is enough:

```json
{"model": "local/chat", "messages": [{"role": "user", "content": "how are you"}]}
```

Swagger UI (`/docs`) lists every route and fills in placeholders; leave out the fields you do not need. Routes it shows struck
through are removed in 0.12, and [API.md](API.md) names what replaces each one.

Full request schema and limit rules: [API_OPTIONS.md](API_OPTIONS.md).

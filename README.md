<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/LocalDeploy/main/localdeploy/web/logo.svg" width="96" height="96" alt="LocalDeploy logo" />
</p>

<h1 align="center">LocalDeploy</h1>

<p align="center"><strong>Find the local AI models that fit your machine, run them in one click, and connect them to your tools.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/LocalDeploy/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/LocalDeploy/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/localdeploy/"><img src="https://img.shields.io/pypi/v/localdeploy.svg" alt="PyPI version" /></a>
  <a href="https://github.com/oney-erge/LocalDeploy/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" />
</p>

[![LocalDeploy searches every model source, shows which version fits the PC, gets and runs Qwen3.6 35B-A3B in one click, and streams an answer at 308 tokens per second.](https://raw.githubusercontent.com/oney-erge/LocalDeploy/main/docs/assets/hero.webp)](https://youtu.be/h2VFJcPMbJ0)

<p align="center"><a href="https://youtu.be/h2VFJcPMbJ0">Watch the 81-second video</a> · <a href="https://oneyerge.com/projects/localdeploy/">Project page</a></p>

LocalDeploy checks your GPU, RAM and disk to estimate which model files fit before
you download them. You can chat with a model on your computer and measure how fast
it answers. Your tools can use the same name, such as `local/chat`, even when you
switch the model behind it. Prompts and answers stay on your machine.

<a id="quick-start-your-first-model-in-5-steps"></a>

## Run your first model

With Python 3.11 or newer installed, open PowerShell on Windows or Terminal on
macOS or Linux. The first run needs an internet connection to download the model
and its runtime. You can use the downloaded model offline.

[![The five steps: install, start, Start a quick chat, Get & run, then chat with the model.](https://raw.githubusercontent.com/oney-erge/LocalDeploy/main/docs/assets/first-model.webp)](https://youtu.be/Kb5GZEjFCfU)

<p align="center"><a href="https://youtu.be/Kb5GZEjFCfU">Watch the 1-minute guide at full size</a></p>

1. Install LocalDeploy in your Python environment.

   ```bash
   pip install localdeploy
   ```

2. Start LocalDeploy and keep the terminal open while you use it. The command opens
   your browser and prints the address in the terminal.

   ```bash
   localdeploy
   ```

3. **On Home, click Start a quick chat.** It offers Qwen3.5 0.8B, a small model
   (about 740 MB including the file it uses to read images). For a model chosen for your machine and what
   you need, use **Pick the best model for me** instead.
4. **Click Get & run.** LocalDeploy downloads the model, installs llama.cpp if needed
   and starts the model on your computer.
5. When **Open Chat** appears, click it and type a message or select an example question.

To give it its own Python environment, use
`pipx install localdeploy` or `uv tool install localdeploy`. On Windows without Python,
download the [repository ZIP](https://github.com/oney-erge/LocalDeploy/archive/refs/heads/main.zip),
unzip it and double-click `run.bat` to start the installer. CPU-only machines can run smaller
models. Install Ollama if you want to use models from its library.

| Install method | How to start |
|---|---|
| From a Git checkout | Open the `LocalDeploy` folder and run `.\run.bat` on Windows, `./run.command` on macOS or `./run.sh` on Linux |
| Docker (Ollama included) | From the repository folder, run `docker compose up` and open http://localhost:8000/ui |
| Run with uv | `uvx localdeploy` |

[Installation](https://github.com/oney-erge/LocalDeploy/blob/main/docs/INSTALL.md) has the details, including the NVIDIA GPU in Docker.
If setup fails, [report an install problem](https://github.com/oney-erge/LocalDeploy/issues/new?template=bug_report.yml).

## What it does

- **Recommends what fits.** Pick a use case (coding agent, chat, vision, long
  documents, fast helper, embeddings, rerank) and get models ranked for this
  machine, with the exact quant, the memory it needs and the speed to expect.
- **Gets and runs in one click.** Download, deploy on the right engine, start,
  optionally run a speed and quality check,
  and give it a name.
- **Searches everywhere.** Hugging Face, the Ollama library, LM Studio's picks,
  ModelScope and a curated list, plus your own GGUF files and URLs. Open a result
  to see which of its quants fit before you download.
- **Runs several models at once.** A scheduler fits them into VRAM and RAM,
  unloads idle ones and restarts a crashed server. Engines: llama.cpp, Ollama,
  vLLM, [Strata](https://github.com/oney-erge/LocalDeploy/blob/main/docs/STRATA.md) for models larger than your GPU, and any
  OpenAI-compatible server you already run (LM Studio, Docker Model Runner, ...).
- **Shows how good it is.** Streaming chat with images and tools, two models side
  by side, benchmarks on your own questions, and live CPU, RAM, VRAM and tok/s.
- **Connects your tools.** One click adds the names to Kilo Code, OpenCode and
  Continue; Claude Code works through `/v1/messages`; every model on disk is in
  one library that says what uses it and what deleting it frees.

## Use it from your tools

The quick chat creates the name `local/chat` by default. With LocalDeploy still open,
try `localdeploy run local/chat "Hello"` in a second terminal: it finds LocalDeploy on
any port. An HTTP client needs the address the startup message shows. This Bash example
uses the default port.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "local/chat", "messages": [{"role": "user", "content": "Hello"}]}'
```

| API | Routes |
|---|---|
| OpenAI-compatible | `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/models` |
| Anthropic Messages | `/v1/messages` |
| Ollama-compatible | `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps` |
| Terminal | `localdeploy recommend coding`, `localdeploy run local/coder "hi"`, `localdeploy status` ([CLI](https://github.com/oney-erge/LocalDeploy/blob/main/docs/CLI.md)) |
| MCP, for agents | `/mcp`: your models, what fits this machine, what is running ([Clients](https://github.com/oney-erge/LocalDeploy/blob/main/docs/CLIENTS.md#localdeploys-own-mcp-tools)) |
| Everything the UI does | The control API, described at http://localhost:8000/docs |

A name loads its model on the first request, and you can point it at another
model later without touching any client ([Model hub](https://github.com/oney-erge/LocalDeploy/blob/main/docs/HUB.md)).

## Compared with Ollama or LM Studio

They run a model you already chose. LocalDeploy helps you choose it, runs it on
the engine that suits your hardware (Ollama is one of them), checks it on your
questions, and keeps your tools pointed at the right model as you change it.

## Privacy and safety

- Runs on your machine and talks only to engines on localhost. No telemetry.
- It goes online only for what you ask: model search, downloads, the llama.cpp
  build. `OFFLINE=true` blocks all of it.
- Fit estimates are guidance: drivers, context length and other apps on the GPU
  change real memory use. LocalDeploy records what it measured and adjusts.
- Keep it on localhost. `API_TOKEN` is a shared token, not internet-grade
  authentication. Tool calls go back to your app and are never executed by
  LocalDeploy. See [Security](https://github.com/oney-erge/LocalDeploy/blob/main/SECURITY.md).

## Documentation

| Guide | Use it for |
|---|---|
| [Installation](https://github.com/oney-erge/LocalDeploy/blob/main/docs/INSTALL.md) | Launchers, Docker, pip, and GPUs |
| [UI guide](https://github.com/oney-erge/LocalDeploy/blob/main/docs/UI.md) | Every page and what it calls |
| [Model hub](https://github.com/oney-erge/LocalDeploy/blob/main/docs/HUB.md) | Names, deployments, the library, Discover, the recommender |
| [Clients](https://github.com/oney-erge/LocalDeploy/blob/main/docs/CLIENTS.md) | Kilo Code, OpenCode, Continue, Claude Code and others |
| [API options](https://github.com/oney-erge/LocalDeploy/blob/main/docs/API_OPTIONS.md) | Request examples, including the decision API's small classifiers |
| [API reference](https://github.com/oney-erge/LocalDeploy/blob/main/docs/API.md) | Every route, generated from the code |
| [Models](https://github.com/oney-erge/LocalDeploy/blob/main/docs/MODELS.md) | Benchmark results and recommended profiles |
| [Architecture](https://github.com/oney-erge/LocalDeploy/blob/main/docs/ARCHITECTURE.md) | How it fits together |
| [Screenshots](https://github.com/oney-erge/LocalDeploy/blob/main/docs/SCREENSHOTS.md) | A tour of the UI |
| [Contributing](https://github.com/oney-erge/LocalDeploy/blob/main/CONTRIBUTING.md) | Development setup and checks |

MIT licensed. Built by [Oney Erge](https://oneyerge.com).

<!-- The MCP registry reads the next line on PyPI, to see that the package and server.json belong together. -->
<!-- mcp-name: io.github.oney-erge/localdeploy -->

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/LocalDeploy/main/localdeploy/web/logo.svg" width="96" height="96" alt="LocalDeploy logo" />
</p>

<h1 align="center">LocalDeploy</h1>

<p align="center"><strong>Find the local AI models that fit your machine, run them in one click, and connect them to your tools.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/LocalDeploy/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/LocalDeploy/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/localdeploy/"><img src="https://img.shields.io/pypi/v/localdeploy.svg" alt="PyPI version" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" />
</p>

[![LocalDeploy searches every model source, shows which version fits the PC, gets and runs Qwen3.6 35B-A3B in one click, and streams an answer at 308 tokens per second.](docs/assets/hero.webp)](https://youtu.be/h2VFJcPMbJ0)

<p align="center"><a href="https://youtu.be/h2VFJcPMbJ0">Watch the 81-second video</a></p>

Which model, which quant, which engine, and will it fit? LocalDeploy reads your
GPU, RAM and disk, recommends models that fit, then downloads, runs and measures
them on your machine. Your tools reach them under names that never change, such
as `local/coder`, through OpenAI, Anthropic and Ollama-compatible APIs.
Everything runs locally: no cloud inference, no telemetry.

## Quick start

```bash
pip install localdeploy
localdeploy                 # opens http://localhost:8000/ui
```

LocalDeploy pins its dependencies. To keep it apart from your other Python projects, install it with
`pipx install localdeploy` or `uv tool install localdeploy` instead.

On Home, select Chat, choose **Pick the best model for me**, review the download,
and select **Get & run**. Open Chat and try “Hello, what can you help me with?”
The welcome page can install llama.cpp for your GPU or CPU. Ollama is needed
for models pulled from the Ollama library. CPU-only machines can run smaller
models, though responses may be slower. Other ways in:

| | |
|---|---|
| Windows, macOS, Linux without Python set up | `git clone https://github.com/oney-erge/LocalDeploy.git`, then `run.bat`, `./run.command` or `./run.sh` |
| Docker (Ollama included) | `docker compose up`, then open http://localhost:8000/ui |
| Run with uv | `uvx localdeploy` |

[Installation](docs/INSTALL.md) has the details, including the NVIDIA GPU in Docker.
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
  vLLM, [Strata](docs/STRATA.md) for models larger than your GPU, and any
  OpenAI-compatible server you already run (LM Studio, Docker Model Runner, ...).
- **Shows how good it is.** Streaming chat with images and tools, two models side
  by side, benchmarks on your own questions, and live CPU, RAM, VRAM and tok/s.
- **Connects your tools.** One click adds the names to Kilo Code, OpenCode and
  Continue; Claude Code works through `/v1/messages`; every model on disk is in
  one library that says what uses it and what deleting it frees.

## Use it from your tools

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "local/coder", "messages": [{"role": "user", "content": "Hello"}]}'
```

| API | Routes |
|---|---|
| OpenAI-compatible | `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/v1/models` |
| Anthropic Messages | `/v1/messages` |
| Ollama-compatible | `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps` |
| Terminal | `localdeploy recommend coding`, `localdeploy run local/coder "hi"`, `localdeploy status` ([CLI](docs/CLI.md)) |
| MCP, for agents | `/mcp`: your models, what fits this machine, what is running ([Clients](docs/CLIENTS.md#localdeploys-own-mcp-tools)) |
| Everything the UI does | The control API, described at http://localhost:8000/docs |

A name loads its model on the first request, and you can point it at another
model later without touching any client ([Model hub](docs/HUB.md)).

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
  LocalDeploy. See [Security](SECURITY.md).

## Documentation

| Guide | Use it for |
|---|---|
| [Installation](docs/INSTALL.md) | Launchers, Docker, pip, and GPUs |
| [UI guide](docs/UI.md) | Every page and what it calls |
| [Model hub](docs/HUB.md) | Names, deployments, the library, Discover, the recommender |
| [Clients](docs/CLIENTS.md) | Kilo Code, OpenCode, Continue, Claude Code and others |
| [API options](docs/API_OPTIONS.md) | Request examples, including the decision API's small classifiers |
| [API reference](docs/API.md) | Every route, generated from the code |
| [Models](docs/MODELS.md) | Benchmark results and recommended profiles |
| [Architecture](docs/ARCHITECTURE.md) | How it fits together |
| [Screenshots](docs/SCREENSHOTS.md) | A tour of the UI |
| [Contributing](CONTRIBUTING.md) | Development setup and checks |

MIT licensed. Built by [Oney Erge](https://oneyerge.com).

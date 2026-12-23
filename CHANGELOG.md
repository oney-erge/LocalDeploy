# Changelog

All notable changes to this project should be documented here.

## Unreleased

### Is there something better?

- **Find out whether a newer model is worth it, for one name, on your machine.** Next to each name on Run, or with
  `localdeploy better local/coder`: LocalDeploy ranks the model you use with the ones that fit, sets another one up next to it
  and asks both the same questions. You see which answers were better, how fast each model writes and how much memory it
  takes. Your apps keep the old model until you switch, with one click, and one click goes back.
- **Your own questions decide.** Save them on that page, or with the bookmark next to a message in Chat, pictures included.
  Give an expected text and the answer is graded; otherwise you choose the better one before you see which model wrote it.
- **Going back works for every name**, whatever changed it: `localdeploy undo local/coder`, or the arrow next to the name.
- **Agents can ask too:** the MCP tool `find_better_model`. It only reads.
- **Compare and the quantization check** loaded two large models again for every question when they did not fit together, and
  let Ollama models think although every other check switches that off. Each model now answers all questions in one go, the
  same way everywhere.
- **Two files with long, similar names** could get the same deployment, so that getting the second replaced the first.

### How good are the estimates?

- **Benchmark has an Estimates page:** the memory and speed LocalDeploy expected of each model, next to what was measured when
  it ran on your computer. You can save the numbers as a file and attach it to a report on GitHub, which is how estimates
  get better for computers like yours. The file has no names, paths or prompts, and LocalDeploy sends nothing.

### Agents ask before they change something

- **An agent can now ask to download, start or stop a model, and you decide in LocalDeploy.** The request shows on every page,
  with the download's size and source, the name that would use another model, and what would be stopped. Allow it once,
  always allow that kind, or say no; the agent gets the answer. The Clients page has the rules: ask me, always allow, never.
  Before, these tools existed only with `LOCALDEPLOY_MCP_ALLOW_CHANGES=true`, and then nobody was asked. That setting still
  works, for a computer without a screen.
- **The tools that only read say so** (`readOnlyHint`), so an agent's own permission question can be limited to the others.
- **`localdeploy mcp`** starts the MCP tools for an agent that launches a command, so `uvx localdeploy mcp` works without
  installing anything first. `localdeploy-mcp` stays. A release now also enters LocalDeploy in the MCP registry, where
  agents and their apps look for servers.

### Coding agents

- **`localdeploy connect claude`** (or `codex`, `opencode`, `kilo`, `continue`) puts your models into a coding agent with one
  command. Claude Code and Codex are started with them for one session, and their own settings stay as they are.
- **Codex** is on the Clients page. Its grouped tools, its history and its tool results now survive the way to a local model
  and back. The tools of apps connected to a ChatGPT account are left out: they can add hundreds of thousands of characters
  to every request.
- **A context window too small for an agent** is said before it starts: Claude Code and Codex send 16,000 to 19,000 tokens
  before your first word.

### Ollama

- **A model runs with the context window you set.** Ollama takes no context with a request on its OpenAI and Anthropic APIs,
  so a deployment set to 32,768 tokens ran with Ollama's own default (4,096 in our test) and refused a longer prompt, such as
  a coding agent's first message. LocalDeploy now gives such a deployment a tag of its own in Ollama, which shares the
  model's files. A repeat penalty works the same way.
- **Two models made from the same files** (your own Modelfile on a model you also use) no longer wait for each other.
- **Apps that speak Ollama's API get what other apps get.** Everything else in the gateway stood still while a model was loading
  for one of them; a model could be replaced in the middle of its answer; the request limits and the Monitor's log did
  not know about these requests; and a problem was an unexplained error 500.

### Older routes

- **30 routes that newer ones replace are marked and go away in 0.12**, among them `/chat`, `/vision`, `/models/serve` and
  `/system/recommend`. They still work. Their answers say what to use instead, the [API reference](docs/API.md) lists every
  replacement, and Doctor names the program that still calls one, so you see it before you update. The routes that
  [other programs can rely on](docs/API_OPTIONS.md#stable-for-other-programs) stay.
- **`localdeploy chat`** is a conversation in the terminal. It replaces `scripts\chat.ps1`, which goes away in 0.12 as well, like
  `compare_models.py`, which `localdeploy better` replaces.
- **The examples** use `/v1/chat/completions`.

### Requests

- **A request that names no model works after Get & run.** It was answered with "No model profiles configured yet", although
  `local/chat` was there: only an older profile could be the default.
- **A server that is not running is said at once.** On Windows, embeddings, `/chat`, Ollama's API and your own servers took 4.6 to
  6 seconds to say so, because Windows repeats a refused connection. They now take 0.03 to 0.25 seconds.
- **`OFFLINE=true` is checked in the one place that sends requests to the internet**, no longer by each feature that does.

### Logs

- **The log of a model's server no longer grows without end.** One had reached 695 MB. At a start, a log above 20 MB becomes
  `<name>.old.log`, in place of the one before.

### Profiles

- **Profiles take the same path as names, on every engine.** They had one of their own. For llama.cpp and servers you run
  yourself it dropped pictures without saying so (the model answered without having seen them), sent a whole conversation as
  one message, ignored `think`, and held a streamed answer back until it was complete. For Ollama it reported an answer cut
  off at the token limit as finished, and could not stream on the Anthropic API.
- **The Anthropic API works with every engine**, also for names on vLLM or on a server of your own, which answered "501".
- **Structured output is more often right.** With `response_format`, engines force the shape of the answer without telling the
  model about it. LocalDeploy now shows the model the schema, for every name and profile; only llama.cpp profiles got a
  description before. On a small test (16 questions, Qwen3.5 0.8B) that raised the correct answers from 6 to 12.
  `{"type": "text"}` no longer asks for JSON.
- **A conversation that is too long is reported in the words agents know**, for names too, so they shorten it and go on.
- **Ollama profiles, what is different:** a request's `context_limit`, `keep_alive` and `repeat_penalty` no longer change how
  the model runs on the OpenAI API (the profile's values do; `/chat` still takes them), a `max_tokens` above the profile's
  limit is shortened instead of refused, and answers no longer carry a `localdeploy` block.
- **A limit on the length of answers also holds for a request that names none.** `GLOBAL_MAX_OUTPUT_TOKENS` only shortened
  what a client asked for.

### Installing

- **LocalDeploy installs next to other Python packages.** It asked for one exact version of each dependency, which clashed with
  anything else in the environment. It now accepts ranges, and CI runs the tests with the oldest, the exact and the newest
  versions. The launchers and the Docker image keep the exact versions of `requirements.txt`.

### For programs that use LocalDeploy

- **A list of stable answers** (docs/API_OPTIONS.md, "Stable for other programs"), each checked by a test.
- **Names can be chosen and stopped like profiles.** `/v1/models` now says for names such as `local/vision` which engine and
  model serve them and whether they take images, and `/models/stop` accepts them. A program that looks for a vision model
  found only profiles before.

## 0.10.0 - 2026-12-23

The first run works on a busy machine. LocalDeploy reads the machine once instead of starting helper programs for every page,
recommends a model even while other programs hold the memory, and its command line finds it on any port. Nothing to do when
upgrading: files older versions wrote into the installed package are moved to the home folder at the first start.

### Faster, and one answer about this machine

- **Pages answer in a fraction of a second.** GPU, memory and port facts come from one place (`localdeploy.machine`),
  read from the drivers' own libraries instead of by starting `nvidia-smi` or PowerShell for every request. Measured on
  Windows with an RTX 3080 laptop: Home's 30 seconds of polling started 28 helper processes and now starts none;
  the hardware page went from 2.1 s to 0.03 s, engines from 2.5 s to 0.2 s, a repeated recommendation from 5.2 s to
  0.2 s, and the gateway is ready in about 3 s after the first start instead of 7.
- **A program that is not running no longer costs 2 seconds** each time LocalDeploy looks for it: Windows retries a refused
  local connection, and LocalDeploy now asks it not to.
- **Starting LocalDeploy no longer starts WSL.** On Windows with WSL installed, looking for vLLM and Afterimage booted its
  virtual machine at every start, which takes gigabytes of RAM. LocalDeploy now asks only a WSL that is already running and
  otherwise repeats what it saw last time; Settings has **Look in WSL**. When Docker Desktop's own distribution is the
  default, which cannot run these engines, the next one is used.
- **Model files are read once.** What LocalDeploy learns from a GGUF header is kept across restarts.
- **Laptops with integrated graphics:** the card with its own memory is always the one models are planned for. Free RAM
  behind Intel or AMD integrated graphics could outrank it, and a 14 GB model "fit" an 8 GB card.

### Coding agents

- **Claude Code, OpenCode and Kilo work on a default install.** A limit of 20,000 characters, made for short questions, refused
  their first message ("Prompt is too large": Claude Code sends 67,000 before you type anything), and answers were cut off at
  2,048 tokens. The model's context window is the limit now. If your `.env` still has the old values, Setup check offers to
  remove them; a limit you set yourself still applies, and the message names it.
- **Claude Code and Codex work with models that take one system message.** Both send more than one, and Qwen3.5 and other
  models answered "System message must be at the beginning". The ones that open a conversation are now joined, and a later
  one is handed over inside the user's turn at its place, for every engine and API.

### Recommendations

- **Every use case gets an answer while other programs are open.** With an image generator holding 5 GB of GPU memory, coding,
  vision, long and fast returned nothing. A model that fits now comes first; one that would fit says how much memory is
  missing and which program holds it, in Discover, Home, the command line and MCP. A stronger model that is only out of
  reach for that reason is named too. A start refused for lack of memory names the program as well.
- **Speed predictions use the card's real memory bandwidth**, as its driver reports it. A laptop RTX 3080 was counted as
  the desktop card, which doubled its predicted speed.
- **A model planned for the CPU stays off the GPU.** With the GPU full, LocalDeploy said a small model "runs on the CPU", but
  llama.cpp then placed it by its own margin and took 1 GB of the 1.3 GB left. A start now follows the plan: nothing on the GPU,
  or, when part of the model fits, the memory you keep free for other programs stays free.
- **A model you have used before still starts on a busy PC.** After its first start LocalDeploy knew its measured GPU memory and
  refused it whenever that was not free, although it would have run on the CPU.
- **Ollama is started when a model needs it**, instead of asking you to start it and try again.

### Command line and other local tools

- **LocalDeploy is found on any port.** The running gateway writes its address to `gateway.json` in its data folder, and the
  command line and `localdeploy-mcp` read it. When another program held port 8000 and LocalDeploy moved to 8001, both
  said it was not running. An API token is found the same way, by a file only you can read.
- **Every command takes `--json`**, for scripts and agents: the answer on stdout, progress on stderr, exit code 1 on failure.
- **Failures are one readable line.** With an API token set, `localdeploy status` ended in `KeyError: 'budget'`; `localdeploy names`
  in a Windows pipe ended in `UnicodeEncodeError`; a model that could not start printed a Python traceback; an unknown name was
  sent on as if it were a deployment. Hints name `localdeploy`, not a script only a source checkout has.
- **Starting LocalDeploy twice opens the running one** instead of a second gateway managing the same models.
- **Nothing is written into the installed package.** Hub logs, quality reports and your own Strata catalog went into
  site-packages, where an upgrade loses them. They now live in the home folder, and the catalog and reports are moved there.

### Memory estimates

- **Check fit compares context lengths:** Discover shows what the same file needs at different contexts, and Run shows the
  GPU, context and launch settings behind each measurement. Models with a sliding window (GPT-OSS, Gemma) are no longer
  charged a full cache for every layer: 418 instead of 816 MiB for GPT-OSS 20B at 32K (#153).
- **Models that run on the CPU count their compute buffers** as RAM, so one that barely "fit" is no longer started into
  a shortage (#148).

### Fixes

- **Installers refuse to clean up through links.** An unfinished `.venv` that is a link or junction is left alone, so what it
  points to is never deleted (#157).
- **Strata from an installed package** reads `.env` in the home folder; it looked in site-packages.
- **Pick the best model for me and Discover no longer demote the best model while another one is loaded:** the
  ranking used only the memory free at that moment, so with an idle model holding GPU memory, Qwen3.8 27B "did not
  fit" on an RTX 5090 and an 8B model came first. Memory held by models LocalDeploy can unload (its own deployments,
  every model loaded in Ollama, a running Strata) now counts as available, as it does when a model is started.
- **MCP SDK 2:** LocalDeploy's MCP server (`/mcp` on the gateway and `localdeploy-mcp`) runs on `mcp` 2.3, where
  FastMCP became MCPServer; `mcp` 1 still works. With `mcp` 2 a tool that failed (LocalDeploy not running, a refused
  operation) gave the agent no answer at all over stdio; every failure now reaches it as a readable error.
  `httpx`, which LocalDeploy's MCP code uses and `mcp` 1 used to bring along, is now a direct requirement.
- **Chat without a model** offers Start a quick chat (it opens the quick chat on Home), not only Discover and Library.
- **Get & run's next step stays under the pointer:** when the model was ready, Get & run's button left and Close slid
  into its place; Open Chat (or Try it) now takes that place.
- **No double llama.cpp notice:** on a first start, Setup check repeated the welcome card's "llama.cpp is not installed"
  for the few seconds the engines were still being checked.

## 0.9.0 - 2026-12-06

Decision models and routers in the hub, research-backed speed-ups, and a first model for someone new to local
AI. Includes 0.8.1, which was not published on its own.

### A first model for someone new to all this

- **Start a quick chat** offers Qwen3.5 0.8B (0.7 GB with its vision projector) instead of SmolLM2 135M, which
  answered "what can you help me with?" as if it were a mental-health helpline. It answers without a thinking step
  (`--reasoning off`, a new llama.cpp deployment setting `reasoning`), so the first answer comes at once even on a CPU;
  Chat's Reasoning switch still turns thinking on for a message.
- **Start anyway:** a model that fit in free RAM but not in the RAM LocalDeploy keeps free for other programs was
  refused with "lower hub.budget.ram_reserve_mb in config.json" (a 0.5 GB model, with 5.4 GB free and 6 GB kept).
  Get & run now says how much is free and offers Start anyway, which lets that model use the reserve down to 1 GB
  (`use_reserve` on the deployment, so it also starts later); the message points to Settings, Memory budget.
- **Get & run in plain words:** the download size, memory and speed first; the file, engine, context, the name apps
  use and the speed check under Details. It says the first model also installs llama.cpp (15 to 40 MB, or 650 to
  850 MB with NVIDIA GPU support). The job is named after the model, its log stays folded, the engine download reads
  "the llama.cpp engine (CUDA build, part 1 of 2)" instead of archive names, and Open Chat is a button.
- **Welcome and Chat:** the welcome card says models run on this computer, stay private and work offline, and that the
  engine installs itself with the first model; its picker starts on Chat. An empty chat says the same and offers three
  example questions to click.
- **Launchers:** `run.bat` and `run.sh` said Ollama was required to serve models; it is optional (llama.cpp runs
  Hugging Face models), and Enter skips it. `localdeploy` says to keep its window open and how to stop it.
- **Search** lists models named like the query first: "llama" started with Qwen3.8 27B, whose description mentions
  llama.cpp.
- **Measured memory is the model's own:** a start was measured as the change in the whole GPU's use, which counted
  whatever other programs allocated or freed meanwhile. On a shared GPU a 0.6B model measured 0.9 GB where its
  process held 1.9 GB, and a 0.8B one 4.4 GB; Check fit then showed that number. llama.cpp's footprint is now its
  process's own GPU memory (Windows' GPU performance counters, since nvidia-smi says N/A there; nvidia-smi elsewhere).
- **A closed LocalDeploy no longer leaves models in memory:** its servers keep running when it exits, so the next
  start adopts them, but with LocalDeploy gone nothing unloaded them. A llama.cpp server now unloads its model five
  minutes after LocalDeploy's idle limit (`--sleep-idle-seconds`; 2.7 GB of GPU memory down to 0.5 GB for a 0.6B
  model) and reloads it on the next request (0.5 s).
- **Dialogs stay put:** they sat in the middle of the screen, so Get & run's dialog moved up and down as its progress
  and log appeared and as its notes changed. Dialogs now open near the top and grow downwards; a pick carries its
  vision projector's size (and the quick chat knows its own), so the download size no longer changes once shown; the
  note about installing llama.cpp stays for the whole download.
- **README:** a five-step quick start with an animated guide (install, start, Start a quick chat, Get & run, chat), and
  the ZIP and `run.bat` route for Windows without Python. `scripts/journey.py --story guide` records that guide.

### Decision models in the hub

- **Discover has a Decision use case**: the d3 family from vLLM Semantic Router (Apache-2.0), with where each runs on
  this machine and about how long it takes to answer. **Get & run** downloads one, runs it on the CPU or the GPU
  (**Auto** puts models up to 1.5B parameters on the CPU), names it `local/router` and asks it a test question. For
  d3-lite it makes Q4_K_M once from the BF16 file with llama.cpp's `llama-quantize`.
- Decision models are llama.cpp deployments of kind `decision`. On the CPU one gets half the physical cores (2 to 8),
  holds no GPU memory, stays loaded, and runs next to the language models, even next to Strata, which otherwise runs
  alone.
- `POST /v1/systemone` answers for hub names such as `local/router`, and without a model uses the hub's decision name
  when no decision profile is set up. Chat on a decision name is refused with a clear message.
- **Decide** page: ask a typed question (a choice, yes or no, or a score) and see each option's probability and the
  answer time, with presets for routing, reasoning and prompt-injection checks. MCP clients get a `decide` tool.

### Routers (local/auto)

- **One name for all your models:** a router sends each request to the right local model, chosen by a decision model
  from the newest user turn; when it is not sure enough, the fallback answers. Images go to the image model without
  asking. Works on every chat API, with streaming and tools, and appears in `/v1/models`, `/api/tags` and the
  configurations LocalDeploy writes for OpenCode, Kilo and Continue.
- A conversation stays on its model (it keeps its prompt cache), tool results never trigger a decision, and the same
  text is decided once. Responses say where they went (`X-LocalDeploy-Routed-To` and the option, confidence and
  reason).
- **Extra signals** in the same decision step: `reasoning` turns thinking on only for messages that need it, and a
  `guard` flags or blocks messages that try to override the assistant's instructions.
- vLLM serves decision checkpoints (kind `decision`) on the GPU.
- **Search for decision models:** Discover's search with **Use: Decision** finds Hugging Face repositories tagged
  `decision-model`, beyond the curated d3 entries.
- **Routing page:** create `local/auto` from a suggestion built from your names, test it on sample messages before
  saving, see requests per target, and evaluate the decision model on a labeled file (accuracy, calibration, and how
  many messages each confidence threshold settles alone).

### Speed-ups from inference research

- **Speed-ups** on a llama.cpp or vLLM deployment lists techniques from inference research, each a switch, with its
  evidence and its last measured effect here: speculative decoding (MTP, n-gram, a draft model of the same family
  found in the library, and EAGLE-3 or DFlash drafts as experimental), KV cache quantization (q8_0, q4_0; FP8 and
  TurboQuant as experimental where the build has them), prompt reuse, direct I/O loading, flash attention, parallel
  slots; for vLLM prefix caching, FP8 KV, n-gram speculation, sleep mode and the Run:ai Model Streamer.
- **Tune** tries every available technique that is off, and keeps a lossy one (it can change answers) only when the
  quick quality check does not drop by more than 0.05. It also measures how fast an agent's second turn reads a long
  shared prompt. vLLM deployments can be tuned too.
- A sleeping vLLM model keeps its weights in RAM (level 1) only when RAM can hold them, and otherwise sleeps at level
  2. An opt-in warm page cache reads recently used stopped models into the OS file cache while the gateway is idle.

### Fixes

- **Small models fit small machines:** the memory estimate counted a CUDA context and up to 1 GB of process memory on
  machines without a discrete GPU, so a 135M model "needed" about 2 GB on a CPU-only machine and could be refused on
  an 8 GB Mac. It now counts the GPU runtime only where there is one, from measurements of llama.cpp's CPU and CUDA
  builds; estimates for NVIDIA and AMD GPUs are unchanged.
- **Stop stops the model:** when a client went away mid-answer (Stop in Chat, a closed agent), the gateway left the
  engine's stream to Python's garbage collector, so llama.cpp could keep generating for nobody: in one case it
  generated 160,000 tokens of an abandoned answer, held its only slot for minutes, and could not be stopped because the
  request still counted as running. Streamed answers now close the engine's connection as soon as the client leaves.
- **Get & run uses the context the fit check showed:** a llama.cpp chat model started without a context took the
  model's whole trained context (262K for Qwen3.5) and 3.9 GB of GPU memory where Check fit had shown 1.5 GB. It now
  gets the use case's context (16K for chat), at most what the model was trained for; a context set on the deployment
  stays.
- **Routers everywhere a model can be chosen:** Chat lists `local/auto` and shows which model answered each message
  ("via local/fast"); Clients' Test connection routes through it instead of reporting the name as unavailable; testing
  a router on the Routing page shows what its guard (passes, flagged, blocked) and reasoning signals would do.
- **First run:** a browser that opens the gateway's address lands on the web UI (Ollama clients still get the
  heartbeat); Setup check follows a fix that runs as a job (installing llama.cpp) under its issue, and refreshes when it
  ends; downloads show how far they are ("212 MB of 533 MB · 1.8 MB/s · about 3 min left"); Get & run counts the
  vision projector it downloads with a chat model; a page left open across an update reloads once instead of failing to
  load, and a page error offers Reload.
- **Benchmark tests the models from Get & run:** the graded suites only knew config profiles, so a new user's Run
  ended with "No profiles selected". Model names (local/chat) are listed and tested through the OpenAI-compatible API.
  Speed and Time per test showed "–" on every run: the page read fields the server never sent. Quick check and Compare
  show the names, not only deployment ids.
- **Thinking off reaches Ollama models:** Ollama ignores llama.cpp's switch (`chat_template_kwargs`), so the quick check
  scored an Ollama model 0% (its answers went into reasoning) and a router's reasoning signal could not turn thinking
  off. The hub now adds Ollama's own `reasoning_effort: "none"`.
- **Ollama downloads:** one progress bar for the whole model, with speed and time left, instead of one per layer
  named by its digest. Tags that need Apple's MLX runtime (`-mlx`, `-nvfp4`, `-mxfp8`) are offered only on Apple
  Silicon: elsewhere Ollama refuses them.
- Deleting a deployment asks in the app's own dialog and says that its names go too.
- **Install docs:** decision models from Discover need nothing extra; `requirements-decision.txt` (PyTorch, about
  4.5 GB) is only for the older d1 and Laya adapters.
- **Pick the best model is fast and says what it is doing:** a first pick took about 20 to 30 s behind a bare spinner,
  and 7 s once cached. It no longer asks every engine what is loaded (Strata's CLI took seconds per call), skips
  decoding tokenizer vocabularies in GGUF headers (12 s of it), and reads library pages and model headers side by
  side: about 8 s the first time and under a second after. The spinner says what it reads and counts the seconds.
- **"Speed" picks fast models:** speed counted in full from 60 tok/s, so every model past it tied and the largest won
  ("Chat, Speed" offered a 17.7 GB model, or a 22.6 GB one at 64 tok/s). Speed now counts up to 300 tok/s; it picks
  Qwen3.5 2B on an RTX 5090. Balanced and Quality are unchanged.
- **Memory reserve in Settings:** what LocalDeploy keeps free on the GPU and in RAM is set on the Memory budget card,
  with Use defaults (`POST /hub/budget`; it was `config.json` only).
- **Cancel stops the download:** cancelling Get & run left the download running to the end in the background, and an
  Ollama pull's connection stayed open, so Ollama kept downloading a cancelled model. The download is now paused (Get &
  run again resumes it) and the pull ends at once; streamed answers from the control API stop their work when the
  browser leaves.
- **Discover:** a family on the Ollama library shows its size range (0.8B-122B for qwen3.5, not 122B) and counts as a
  fast helper when it has a small member; Ollama sizes get the same quick fit guess from their size as Hugging Face
  files; on a machine without a GPU the guess says "on CPU" instead of "unknown".
- When Ollama is not running, a status check gave up after 2 s (Windows retries the connection); it now does after
  half a second. The connection indicator notices a stopped LocalDeploy within 5 s, and a page that cannot load
  because LocalDeploy stopped or was updated says so in plain words.
- **Small chat models without Ollama:** the small curated chat models (Qwen3.5 2B, 4B and 9B) came only as Ollama
  tags, so a machine without Ollama was offered a 22 GB llama.cpp model for "Chat, Speed". They now also come as
  GGUF files that run in the llama.cpp LocalDeploy installs; a machine without Ollama gets Qwen3.5 2B (1.3 GB).
- **Speed predictions for mixture-of-experts models:** the multi-token-prediction gain was applied to every llama.cpp
  model with MTP layers, so Qwen3.6 35B-A3B was predicted at 530 tok/s and beat small dense models on Speed. It now
  applies to dense models only (230 tok/s for that model).
- **The vision projector counts before it is downloaded:** a pick on Home showed only the model file as its download
  (1.3 GB for Qwen3.5 2B, which brings a 671 MB vision projector) and left the projector out of its memory estimate
  until it was on disk (6.5 GB of GPU memory for Qwen3.5 9B, 7.6 GB with it). Both now count it, as the fit check
  does once the files are there.
- **Phone widths:** the Library is a list of cards below 1024 px (its table needed 1,100 px), and the Setup check's
  fix buttons wrap their text instead of pushing the Home page wider than a 320 px screen.
- **Install docs:** LocalDeploy pins its dependencies, so the README and INSTALL.md suggest `pipx install localdeploy`
  or `uv tool install localdeploy` to keep it apart from other Python projects.

## 0.8.1

Not published on its own: these changes ship in 0.9.0.

### MCP for agents

- **LocalDeploy serves MCP tools at `/mcp`** (streamable HTTP), so an agent connects with one URL and nothing to
  install: `claude mcp add --transport http localdeploy http://127.0.0.1:8000/mcp`. The Clients page shows the address
  and the command. `localdeploy-mcp` serves the same tools over stdio for clients that launch a command.
- Eight read-only tools: `status`, `list_models`, `running_models`, `hardware`, `library`, `search_models`,
  `recommend_models` and `check_fit`. `list_models` and `library` answer in a short form by default (`detail=true` for
  every field). With `LOCALDEPLOY_MCP_ALLOW_CHANGES=true`, `get_and_run`, `start_model`, `stop_model` and `job_status`
  let an agent download, start and stop models; they are off by default.
- `/mcp` follows `API_TOKEN` like every route, answers only requests addressed to this machine (or the bound
  `API_HOST`), and refuses browser pages from other origins. `ENABLE_MCP=false` removes it. The `mcp` package is now a
  dependency; `pip install "localdeploy[mcp]"` still works.

### Clients and first run

- **Start a quick chat:** the first-run screen can get and run a small starter model (SmolLM2 135M) to try the setup.
- Client setup selects an available Claude Code model and writes OpenCode v2 configuration when OpenCode 2 is
  installed: it adds LocalDeploy to an existing `enabled_providers` list, removes a stale `apiKey` once `API_TOKEN` is
  off, and repoints a `small_model` that names a removed model. The macOS and Linux Claude Code launcher falls back to
  the binary bundled with the VS Code extension.
- **Test connection** streams a short reply from the chosen name. It no longer freezes the gateway while the model
  loads, gives reasoning models room to answer and accepts a reply that is only reasoning, names the model it tested,
  and clears an old result when another model is picked.

### API fixes

- `/vision` no longer blocks every other request while a model answers.
- **Responses API through names:** parallel function calls form one assistant turn; streaming reports token usage
  (`input_tokens` was 0); the model is named as `/v1/chat/completions` names it; a reasoning model that runs out of
  tokens before answering gets the API's `incomplete` result (`max_output_tokens`) instead of an error; empty and
  malformed engine answers are reported instead of crashing. Hub names work with the Responses API, including
  streaming and tool calls.
- Recommendations distinguish an installed Ollama binary from a running Ollama service.
- Fixed an import race that made CI's offline self-test fail now and then: a thread that imported the app while it
  was loading could receive an empty module.

### Repository

- Removed leftovers: a committed copy of the generated Claude Code launcher, the old `start.bat` / `start.command`
  launchers (use `run.bat` / `run.command`), the old social card and its script, and a comparison of 0.6.3 with llmfit
  (now one of LocalDeploy's own catalog sources). The lifecycle notes moved into docs/ARCHITECTURE.md.
- The README shows the new animation and links the launch video.

## 0.8.0

### Launch fixes

- Recommendations account for available memory and disk space, identify engine prerequisites, and label reference speed measurements.
- Get & run preserves an existing name if starting its replacement fails. The optional check can be skipped and Open Chat selects the new name.
- The Clients page keeps snippets and their copy controls usable at narrow widths.

### A new user's first session, tested end to end (roadmap W8)

- **`scripts/journey.py`** opens the UI in Chromium against a fresh install and does what a new user does, with
  nothing stubbed: install llama.cpp, browse recommendations, search, check a model's fit, Get & run, chat, watch it
  on Home, stop it, delete the deployment and the file. The **New-user journey** workflow runs it after `run.sh`
  (ubuntu:24.04), `run.bat` (Windows), `run.command` (macOS), `run.sh docker` and `pip install` of the wheel, and
  uploads each step's screenshot and a video. On an RTX 5090 the whole journey takes about two minutes.
- **Fixed, found by it:** a fresh install failed every request (FastAPI 0.165's OpenTelemetry with
  opentelemetry-api 1.46; the instrumentation is now off); `pip install` shipped no curated model list, so
  recommendations were a 500; opening a search result showed an empty dialog; Get & run of a GGUF failed when only
  Ollama was installed (it now installs llama.cpp); Hugging Face listings offered speculative-decoding heads
  (`mtp-*.gguf`) and four rows named Q4_0; every fit badge on a machine without a GPU said "tight"; the Library kept
  a stopped model marked "loaded" and refused to delete it; when port 8000 was taken by another LocalDeploy (or
  anything answering `/health`), `run.bat` said "LocalDeploy is ready" and sent the user to that server, and
  `-Restart` could stop it. The launchers now ask `scripts/port_owner.py` who holds the port, say so, and never stop
  a server that is not their own.
- **Smoother first run:** no setup errors before the first model; the engine is named by its release (b13000);
  recommendations answer from the last library scan (0.3 s instead of 7 s) while a new one runs behind; searches show
  twelve results with a count per source; Home lists models by their names (local/chat), records chats through a
  name in the monitor, and waits for three samples before drawing a chart; side by side waits for memory instead of
  failing; Clients shows config paths from `~`; memory refusals give exact figures and say what to change.

### Launch media (roadmap W3)

- The README leads with what LocalDeploy does, three ways to install, and an animation recorded on an RTX 5090 with
  real models (`docs/assets/hero.webp`, replacing the old UI's `demo.gif`), linked to a 1-minute tour.
- `scripts/journey.py --story demo --record` films the demo for the videos: a visible pointer, typing at reading
  pace, every painted frame and a timeline of the scenes.

### A new web UI (roadmap W2)

- **React UI** at `/ui/` (source in `ui/`: Vite, TypeScript, Tailwind, Radix, assistant-ui, TanStack Query, Recharts),
  replacing the HTML/JavaScript UI. Its build is committed in `localdeploy/web/`, so running LocalDeploy still needs
  no Node, and each page loads only when it is opened.
- **Pages:** Home (what is running, memory, setup check, live monitor, "Pick the best model for me", and a first-run
  walk-through), Discover (recommendations per use case and a search across every catalog, with a per-quant fit
  check and Get & run), Library, Run (deployments, names, groups, the setup wizard, manifests), Chat (streaming,
  reasoning, images, tool calls, tok/s, two models side by side), Benchmark (graded suites with a leaderboard and
  history, quick check, compare, quality against the original weights), Clients and Settings. Light and dark
  themes; every control is reachable by keyboard.
- **ModelScope** is a Discover source (pulled through Ollama); importing a GGUF from a URL and choosing CPU or GPU
  placement moved to the Library and Run pages. Open WebUI is no longer offered as a client.
- **Tests:** `tests/test_ui_playwright.py` drives every page in Chromium against the real gateway, with model and
  catalog answers as fixed data, and fails on any console error; it also regenerates `docs/screenshots/`. CI
  builds the UI and fails when the committed build does not match `ui/`.
- Removed: the old UI's modules and its unit tests, and `scripts/capture_screenshots.py` and
  `scripts/capture_demo_gif.py`, which drove the old tabs.

### One scheduler, one CLI, one UI (the model hub merged with 0.7.0)

- **One lifecycle for every server LocalDeploy starts.** `"managed": true` llama.cpp profiles now run on the hub's
  scheduler: several fit side by side, the least recently used idle one makes room, a crashed one restarts, a changed
  profile restarts on its next request. The request leases of 0.7.0 carry over and now cover hub names too (streams
  included): a server that is answering, or whose last request timed out, is never evicted, idle-stopped or replaced,
  and Free memory names it instead of stopping it.
- **One llama-server lookup** for chat and decision models: the profile's `server_path`, `LLAMACPP_SERVER_PATH`, a build
  installed from Settings -> Engines, PATH, or WinGet.
- **One command:** the hub's terminal commands are `localdeploy status`, `recommend`, `pick`, `get`, `run`, `stop`,
  `check`, `library`, `downloads`, `doctor`, ... (`localdeploy` alone still starts the server).
- **One tool-calling path:** `/v1/messages` (Anthropic) runs on the same chat route as `/v1/chat/completions`. A backend's
  "prompt does not fit the context" error is a 400 `context_length_exceeded`, which agent clients answer by compacting.
- **UI:** Models, Library, Clients and Settings tabs and the Strata card join the 0.7.0 UI (asset version `ui36`).
- **Removed:** `scripts/start_llamacpp.ps1` (set `"managed": true` on a llama.cpp profile instead), and the hub's
  `LLAMACPP_EXTERNAL` switch (a llama.cpp profile without `managed` is a server you run yourself).
- **Continue** now gets valid YAML: a fresh Continue install writes `models: []`, and the text LocalDeploy appended
  after it hid every model. The names are merged into the parsed file; embedding names get Continue's embed role.
  Checked with Continue 2.0.0 and its CLI.
- **LM Studio's picks** (its `lmstudio-community` GGUF builds) are a Discover source.
- **Offline mode** also switches off the llama.cpp installer and Strata's remote inspection; the egress self-test
  covers every hub internet action.
- **macOS:** `start.sh` read `.env` with a here-document inside a process substitution, which macOS's bash 3.2 cannot
  parse, so it never started on a Mac.
- **CI** also runs `start.ps1` on a Windows machine without Python and checks that it says what to install.
- **Windows:** `start.ps1` under Windows PowerShell 5.1 (what `run.bat` uses) wrote `config.json` with a byte-order mark, and the server then answered every request that reads the configuration with a 500. It now writes plain UTF-8, and both configuration readers accept a byte-order mark.
- **llama.cpp install** lists the devices the build sees and warns when a CUDA, Vulkan or Metal build finds none, instead of running on the CPU without saying so.
- **Docs:** the generated curated list is `docs/RECOMMENDED_MODELS.md`; `docs/MODELS.md` keeps the benchmark runs.
  The doc generator and checker see routes in included routers again (FastAPI 0.165 no longer copies them).

### Discover, Get & run, and release quality

- **Discover** searches Hugging Face, the Ollama library, LM Studio's picks, Strata, llmfit and a curated list at once (`GET /hub/discover`), with exact memory estimates read from the model file's header before a download.
- **Recommender** (`localdeploy recommend`, `GET /hub/recommend`): the best models for this machine per use case, from its GPU, VRAM, RAM and memory bandwidth, with a one-sentence reason and a predicted (later measured) speed. Works without a GPU: speed is predicted from RAM bandwidth, and when nothing is fast enough the best of the slower models is returned and labelled so.
- **Get & run** (`localdeploy get`, `POST /hub/get-and-run`) and **pick the best model** (`localdeploy pick`): download through a queue that survives restarts, deploy, name, start and quick-check in one step.
- **Quick check** (`localdeploy check`) on every engine, and **compare** two or more names on the same prompts.
- **Ollama-compatible API** (`/api/*`): apps that only speak Ollama, including the `ollama` CLI, can use every engine. **`localdeploy <command>`** does all of the above from the terminal (`localdeploy` alone still starts the server).
- **Your own servers** (LM Studio, Docker Model Runner, TabbyAPI, KoboldCpp, Jan, llamafile) are found and can sit behind a name.
- **Reliability:** crashed servers restart after 30 s, 2 min and 10 min; failures are explained in plain words from the log; a busy server is waited for, not restarted; per-deployment logs.
- **llama.cpp for every platform:** the installer picks CUDA, Vulkan (AMD, Intel), Metal (macOS) or CPU on Windows, Linux and macOS, x64 and arm64, and checks that the build starts.
- **One code path each:** one client-config writer, one job runner, one request forwarder for names and Strata profiles, the old fixed-port llama.cpp path and four superseded scripts removed.
- **Docs** rewritten; `docs/API.md` and `docs/RECOMMENDED_MODELS.md` are generated from the code, and a checker fails when a doc names something that does not exist.
- **CI:** pytest on Linux and Windows, the start/stop scripts on Windows, and an end-to-end clean install (`scripts/install_check.py`) on `ubuntu:24.04` and macOS.
- **Fixes:** `scripts/stop.ps1` stopped every `llama-server` on the machine, including Ollama's; `start.ps1` force-stopped whatever held its port; `start.sh` was not executable in git; a fresh install named a default model that was not installed.

### Model hub

- **One place for every local model** ([docs/HUB.md](docs/HUB.md)): new Models, Library, Clients and Settings tabs and the `/hub/*` API. Profiles keep their routes.
- **Engine plug-ins** with one interface: Ollama, llama.cpp (official build installed and SHA-256 checked; runs Ollama's own model files in place), Strata, Afterimage (WSL2) and vLLM (WSL2, installed on request).
- **Names and groups:** clients ask for `local/coder`, `local/fast`, `local/embed`, `local/rerank` and so on; the model behind a name can change without touching any client. A name loads its model on the first request.
- **Scheduler:** deployments run side by side within the VRAM/RAM budget, the least recently used one is evicted when room is needed, and idle ones unload (vLLM sleeps). Pinned deployments, exclusive deployments and group members are respected. Footprints are measured after each start.
- **Estimates from the model file:** a GGUF reader (local or over HTTP range requests) splits MoE experts from dense weights and computes the KV cost per token.
- **Library** across Ollama, Strata, the Hugging Face cache, GGUF folders and Afterimage, with what uses each model, shared and duplicate files, and a delete preview. Hugging Face search with fit badges and verified, resumable downloads.
- **Embeddings and rerank** through `/v1/embeddings` and the new `/v1/rerank` for hub names.
- **Defaults measured on an RTX 5090:** llama.cpp loads without memory-mapping when the model fits the GPU (1.5 GB of RAM instead of 15.7 GB, 3.6 s instead of 10.7 s); MTP drafting is on when a model has MTP heads (2.4× faster here); the prompt cache is saved at stop and restored at start (a 56K-token prompt answered in 0.4 s after a restart).
- **Tuning, doctor, setup wizard, Ollama settings, client set-up** (Kilo, OpenCode, Continue, a Claude Code launcher) and a **quantization quality check** against the BF16 original through Afterimage.
- **Fixes:** the prompt-size guard crashed on JSON-schema `type` fields (Claude Code's tool schemas); the test suite no longer unloads or pulls models in the machine's real Ollama.

### Strata backend

- **New backend `strata`** ([docs/STRATA.md](docs/STRATA.md)). Profiles with a `strata` block map one-to-one onto `strata launch` flags, so any Strata-supported model (or your own GGUF files) works without code changes. A data-driven catalog (`localdeploy/strata/catalog.json`, overridable by `strata_catalog.local.json`) covers model discovery, and `/strata/inspect` checks a Hugging Face repo before downloading it.
- **Lifecycle:** install (SHA-256-checked installer), plan, resumable download with live progress, deploy with a memory pre-flight, readiness check and warm-up, stop, switch. Deploying a Strata model unloads Ollama models first; Replace served model and Free memory also stop Strata.
- **Memory estimate:** `/system/fit-check` for Strata profiles models the GPU / RAM / SSD split (dense layers + KV + expert cache on the GPU, experts in RAM, n-gram table on the SSD). It separates "won't fit" from "fits but blocked right now" and names the processes holding VRAM.
- **Monitoring and benchmarking:** `/strata/metrics` (server state, tok/s, GPU, RAM, context); a speed test with exact token counts (time to first token, prompt and decode tok/s per context length, needle retrieval, target tok/s); `scripts/strata_e2e.py` for agent-style end-to-end checks.
- **API serving:** `/v1/chat/completions` and `/v1/messages` forward requests for Strata profiles as they are (streaming, tools, `reasoning_content`) and keep LocalDeploy's guardrails. Unknown OpenAI request fields are now kept instead of dropped.
- **Kilo Code:** deployed models are merged into `~/.config/kilo/kilo.jsonc` (backup kept, other providers untouched) and verified with Kilo's own CLI. Long-running settings cover provider timeouts, compaction and Strata's server defaults.
- **UI:** a Strata card on Setup & Deploy (`localdeploy/web/js/strata.js`, `localdeploy/web/strata.css`).
- **Fixes from the first live deploy:**
  - Kilo now lists one model per profile, not two. `limit.input` no longer subtracts Kilo's compaction buffer twice, so compaction starts at about 82K tokens of a 128K window instead of 65K.
  - "Serving" now marks only the profile Strata actually runs. Several profiles can share a port.
  - A server that is already running no longer counts against its own memory estimate, and free RAM just above the experts is a note, not a blocker.
  - The test suite can no longer stop a real Strata server or touch Kilo's config, Strata's run defaults or keep-awake. Before, `/models/free` in a route test stopped the live deployment.
  - `scripts/strata_e2e.py` runs the test repository without `python -I`, which since Python 3.11 drops the script's folder from `sys.path`. Its tool checks judge the protocol, not which tool the model picks first.

## 0.7.0 - 2026-11-20

- The README, the API guide and the package description now describe every way to use LocalDeploy, not only the OpenAI-compatible
  API: the web UI, the OpenAI-compatible API, the native API (`/chat`, `/vision`, `/estimate`, `/benchmark`), the control API,
  the decision API, generated client setups for Open WebUI, AnythingLLM, Continue, Cline, curl, Python, JavaScript and Docker
  Compose, and deployment manifests. The README also carries the measured decision-model result.
- Updated runtime dependencies: FastAPI 0.162.5, pydantic 2.14.3, python-multipart 0.0.33 and huggingface-hub 2.4.0.
- The setup screen now opens on the answer to "which model should I run?". Once the hardware is read, the three recommended
  models appear without a click, and the hardware detail and fit budget fold under one line that names the GPU, CPU, RAM and
  budget. A slow automatic request can no longer replace recommendations the user asked for: only the latest request writes
  the panel. The CPU is now shown by its name ("AMD Ryzen 9 5900HS with Radeon Graphics") on Windows, read from the registry,
  and on macOS, instead of the raw identifier "AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD". Web asset version `ui35`.
- `POST /models/free` now stops the llama.cpp server LocalDeploy manages as well as unloading Ollama's models. It only unloaded Ollama's, so
  freeing the GPU for something else (a game) left the main language model in video memory when it was served by llama.cpp. The reply names
  the profile that was stopped (`llamacpp`) and counts it in `unloaded`; when Ollama cannot be reached but a llama.cpp server was stopped,
  memory was freed and that is a success. The server starts again on the next request that needs it.
- `/health` no longer waits for llama.cpp either. The same refused-connection wait (about two seconds on Windows) applied to the
  llama.cpp look when `ENABLE_LLAMA_CPP` is on and no `llama-server` is running on the default port (a managed profile starts its own
  on another port), so `/health` still took two seconds after the Ollama fix. The connect step is half a second and the answer is
  remembered for ten seconds (`LLAMA_PROBE_TTL_SECONDS`).
- `/health` no longer waits for an Ollama that is not running. A refused connection to a loopback port takes about two seconds on
  Windows, and `/health` asked Ollama on every call, so it took four seconds; its callers (the YBM console on every page, `ybm status`, the
  launchers) waited, and `ybm status` showed LocalDeploy as down while it was up. The connect step of the Ollama look now has half a
  second, and `/health` remembers the answer for ten seconds (`OLLAMA_PROBE_TTL_SECONDS`).
- A `response_format` JSON schema is no longer counted as prompt text. The backend enforces it while the model writes
  (llama.cpp builds a grammar from it, Ollama takes it as `format`), so a 75,000-character schema, such as one that gives
  every tool call its own argument schema, was refused as "Prompt is too large" at the 30,000-character prompt limit.
  It has its own bound, `GLOBAL_MAX_RESPONSE_SCHEMA_CHARS` (default 400,000).
- Corrected `benchmarks/agent-operator` and the matching section of `docs/MODELS.md`. They had been measured on prompts YBM stores
  cut to 8,000 characters (the real ones are about 17,000), so the models did not see the whole request. Re-run on full prompts,
  Qwen3.5-9B and Qwen3-VL 8B are not clearly different on the strict score (49% against 44%), steps take about twice as long as
  first reported, and none of the percentages is the model's accuracy. The corrected numbers are in `summary-full-prompts.json`.
- A `llamacpp` profile with `"managed": true` is run by LocalDeploy itself: the first request starts `llama-server` on a free
  local port, one managed chat model stays loaded and asking for another switches, and it stops when LocalDeploy does (or
  after `idle_stop_seconds`). The profile's `server_args`, context, flash attention, KV cache and GPU-layer fields become
  the command line; `/health` shows `managed_llamacpp`; `scripts/start_llamacpp.ps1` leaves managed profiles to the server;
  `scripts/stop.ps1` clears the pid files. The example `qwen35_9b_llamacpp` and `qwen3vl_8b_llamacpp` profiles use it.
- `benchmarks/agent-operator/` publishes a model comparison for agent work: 599 decisions a real YBM install had made,
  replayed against Qwen3.5 9B and 4B, Qwen3-VL 8B, Qwen3.6, Gemma 4, GLM-4.6V-Flash and gpt-oss-20b, with the settings, model
  checksums and a paired test. The same Qwen3-VL 8B was about five times faster through `llama-server` than through Ollama
  (2.8 s against 13.4 s per step). `docs/MODELS.md` has the short version and `config.example.json` gains disabled
  `qwen35_9b_llamacpp` and `qwen3vl_8b_llamacpp` profiles.
- A profile can set `server_args`, a list of extra `llama-server` flags (for example `"--reasoning", "off"` for a thinking
  model, or `"--n-cpu-moe", "30"` to keep a mixture-of-experts model's experts in RAM). The profile editor accepts the field.
- `scripts/stop.ps1` and a restart through `scripts/start.ps1` stop the process in `logs\api_server.pid` or
  `logs\llama_server.pid` only while that PID still runs the API server or llama-server. A PID file outlives a server
  that was killed some other way, and Windows reuses PIDs, so the old scripts could force-stop an unrelated program.
- A decision profile with `"device": "cpu"` now starts llama-server with `--device none`. With a Vulkan or CUDA
  build of llama.cpp (the WinGet package is Vulkan), `-ngl 0` alone still sent prompt work to the GPU: about 300 MB of
  the chat model's GPU memory and about 10 s of shader compiling on the first request.
- LocalDeploy can now serve **decision models** at `POST /v1/systemone`. A decision model does not write text: you
  give it a piece of text and named questions ("is this chat or a task, and which route?") and it returns a typed
  answer with a probability for every option. Applications can act on a confident answer and call a language model
  only when it is not. The `llamacpp` adapter starts a `llama-server` for a GGUF file (no Python packages, no model
  code) and answered in 0.6 to 0.7 s on a CPU with the vLLM Semantic Router `d3-lite` model; adapters for LiquidAI d1
  and Laya (PyTorch, optional packages) and a loopback forwarder for any other `/v1/systemone` server are included.
  Profiles are off by default. `docs/MODELS.md` compares 18 model and quantization choices on CPU and GPU on a routing
  task, `scripts/decision_bench.py` reproduces it, and a profile's `"quantize": "Q4_K_M"` makes the faster file on
  first use (`scripts/make_decision_gguf.py` does it ahead of time). `llama-server` is found on `PATH`, in a WinGet
  install or at `LLAMACPP_SERVER_PATH`, and one too old to serve `/v1/systemone` is named with its build number.
  See "Decision models" in `docs/API_OPTIONS.md`.
- `benchmarks/decision-routing/` publishes the routing comparison: the labeled and held-out message sets, the raw result
  of every run, the environment and model-file hashes, and `analyze.py`, which recomputes the intervals, the paired test
  against an 8B LLM and a replay of YBM's routing modes from those files.
- The launcher now notices a `.venv` whose Python no longer runs (for example one built from a removed Anaconda) and
  rebuilds it, keeping the broken one under `.setup`. It used to check only that `python.exe` existed, so the server
  failed with "No Python at ..." and every repair retried the dead interpreter.
- Guided recommendations and automated comparisons now include the requested
  context length in the estimated memory budget. The download budget is also
  respected when even the first candidate is too large.
- The detected VRAM budget is shared with model and benchmark screens as soon
  as the hardware check completes, instead of waiting for unrelated probes.
- Python 3.11 or newer is now required. Python 3.10 reaches end of life this month, and current Pillow releases
  need 3.11. On Windows the launcher used to accept any Python 3; an older one now leads to the guided Python 3.12
  install instead of a failed setup.

## 0.6.3 - 2026-10-22

- `localdeploy` (the pip and uvx entry point) on a taken port 8000 printed that port's UI address, opened the
  browser on the other program, and ended with one bind error and exit code 0. It now checks the port first:
  without a port given it uses the next free one and says so; with `--port` or `API_PORT` it stops with a clear
  message and exit code 2.
- Model fit badges could disagree for the same hardware. A check that started with the early "live free VRAM" number
  (for example 5.6 GB) could finish after the corrected 8 GB budget had been applied and overwrite it, so one row said
  "cpu only" while its neighbour said "comfortable". Answers for an earlier budget are now discarded.
- Deploying a model from "Your models" now enables chat for it. Models pulled outside LocalDeploy had no chat profile,
  so Chat stayed locked behind a second "Enable chat" step. Chat also follows the model you just loaded instead of
  staying on the first one in the list, and its messages no longer say "Load an installed model" for a loaded model.
- Monitor showed 8.5 GB of VRAM on a laptop where every other screen said 8.0 GB, because it added the integrated
  GPU's 512 MB to the discrete card. It now uses the same GPU pool as the fit checks.
- The UI's cache-busting token had not changed since July, so a browser that already had the page could keep
  showing old styles and scripts after an upgrade. The token is bumped.
- Updated runtime dependencies: FastAPI 0.143.1, uvicorn 0.54.0, pydantic 2.14.1, python-dotenv 1.2.4, and
  huggingface-hub 2.2.0 (a new major version, used for Hugging Face model search and GGUF import).
- Benchmark leaderboard: the first chip rendered as "90/90 comple..." in 0.6.2, because the longer word
  "completed" did not fit its fixed-width column. The chips now size to their text and wrap onto another row on
  narrow screens, so no label is cut off.

## 0.6.2 - 2026-10-03

- Benchmark screen: the leaderboard and comparison tables said "N/N passed" even for a model with low
  accuracy, because the number counts requests that finished without an error. They now say "completed".
  The `passed` field in saved runs and exports is unchanged.
- "Contribute anonymized benchmark" is now "Save anonymized benchmark", and its dialog says that the
  snapshot is saved to a file on this computer and nothing is sent anywhere. That was already how it
  worked; the old wording suggested an upload.
- The category heatmap and the pass/fail matrix used pale text colours made for the dark theme, so the
  category names were nearly invisible in the light theme. They now use the theme's text colour.
- Launchers: the root launchers (`run.bat`, `run.ps1`, `run.command`, `run.sh`) share one lifecycle,
  report install failures more clearly, and `run.sh` and `run.command` are executable in the repository.
  Install and run documentation was aligned with them.
- README: opens with the demo and a short quick start, the Docker example uses the `latest` tag, and the
  images use absolute URLs so they render on the PyPI project page.
- The PyPI summary now matches the repository description.
- Refreshed the animated product walkthrough.
- Updated runtime dependencies, including FastAPI 0.141.1, huggingface-hub 1.31.0 and python-dotenv
  1.2.3, and the GitHub Actions used by CI and the publish workflows. CI now caches pip, and Dependabot
  is configured with grouped updates.

## 0.6.1 - 2026-08-24

- Published the Python package to PyPI and added a GHCR container publishing workflow with a
  post-publish health check, build provenance, and an SBOM.
- GitHub releases now receive the wheel and source archive as downloadable assets.
- Limited push CI to `main`, added cancellation for superseded runs, and validated every workflow
  with actionlint.
- Updated project and installer authorship to iodriller and removed a tool-specific repository
  guidance file.
- Ran the macOS packaging workflow successfully on a GitHub-hosted Apple Silicon runner, including
  building the app, launching it, checking `/health`, and creating the DMG.
- Renamed the GitHub account from iodriller to oney-erge; updated repository URLs, package and
  installer authorship, and the Windows registry key path to match.

## 0.6.0 - 2026-07-19

### ModelScope search and direct GGUF import

- Added ModelScope as a third model source alongside Ollama and Hugging Face in the unified
  catalog search, pulled through Ollama's native `modelscope.cn/<repo>:<file>.gguf` support
  (Ollama 0.30+) - no new pull mechanism needed. Curated each repo's exposed quant variants down
  to a standard ladder (Q3/Q4/Q5/Q6/Q8/F16) instead of listing every file a repo ships (some
  unsloth-style repos carry 20+ near-duplicate quant/IQ variants), rounded ModelScope's
  full-precision parameter counts for display (`9.197093888B` to `9.2B`), and fixed a quant-label
  regex gap that left period-separated filenames (`Model.Q4_K_M.gguf`) with no visible quant badge.
- Added GGUF import for models that aren't in any registry: a local file already on disk (becomes
  a llama.cpp run profile, no download) or a direct URL such as a GitHub Release (downloaded,
  registered with Ollama via `/api/create`, and given a run profile - so Deploy/Unload/Delete work
  exactly like a pulled model).

### Fixed

- `chat.js`'s "Open model catalog" button (shown when no models are installed) called an
  undefined function and did nothing; it now navigates correctly.
- Every tab switch re-ran hardware detection and an internet update-check on top of the model/
  profile refresh already needed for correctness, and switching tabs quickly could stack up
  several overlapping bursts of requests since navigation didn't wait for the previous switch's
  refresh to finish. Tab navigation now only refreshes Ollama reachability; hardware/update checks
  stay on their original triggers (startup, the explicit button, and actions that actually change
  VRAM usage).
- `start.ps1` could report "LocalDeploy did not start" on a successful launch if no default browser
  was configured, because opening the browser ran under the same fail-fast error handling as the
  rest of the script.
- `start.ps1`/`stop.ps1` could leave a stale server running after `-Restart`: on a venv created from
  a Conda base interpreter, this machine transparently relaunches a script under a different
  interpreter as a child process, and the launcher only ever tracked the parent PID. Both scripts
  now identify whoever is actually listening on the configured port and walk up its process-family
  ancestry, so the whole chain is stopped regardless of which hop originally got recorded.
- `install.ps1` claimed it would `git pull` an existing install to update it but never actually did;
  it now pulls (fast-forward only) when the checkout is clean, and skips with a clear warning
  instead of overwriting anything if it isn't.
- The Docker LAN-exposure warning's closing line ("Bind API_HOST=127.0.0.1") was shown even inside
  a container, where binding to loopback internally would break the port mapping; that line is now
  Docker-aware, matching the reassurance already given earlier in the same message.
- Added `start.command` so macOS users can double-click to launch, the same way `start.bat` already
  works on Windows (a plain `.sh` opens in a text editor on double-click instead of running).
- `start.sh` now offers to install Python and Ollama itself when either is missing (Homebrew on
  macOS; apt, dnf, pacman, or zypper for Python and the official installer script for Ollama on
  Linux), asking before running anything and never prompting on a non-interactive run - mirroring
  the guided install `start.ps1` already offered via winget on Windows.
- The repository is now public; the previously-private repo made every documented install path
  (the README one-liner, `install.ps1`'s own ZIP fallback, and anonymous `git clone`) 404 for
  anyone without repository access.

### Desktop installers (experimental)

- Windows: `.\packaging\build.ps1 -Msi` produces a per-user `.msi` (no admin/UAC prompt), fetching
  the WiX v3 toolset itself on first run. Verified end-to-end on a real machine: install, Start
  Menu + Desktop shortcuts, a working Settings > Apps entry, and a fully clean uninstall.
- macOS: `packaging/macos.spec` builds a menu-bar-only `.app` (no Dock icon), and
  `.github/workflows/build-macos.yml` packages it into a `.dmg` with an automated smoke test.
  The workflow has passed on a GitHub-hosted Apple Silicon runner. The resulting app still needs a
  manual desktop launch before the unsigned DMG should be treated as a normal end-user install.
- Neither installer is code-signed yet: Windows SmartScreen and macOS Gatekeeper will both warn on
  first run. See `docs/PACKAGING.md` for what each warning means and the signing/notarization cost
  and account requirements to remove them.

## 0.5.1 - 2026-07-18

### Public release audit

- Split the browser frontend into seven native ES modules and added import-graph, browser, package,
  and static-route checks for the new layout.
- Fixed several audit findings in benchmark and model workflows: streamed backend failures now end
  cleanly, benchmark queue failures no longer stay stuck as running, forced device comparisons load
  one model at a time, imported report cards keep stable ids, category summaries include every
  category, zero-valued limits reach validation, and single-profile reports retain backend data.
- Reworked the README and supporting guides in a shorter, factual voice. Added checks for local
  documentation links and the repository's punctuation rule. Corrected two nonexistent model names
  in the old reference table and removed recommendations that could not be kept current.
- Documented the first PyPI release setup. The v0.5.0 package build succeeded, but upload did not
  because the pending trusted publisher had not been registered on PyPI.
- Added Ruff to local and CI checks, and pinned GitHub Actions and the Docker base image by digest.
- Disabled Ollama's separate cloud-model feature in the bundled Docker runtime and in Ollama
  processes started by the Windows launcher. Clarified the boundary between LocalDeploy's offline
  setting and the network settings of a separately managed runtime.
- Fixed the macOS/Linux launcher so API and Ollama addresses set only in `.env` are used for its
  health checks, browser link, and server command.
- Added managed Ollama startup to the macOS/Linux launcher and a conservative `stop.sh` that only
  stops processes launched by this checkout.
- Consolidated runtime dependency metadata around `requirements.txt`; development tools now live
  only in the `.[dev]` package extra.
- Expanded the starter catalog with verified Qwen 3.5 local tags, added five data-only benchmark
  questions, and added a safe `json_keys_present` grader for custom question sets.
- Updated client examples to use the configured default profile and optional API token. Marked shell
  entry points executable for clones on macOS and Linux.

### Later on 0.5.1: guided recommendations, calibration, Monitor tab, reproducibility

- Recommended models is now a guided flow. Pick a use case, a priority (quality/speed/memory/
  context), and an expected context size; `POST /registry/recommend` returns up to three labeled
  picks (Recommended, Faster, Higher quality), each with a "why this model?" breakdown that tags
  every reason as estimated, published, or measured on this machine without blending the three.
- Fit estimates now calibrate themselves. Every deploy compares the pre-load VRAM estimate
  against what Ollama actually placed, and later fit checks for the same GPU/model/quant/context
  are corrected from that history (shown as a visible correction, never applied silently). Fit
  checks also report a confidence level and a new `/system/fit-table` sweeps several context sizes
  in one call.
- New Monitor tab: live VRAM/CPU/RAM and per-model throughput/TTFT while a model serves, a
  numeric-only request log (prompts and responses are never recorded), rule-based alerts (sustained
  VRAM pressure, placement mismatches, slow generation, true concurrent calls), and persisted
  session summaries. Calibration only consumes Ollama's model-specific VRAM allocation; system-wide
  session peaks remain diagnostic so unrelated GPU use cannot corrupt fit estimates.
- Benchmarking: true time-to-first-token, P90/P95/median/min/max statistics on repeated runs, a
  context-scaling sweep, use-case benchmark packs (coding/structured/reasoning/general), and
  regression detection in Compare (what changed between two runs' runtime/digest/quant/GPU, plus
  the resulting tok/s/TTFT/VRAM deltas).
- Deployment manifests: export a running model's exact configuration as YAML/JSON, validate it
  against a different machine (compatibility report with safe substitutions), recreate it there, and
  generate copy-paste config for Open WebUI, Continue, Cline, curl, Python, JavaScript, and Docker
  Compose.
- Update check: an opt-out (`OFFLINE=true`), no-payload GitHub release check surfaces a chip
  when a newer version exists. A local-only anonymized benchmark-sharing preview/export was added
  as groundwork for community sharing: there is no server to submit to yet, so nothing is sent.
- Fixed a UI crash that broke hardware detection, catalog search, and other buttons. Disabling a
  just-clicked button (to show a loading state) fires a `focusout` event; a tooltip handler
  dereferenced its trigger without checking for null and crashed before the underlying request ever
  ran. Also fixed: a race in `benchmark.py`'s lazy import that could return a partially-initialized
  module under concurrent first requests; the Monitor tab's "simultaneous requests" alert now uses
  real in-flight backend calls instead of a hardcoded or recent-completion proxy; Monitor's per-model state lookup
  used exact string matching against Ollama's reported name instead of the same fuzzy matcher used
  elsewhere, so a bare/tagless deploy could show blank uptime; and `compare_models.py` crashed
  instead of printing a helpful message when no profile was configured anywhere.
- An automated "pull top candidates, benchmark each, keep the winner" workflow was built and then
  disabled in the UI pending a product decision (backend intact at `/system/bakeoff/run`).

- The catalog answers "will it fit?" at a glance. Since your hardware is already
  detected, every size chip in the results is colored by fit: green fits your GPU,
  yellow is tight/CPU-only, and red won't fit. One batched estimate runs per search
  (`POST /system/fit-batch`); Hugging Face rows get a row-level fit badge parsed from
  the repo name. Descriptions clamp to two lines and capability tags sit inline, so
  the model column stops being a wall of text.
- Pulling a specific quant is now one click on a real tag. The quant advisor
  fetches the family's actual published tags from ollama.com
  (`POST /registry/library-tags`), adds a "Pull it" column with the true download size
  (e.g. `↓ 3.0GB` for `qwen2.5:7b-instruct-q5_K_M`), marks unpublished quants honestly
  as "not published", flags already-pulled ones, and offers an expandable list of every
  published tag: no more guessing tag-name conventions.

- One search, every source. The Model catalog no longer asks you to pick a source:
  one query hits the Ollama library and Hugging Face GGUF repos in parallel
  (`POST /registry/search-models`) and renders a single table where the source is just a
  column. Results update as you type (debounced), size chips are per-tag fit-checked
  pulls, exact tags (`gemma3:4b`, `hf.co/org/repo`) get a verbatim "Pull exactly" row,
  and ⚖ on any row opens the quant advisor pre-filled.
- Chat upgrades: attach text files (contents ride along as fenced blocks the model
  can read and render as code blocks in your bubble), a 5-minute keep-loaded option,
  and `keep_alive` now rides every chat request so Ollama stops silently resetting the
  session's keep-loaded choice to its 5-minute default after the first message.
  Assistant replies render lightweight markdown (headings, bullets, bold/italic, inline
  code, and links). Rendering is still escape-first, with no HTML injection possible.
- Buttons look like buttons everywhere: one uniform shape/height/alignment for all
  buttons (emoji and icon labels now center properly), squared-off attach control.

### Earlier on 0.5.1 (2026-07-17)

UX overhaul across the whole UI.

- Model catalog is now searchable. The local provider inventory gets a search box,
  runtime and size filters, a sort control (measured tok/s, name, parameters, runtime),
  and pagination instead of one giant unfiltered table. Provider chips show
  reachability with per-runtime "how to enable" hints, and a Discover section links
  Hugging Face GGUF search and the Ollama library.
- Disk vs VRAM are visually distinct everywhere. Model rows show `💾 X GB disk`
  (drive space) separately from `⚡ needs ~Y GB VRAM` (memory to run), with a legend on
  the Your models card; the serving card labels "⚡ VRAM in use" vs "💾 Size on disk".
- Your models polish: fit checks still run automatically on load (the button is now a
  small ↻ re-check), icon buttons (▶ Deploy, ⚙ Tune, 🗑 Delete), and the delete dialog
  states exactly how many GB it frees.
- Use via API: every served model card shows the full OpenAI-compatible endpoint URL
  with one-click ⧉ copy buttons for the URL and a ready-to-run curl (model pre-filled).
- Chat redesigned as a proper chat shell: header with model picker + system-prompt
  panel, welcome screen with clickable suggestion prompts, role avatars, fenced code
  blocks rendered with language tag and copy button, auto-growing composer, and
  🕒 / ⚡ metadata under each reply.
- One-paste Windows install: `irm …/scripts/install.ps1 | iex` downloads the repo
  (git or ZIP: nothing preinstalled) and hands off to the guided start script.
- Screenshot/GIF capture scripts now pick a chat model that is actually installed, so
  they don't record a timeout when a hardcoded model was deleted.

## 0.5.0 - 2026-07-17

- Detect NVIDIA, AMD, Intel, and Apple GPUs and estimate compatible multi-GPU placement without combining mixed runtime pools.
- Add a dense local-provider model catalog for Ollama, llama.cpp, LM Studio, vLLM, Docker Model Runner, and configured loopback OpenAI-compatible runtimes, including saved benchmark tok/s.
- Record repeated-run variance and benchmark provenance: LocalDeploy/Ollama versions, full model digest, quant, context, initial warm/cold state, native backend metrics, and hardware snapshot.
- Add OpenAI-compatible tool calling, `/v1/responses`, and `/v1/embeddings` with float/base64 output. LocalDeploy returns tool calls but never executes them.
- Clarify the single-user local-only security boundary: one shared token, no TLS, no multi-user isolation, and no claim of internet-facing readiness.
- Project layout: `api_server.py`, `benchmark.py`, `chat_cli.py`, and `compare_models.py`
  moved into the `localdeploy` package (`localdeploy/server.py` etc.); the root files remain
  as alias shims (`sys.modules` aliasing), so `python api_server.py`, `uvicorn api_server:app`,
  and every existing import keep working unchanged. `pytest.ini` folded into `pyproject.toml`.
- Clean-machine startup hardening: a double-clickable `start.bat` (execution-policy safe,
  works from a plain ZIP download), dependencies re-install automatically when
  `requirements.txt` changes after a `git pull`, `start.ps1` heals a stale API from an older
  checkout instead of declaring it "already running" (plus a `-Restart` switch), Ollama startup
  is polled rather than a fixed sleep, and `start.sh` now gives actionable guidance when
  Python 3.10+/venv/Ollama are missing.

## 0.4.0 - 2026-07-17

Public-launch release: a chat playground, quant advisor, disk usage tools, durable
benchmark history, and streamlining so the app only ever shows models that are
actually on your machine.

### New features

- Chat playground tab. Talk to any pulled model right in the UI: streaming
  tokens over the server's own OpenAI-compatible `/v1/chat/completions`, image
  attachments for vision-capable profiles, an optional system prompt, and a
  Send-becomes-Stop button. The reply meta line separates model-load time
  ("first token X s") from true generation speed (tok/s).
- Quantization advisor (Get a model → ⚖ Quant advisor). Fit-checks every
  common GGUF quant (Q2_K → F16) of a model size against your VRAM budget with
  the same estimator as fit checks, and tells you when there's headroom for a
  higher-quality tag than the usual Q4 default (`POST /system/quant-advisor`).
- Disk usage panel. The Your models card now shows `N models · X GB on disk`,
  sorts by size / recency / name, and bulk-deletes selected models with a
  freed-gigabytes preview.
- Opt-in server-side benchmark history. A toggle on the History tile mirrors
  completed runs to `reports/benchmark-history/` as one JSON file per run
  (`/benchmark/history` endpoints), so results survive the browser and can be
  shared as plain files. Run ids are strictly validated (no path traversal).

### No more phantom models

- Fresh installs start truly empty. `load_config()` no longer falls back to
  `config.example.json` when `config.json` is missing (that fallback made a fresh
  clone list a dozen sample profiles for models that were never pulled, most
  visibly on macOS/Linux, where `start.sh` doesn't seed a config). A missing
  config now yields zero profiles; pulling a model auto-creates its profile.
  `config.example.json` remains as field-reference documentation and a test fixture.
- `.env.example` no longer pins `DEFAULT_MODEL_PROFILE`. The pinned sample value
  made `/chat` fail with "Unknown profile" on a fresh install until that exact model
  was pulled, even after other models were. The config's `default_profile`
  (auto-set on first pull) is now used.
- Clear first-run error. With no profiles configured, `/chat` and friends now say
  "pull a model first" instead of "Unknown profile 'gemma3_4b_ollama_safe'".
- UI hides profiles whose model isn't on the machine. The benchmark model picker
  hides them by default behind a "Show N hidden (model not pulled)" toggle, the
  profile dropdowns annotate them, and a new Remove not-pulled profiles button
  (Advanced → All run profiles) deletes them in one click. For llama.cpp profiles the
  server now reports whether the GGUF file exists (`model_file_exists` on `/profiles`),
  so dead file paths get the same treatment as un-pulled Ollama models.

### Packaging

- Python package layout. The project builds as a standard Python package
  (`pyproject.toml`) with a `localdeploy` console command that serves the API + UI
  and opens the browser. The web UI ships as package data (`localdeploy/web/`,
  moved from the repo-root `web/`).
- App home for runtime state. Installed runs keep `.env`, `config.json`,
  `logs/`, and `reports/` in `~/.localdeploy` (override with `LOCALDEPLOY_HOME`);
  source checkouts keep using the repo root, so nothing changes for `git clone`
  users. Docker now mounts that state separately from Ollama's model volume, so
  profiles and benchmark history survive container recreation. `/favicon.ico`
  is now served, so `/docs` page views stop logging 404s.

### Fresh coat of paint

- New logo (`localdeploy/web/logo.svg`), regenerated favicon, and a repo social banner
  (`docs/assets/banner.png`).
- README rebuilt around an animated demo GIF (`docs/assets/demo.gif`), captured by the
  new `scripts/capture_demo_gif.py`; screenshots now ship in dark (default) and light
  themes via `scripts/capture_screenshots.py`.
- The web asset cache-bust test no longer pins the exact `?v=` token, so bumping asset
  versions can't silently break CI.

### Security and reliability

- Updated `python-multipart` to `0.0.31` after dependency auditing found three
  advisories affecting `0.0.28`; CI now audits the pinned runtime requirements.
- Bundled benchmark and chat clients now forward `API_TOKEN`, so enabling auth
  no longer breaks server-initiated benchmarks or local CLI calls.
- The code benchmark worker now validates candidate ASTs, exposes only a small
  builtin/import allowlist, and blocks common filesystem, process, network,
  registry, and native-library operations in addition to its existing timeout.
- Removed the browser-triggered `pip install psutil` endpoint. `psutil` is a
  required dependency, and hardware probe failures now degrade to a read-only
  status instead of modifying the running Python environment.

## 0.3.0 - 2026-07-08

First public release.

### Repo cleanup for public release

- One start command per platform. `scripts/start.ps1` (Windows) now opens the UI by default
  (`-NoBrowser` to skip, `-Foreground` for live logs) and `scripts/start.sh` (macOS/Linux) opens
  the UI once the server is healthy. Removed the redundant launchers: `run.ps1` / `run.sh`
  (curl-pipe bootstrappers that auto-installed Docker), `install.ps1` (start.ps1 already creates
  config/venv; model pulls belong in the fit-checked UI), and `scripts/start_ui.ps1` (now the
  default behavior).
- Renamed the root model-comparison CLI `test_models.py` → `compare_models.py` (it was never a
  pytest suite; the old name needed a pytest.ini workaround).
- Docs: `docs/TERMINAL_TESTING.md` → `docs/CLI.md`; removed the internal `GAPS.md` and
  `docs/VERIFICATION.md` trackers; rewrote the README around a per-platform quick start.
- License switched from "all rights reserved" placeholder to MIT.

### Features and fixes

- Forced CPU/GPU benchmarks now measure the device they ask for. Previously a
  `device=cpu` (or `gpu`) run only pinned the placement at warm-up; the benchmark's own
  `/chat` calls didn't pass `num_gpu`, so Ollama could silently re-place the model (a CPU
  run drifting onto the GPU). `num_gpu` is now threaded through `/chat` → `execute_test` →
  `iter_run`, so every inference call stays on the requested device end-to-end. Verified:
  `device=cpu` reports `actual_device=cpu`, `device=gpu` reports `gpu`.
- Fewer spurious "status failed" benchmark rows. Forcing CPU/GPU used to hard-fail
  whenever Ollama placed the model differently (e.g. a model too big for pure GPU lands on
  Split). It now warns and proceeds, recording the run with its actual placement.
- Benchmark history/queue management: per-run delete (×) in the run library, a confirm on
  Clear history, and the ability to dismiss finished/failed queue rows (individually or via
  Clear finished); failed rows show their error reason inline. The running-model Kill
  button is now Unload for consistency.
- Browser UI smoke tests (`tests/test_ui_playwright.py`): optional Playwright-driven checks
  that load the real `/ui` in headless Chromium and exercise tab switching and the benchmark
  history controls. They skip cleanly when Playwright or its browser isn't installed; added
  `playwright` to the development dependencies.
- Fixed: the web UI was completely broken: `web/app.js` contained smart/curly quotes
  (`“ ”`) used as string delimiters in the "Check New Models" function, a `SyntaxError` that
  prevented the *entire* script from parsing (blank/dead UI). Replaced with straight quotes.
  Added a CI step (`node --check web/app.js`) and a pytest guard so a JS parse error can never
  ship silently again (the Python-only suite never loaded the UI before).
- Benchmark workspace V2: the benchmark tab is now a local experiment workspace with a
  multi-profile Run Builder, sequential run queue, leaderboard, category heatmap, SVG
  speed/quality scatter, per-test matrix, local browser history, selected-run comparison, and
  report-card import/export. CPU + GPU now creates two queued benchmark batches instead of a
  separate special-case button.
- Benchmark queue UX: waiting benchmark rows can now be moved up/down or removed before they
  run, while the active run appears only in the main progress panel with elapsed time.
- Comparison auto-select: fresh benchmark results now join the existing selected comparison
  set instead of replacing it, so a second run appears next to the first run automatically.
- Per-test matrix demoted: the per-test matrix is now collapsed as an advanced diagnostic
  view instead of occupying the main results dashboard by default.
- Benchmark deployments are temporary: `/benchmark/run` now unloads each Ollama model after
  its profile finishes, including forced CPU/GPU benchmark deployments. The benchmark tab no
  longer leaves a model served as a side effect.
- Quieter device auto-detect (inline note instead of a per-run toast); the run progress bar is
  now an ARIA `progressbar` so screen readers announce progress.

- Honest device tag: the benchmark Device tag now defaults to Auto (detect) and is
  resolved from the model's *actual* placement (GPU/CPU/Split via `/system/status`) after the
  run, so report cards can't be silently mislabelled. Manual GPU/CPU stays an override and warns
  if it disagrees with what's detected.
- Apple Silicon (Metal) detection: `/system/hardware` now reports Apple Silicon GPUs instead
  of claiming "CPU-only" on a Mac. Unified memory is surfaced as such (no false VRAM figure; fit
  checks use system RAM). NVIDIA still takes precedence where present.
- Pull fit-gate respects the tiered warnings: a model that won't fit VRAM but runs on CPU
  is no longer blocked behind the override: the gate now hard-blocks only the "fits nowhere"
  (`severity: hard`) case and notes the CPU fallback for the soft case.
- Tune for my GPU labels skipped CPU-capable profiles as "CPU-only (skipped for GPU tuning)"
  instead of the misleading "won't fit VRAM".
- Run table: detailed benchmark rows now live below the dashboard and can be filtered by
  model, category, pass/fail, and slowest failures.
- Warm-up robustness: Deploy/replace actions now show a live "Loading…Ns" counter (with a
  "large models on CPU can take a minute" hint when targeting CPU) instead of an apparently
  frozen button. The server's load timeout scales with the device (longer for CPU offload)
  and is overridable via `OLLAMA_LOAD_TIMEOUT`; a load timeout returns a clear "it may still be
  loading: click Refresh status" message rather than a generic failure.
- Decision-grade run results: the benchmark workspace shows queued model/device variants,
  live progress, Cancel, tok/s per test, inline failure reasons, response previews,
  leaderboard ranking, per-category heatmap, and per-test matrix views.
- Report cards & compare carry speed: exported cards now include `avg_tokens_per_second`,
  a per-test tok/s column, and a By category table. The A/B compare view adds a
  tok/s (A → B) column and aggregate tok/s delta, so a "Qwen/GPU vs Qwen/CPU" diff
  shows the speed difference directly.
- Better discovery (Phase 5): "New on Hugging Face" now has a search box, results-per-query
  limit, and GGUF-only toggle: the API already accepted `queries`/`limit`/`gguf_only`, the UI
  now surfaces them. Installed rows show quantization level, parameter size, and modified date.
  HF candidates show download counts and likes alongside the modified date.
- CPU-vs-GPU benchmark comparison (Phase 6): the benchmark tab gains a *Device tag*
  (Auto / GPU / CPU) selector. The tag is stored in the exported report card (`device` field) and
  surfaces in the card header (`[GPU]`/`[CPU]` next to the model name in HTML and Markdown). The
  compare view labels runs as `model/GPU` vs `model/CPU` so A/B diffs are unambiguous.
- Tiered fit warnings (`/system/fit-check`): adds `tier`/`severity`/`headline`/`cpu_deployable`
 : green (comfortable), yellow (tight, or won't-fit-GPU-but-runs-on-CPU), red (too big anywhere) -
  using system RAM to judge CPU deployability. The coarse `verdict` is unchanged (backward-compatible).
- Model management: `POST /models/delete` (remove a model from disk) and `POST /models/free`
  (unload all models from memory/VRAM), with Delete buttons per installed model, a Free memory
  button, and a Cancel button to abort an in-flight pull.
- Hardware panel now shows CPU + RAM (`/system/hardware`): CPU model, physical/logical cores,
  and system RAM total/available via `psutil` (graceful fallback when absent).
- Choose CPU vs GPU at deploy time: the Serve panel has a *Deploy to* selector (Auto / GPU /
  CPU). Forces Ollama `num_gpu` (0 = CPU, max = GPU); Auto is unchanged from before. `/system/status`
  now labels each running model's placement (GPU / CPU / Split N%). Additive and backwards-compatible.
- Added opt-in token auth: set `API_TOKEN` to require it (`X-API-Token` /
  `Authorization: Bearer` / `?token=`); no auth and zero overhead when unset.
- "Check New Models" now filters to GGUF repos and offers a one-click Pull via Ollama's
  `hf.co/<id>` shortcut.
- Added an optional web UI at `/ui` (two tabs: Serve & Diagnose, Deploy & Benchmark);
  static, no build step, gated by `ENABLE_WEB_UI` (default on). See `docs/UI.md`.
- Added a control-plane API: `/system/hardware`, `/system/fit-check`, `/system/status`,
  `/system/recommend`, `/system/set-default`, `/registry/installed`, `/registry/check-updates`,
  `/models/pull`, `/models/serve`, `/models/stop`, `/models/switch`.
- Added benchmark-over-HTTP: `/benchmark/example`, `/benchmark/validate`, `/benchmark/run`
  (streamed), plus shareable report cards (`/benchmark/export`) and A/B compare
  (`/benchmark/compare`). `benchmark.py` gained an importable `execute_test`/`iter_run` and a
  JSON-safe grader registry shared by the CLI and the API.
- Added one-command Docker run (`Dockerfile`, `docker-compose.yml`) bundling Ollama + the API/UI,
  plus a `scripts/start.sh` launcher.
- Added a verifiable offline mode (`OFFLINE=true`) and `scripts/egress_selftest.py`.
- The original CLI, OpenAI-compatible API, and loopback-only backend guard are unchanged.

## 0.2.0 - 2026-05-16

- Added OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints for local clients.
- Added GitHub project hygiene files, CI validation, issue templates, and contribution/security docs.
- Added terminal chat helper and local benchmark documentation.

## 0.1.0 - 2026-05-16

- Initial local Ollama-first deployment server.
- Added optional llama.cpp profile support.
- Added safe model profiles for Gemma 3 4B and Gemma 3 12B testing.
- Added benchmark runner and Windows install helper.

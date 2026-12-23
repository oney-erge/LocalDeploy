# API reference

Generated from the gateway's routes by `python scripts/gen_docs.py`; do not edit by hand.
Interactive docs with request schemas: `http://127.0.0.1:8000/docs`. Request options and limits: [API_OPTIONS.md](API_OPTIONS.md).

## OpenAI and Anthropic compatible

Point clients here. Names (`local/coder`) and profile names both work as `model`.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` |  |
| `POST` | `/v1/embeddings` |  |
| `POST` | `/v1/messages` |  |
| `GET` | `/v1/models` |  |
| `POST` | `/v1/rerank` |  |
| `POST` | `/v1/responses` |  |
| `POST` | `/v1/systemone` | Typed answers (with probabilities) to named questions about one state. |

## Ollama compatible

For apps that only speak Ollama: use `http://127.0.0.1:8000` as the Ollama host.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/api/chat` |  |
| `POST` | `/api/embed` |  |
| `POST` | `/api/embeddings` |  |
| `POST` | `/api/generate` |  |
| `GET` | `/api/ps` |  |
| `POST` | `/api/show` |  |
| `GET` | `/api/tags` |  |
| `GET` | `/api/version` |  |

## Hub: models, names, groups, library, discover

Everything the web UI's pages use.

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/hub/accuracy` | Expected against measured memory and speed for every model measured here, and what a file of it would contain. |
| `GET` | `/hub/agents` | The requests that wait for the user's answer, and the rule for each kind of change (ask, allow or never). |
| `POST` | `/hub/agents/requests` | Ask for a change on an agent's behalf. It waits for the user unless a rule already answers it. |
| `GET` | `/hub/agents/requests/{request_id}` |  |
| `POST` | `/hub/agents/requests/{request_id}/answer` |  |
| `POST` | `/hub/agents/rules` |  |
| `GET` | `/hub/better` | The model behind a name, ranked with the models that would run on this machine. |
| `POST` | `/hub/better/judge` |  |
| `GET` | `/hub/better/last` | The last comparison for a name and what came out of it, the questions for the next one, and the job of one that runs now. |
| `POST` | `/hub/better/try` | Set the other model up next to the one in use and ask both the same questions. The name does not change. |
| `GET` | `/hub/browse` |  |
| `POST` | `/hub/browse/download` |  |
| `GET` | `/hub/browse/files` |  |
| `POST` | `/hub/browse/inspect` |  |
| `POST` | `/hub/budget` | The memory LocalDeploy leaves free for the desktop and other programs (``hub.budget`` in config.json). A smaller reserve lets bigger models start; the scheduler admits every start against what is left. |
| `GET` | `/hub/clients` |  |
| `POST` | `/hub/clients/test` |  |
| `POST` | `/hub/clients/{client_id}/configure` |  |
| `POST` | `/hub/compare` | Side by side: the same prompts (or graded benchmark tests) on two or more deployments or names. |
| `GET` | `/hub/deployments` |  |
| `POST` | `/hub/deployments` |  |
| `DELETE` | `/hub/deployments/{dep_id}` |  |
| `POST` | `/hub/deployments/{dep_id}/estimate` |  |
| `GET` | `/hub/deployments/{dep_id}/logs` | The last lines of a deployment's server log, with a plain-language reason when it failed. |
| `POST` | `/hub/deployments/{dep_id}/measure` |  |
| `GET` | `/hub/deployments/{dep_id}/speedups` |  |
| `POST` | `/hub/deployments/{dep_id}/speedups` |  |
| `POST` | `/hub/deployments/{dep_id}/start` |  |
| `POST` | `/hub/deployments/{dep_id}/stop` |  |
| `POST` | `/hub/deployments/{dep_id}/tune` |  |
| `GET` | `/hub/discover` |  |
| `GET` | `/hub/discover-estimate` | Estimate GPU and system memory at several context lengths from a single GGUF header. |
| `GET` | `/hub/discover/{source}/{key:path}` |  |
| `GET` | `/hub/doctor` |  |
| `POST` | `/hub/doctor/fix` |  |
| `GET` | `/hub/downloads` |  |
| `POST` | `/hub/downloads` |  |
| `POST` | `/hub/downloads/{item_id}/{action}` |  |
| `GET` | `/hub/engines` |  |
| `POST` | `/hub/engines/{name}/install` |  |
| `POST` | `/hub/engines/{name}/look` | Find out whether an engine is installed where GET /hub/engines may not look by itself: WSL is started for it. |
| `GET` | `/hub/events` |  |
| `GET` | `/hub/external` | OpenAI-compatible servers you run yourself (LM Studio, Docker Model Runner, ...) found on this machine. |
| `POST` | `/hub/get-and-run` |  |
| `POST` | `/hub/groups` |  |
| `POST` | `/hub/groups/{name}/start` |  |
| `POST` | `/hub/groups/{name}/stop` |  |
| `GET` | `/hub/jobs/{job_id}` |  |
| `POST` | `/hub/jobs/{job_id}/cancel` |  |
| `GET` | `/hub/library` |  |
| `POST` | `/hub/library/delete` |  |
| `POST` | `/hub/library/delete-preview` |  |
| `GET` | `/hub/measurements` |  |
| `POST` | `/hub/names` |  |
| `POST` | `/hub/names/undo` | Point a name back at the deployment it had before its last change. |
| `GET` | `/hub/ollama/settings` |  |
| `POST` | `/hub/ollama/settings` |  |
| `GET` | `/hub/overview` |  |
| `POST` | `/hub/pick-best` |  |
| `POST` | `/hub/quality` |  |
| `POST` | `/hub/questions` | Save a question for a name's comparisons. It stays on this machine. |
| `DELETE` | `/hub/questions/{question_id}` |  |
| `POST` | `/hub/quickcheck/{dep_id}` |  |
| `POST` | `/hub/reap` |  |
| `GET` | `/hub/recommend` |  |
| `GET` | `/hub/routers` |  |
| `POST` | `/hub/routers` |  |
| `POST` | `/hub/routers/delete` |  |
| `POST` | `/hub/routers/evaluate` |  |
| `POST` | `/hub/routers/test` |  |
| `GET` | `/hub/running` |  |
| `GET` | `/hub/wizard` |  |
| `POST` | `/hub/wizard/apply` |  |

## Strata

Strata catalog, downloads, deploys and speed tests (see [STRATA.md](STRATA.md)).

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/strata/benchmark` |  |
| `GET` | `/strata/catalog` |  |
| `POST` | `/strata/deploy` |  |
| `POST` | `/strata/discover` |  |
| `POST` | `/strata/download` |  |
| `POST` | `/strata/inspect` |  |
| `POST` | `/strata/install` |  |
| `GET` | `/strata/jobs` |  |
| `GET` | `/strata/jobs/{job_id}` |  |
| `POST` | `/strata/jobs/{job_id}/cancel` |  |
| `GET` | `/strata/kilo` |  |
| `POST` | `/strata/kilo/remove` |  |
| `POST` | `/strata/kilo/sync` |  |
| `GET` | `/strata/metrics` |  |
| `POST` | `/strata/plan` | What Strata would do for this profile (download size, steps) plus LocalDeploy's memory estimate. Changes nothing. |
| `POST` | `/strata/profiles` | Create (or refresh) a Strata profile from a catalog entry, a family+model pair, or your own GGUF files. |
| `GET` | `/strata/status` |  |
| `POST` | `/strata/stop` |  |

## System

Hardware, fit checks, status, Ollama install.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/system/bakeoff/run` |  |
| `POST` | `/system/check-local-gguf` | Validate a local GGUF path before it becomes a llama.cpp profile. |
| `POST` | `/system/community/export` |  |
| `POST` | `/system/community/preview` |  |
| `POST` | `/system/fit-batch` | Fit-classify many parameter counts in one call (single hardware probe), so the catalog can badge every size chip without one request per chip. |
| `POST` | `/system/fit-check` |  |
| `POST` | `/system/fit-table` | The same estimate as /system/fit-check, swept across common context lengths in one call - "will this fit at 8K? 32K? 64K?" without one request per tier. |
| `GET` | `/system/hardware` |  |
| `POST` | `/system/install-ollama` | Best-effort automatic install via winget, plus a start attempt either way. |
| `GET` | `/system/integration-snippets` |  |
| `POST` | `/system/manifest/export` |  |
| `POST` | `/system/manifest/recreate` |  |
| `POST` | `/system/manifest/validate` |  |
| `GET` | `/system/monitor` |  |
| `GET` | `/system/ollama-status` |  |
| `POST` | `/system/quant-advisor` | Estimate every common quant of one model family against the budget. |
| `POST` | `/system/recommend` |  |
| `POST` | `/system/recommend/stream` | Same ranking as /system/recommend, streamed as SSE so the UI can show live per-candidate progress instead of a single blocking spinner. |
| `POST` | `/system/set-default` | Persist the chosen profile as the config's default_profile. |
| `POST` | `/system/set-enabled` | Flip a saved profile's enabled flag so Auto-pick can consider it. |
| `GET` | `/system/status` |  |
| `GET` | `/system/update-check` |  |

## Model lifecycle (profiles)

Pull, serve, stop, switch and free memory for profiles.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/models/delete` | Delete a model from disk (frees disk space). Ollama only. |
| `POST` | `/models/free` | Unload every model LocalDeploy has loaded (the 'free memory' reset): Ollama's, Strata, and the servers it started. |
| `POST` | `/models/import-url` |  |
| `POST` | `/models/pull` |  |
| `POST` | `/models/serve` |  |
| `POST` | `/models/stop` |  |
| `POST` | `/models/switch` |  |

## Registry

Installed Ollama models and update checks.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/registry/check-updates` |  |
| `GET` | `/registry/installed` |  |
| `POST` | `/registry/library-tags` | Every published tag of one Ollama library model - so 'pull this exact quant' is a click on a real tag instead of guessing tag-name conventions. |
| `GET` | `/registry/providers` | Inventory models exposed by supported loopback inference runtimes. |
| `POST` | `/registry/recommend` |  |
| `POST` | `/registry/search-models` | One query, every source: the Ollama library, Hugging Face GGUF repos, and ModelScope GGUF repos, fetched in parallel and returned as one normalized list (source is a field, not a user decision). |
| `POST` | `/registry/search-ollama-library` | Search the public Ollama library (an empty query returns the popular list). |
| `POST` | `/registry/starter-pack` |  |

## Benchmark

Question sets, runs and report cards.

| Method | Path | What it does |
| --- | --- | --- |
| `POST` | `/benchmark` |  |
| `POST` | `/benchmark/compare` |  |
| `POST` | `/benchmark/context-sweep` |  |
| `GET` | `/benchmark/example` |  |
| `POST` | `/benchmark/export` |  |
| `GET` | `/benchmark/history` |  |
| `POST` | `/benchmark/history/delete` |  |
| `POST` | `/benchmark/history/save` |  |
| `GET` | `/benchmark/packs` |  |
| `POST` | `/benchmark/run` |  |
| `GET` | `/benchmark/test-bench` |  |
| `POST` | `/benchmark/validate` |  |

## Other

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/` | Ollama clients check the server with HEAD / before anything else. A browser asks for a page (Accept: text/html) and is sent to the web UI instead: someone who types the gateway's address wants LocalDeploy, not the heartbeat. |
| `POST` | `/chat` |  |
| `POST` | `/estimate` |  |
| `GET` | `/favicon.ico` |  |
| `GET` | `/health` |  |
| `DELETE GET POST` | `/mcp` | MCP tools for agents (streamable HTTP): models, what fits this machine, what runs. See docs/CLIENTS.md. |
| `GET` | `/models` |  |
| `GET` | `/profiles` |  |
| `POST` | `/profiles/delete` | Remove a profile from the live config (e.g. an orphan or a deleted model). |
| `POST` | `/profiles/upsert` | Create a profile for `model_id`, or patch an existing profile's tuning. |
| `POST` | `/rerank` |  |
| `POST` | `/vision` |  |

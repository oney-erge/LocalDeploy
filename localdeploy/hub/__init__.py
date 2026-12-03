"""LocalDeploy hub: one place to find, deploy, run side by side and serve local models.

The hub separates four ideas that a profile used to mix:

- a **model file** (GGUF, Ollama blob, Strata pack, safetensors repo), found by scanning the stores on disk;
- a **deployment**: one model file on one engine, with its settings and memory footprint;
- a **name** that clients use (``local/coder``), mapped to a deployment so the model behind it can change;
- a **group**: deployments that are started together, exclusively or side by side.

Engines (Ollama, llama.cpp, Strata, Afterimage, vLLM) are plug-ins with one interface
(``engines.base.Engine``). The scheduler admits deployments against the machine's VRAM and RAM
budget, evicts idle ones, and loads a deployment on the first request for its name. The proxy
forwards OpenAI and Anthropic requests unchanged to the engine that serves them.

Existing profiles keep working: every profile also appears as a deployment (``source: profile``).
"""

"""Plain-language explanations of why a model server failed, from its log."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..utils import app_home

# (pattern in the log, explanation, what to do). General patterns across llama.cpp, vLLM, Ollama and Strata.
PATTERNS = [
    (r"out of memory|cudaMalloc failed|CUDA_ERROR_OUT_OF_MEMORY|failed to allocate|unable to allocate|torch\.OutOfMemoryError|insufficient memory",
     "The GPU (or RAM) ran out of memory while {what}.",
     "Lower the context, choose a smaller quant, or stop other models first (Models → Running now)."),
    (r"unknown model architecture|unsupported model architecture|architecture .* not supported|unknown architecture",
     "This engine build cannot run this model's architecture.",
     "Update the engine (Settings → Engines) or run the model on another engine."),
    (r"address already in use|bind.*failed|only one usage of each socket address",
     "Its network port is already taken by another program.",
     "Stop the other program, or let LocalDeploy pick a port (remove the deployment's fixed port)."),
    (r"error while loading shared libraries|Library not loaded|cannot open shared object",
     "The engine needs a system library that is not installed (named in the evidence below).",
     "Install the package that provides it. On Debian/Ubuntu: libgomp.so.1 is in libgomp1, libvulkan.so.1 in "
     "libvulkan1, libcuda.so.1 comes with the NVIDIA driver; or install another build (Settings → Engines)."),
    (r"no such file|failed to open|could not open|file not found|does not exist",
     "A model file is missing or cannot be read.",
     "Download the model again from Discover, or check the deployment's model path."),
    (r"invalid magic|not a gguf|failed to load model|error loading model",
     "The model file could not be loaded (damaged, partial, or a format this engine does not read).",
     "Delete it in Library and download it again."),
    (r"CUDA driver version is insufficient|no CUDA-capable device|cuda.*initialization error",
     "The GPU driver is too old for this engine build, or no GPU is visible.",
     "Update the NVIDIA driver, or use a CPU or Vulkan build."),
    (r"Repository Not Found|401 Client Error|gated repo|Access to model .* is restricted",
     "The model needs a Hugging Face login (gated or private).",
     "Accept the model's license on huggingface.co and set HF_TOKEN."),
]


def explain(log_text: str, what: str = "loading the model") -> Optional[Dict[str, str]]:
    for pattern, problem, action in PATTERNS:
        match = re.search(pattern, log_text, re.I)
        if match:
            line = next((ln.strip() for ln in log_text.splitlines() if re.search(pattern, ln, re.I)), match.group(0))
            return {"problem": problem.format(what=what), "action": action, "evidence": line[:300]}
    return None


def tail(path: Optional[str], lines: int = 200) -> List[str]:
    if not path:
        return []
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 200_000))
            return handle.read().decode("utf-8", "replace").splitlines()[-lines:]
    except OSError:
        return []


def log_path_for(dep: Dict[str, Any], run: Dict[str, Any]) -> Optional[str]:
    """Where a deployment's server writes its log."""
    import os
    from pathlib import Path

    from . import paths

    if run.get("log_path"):
        return run["log_path"]
    if dep.get("engine") == "ollama":
        return str(Path(os.getenv("LOCALAPPDATA", "")) / "Ollama" / "server.log") if os.name == "nt" else str(Path.home() / ".ollama" / "logs" / "server.log")
    if dep.get("engine") == "strata":
        candidate = app_home() / "logs" / f"strata-launch-{dep.get('profile_name') or dep['id']}.log"
        return str(candidate)
    candidate = paths.logs_dir() / f"{dep['id']}.log"
    return str(candidate) if candidate.exists() else None

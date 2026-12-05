"""Decision models in the hub: where they run, how fast, and the files they need.

A decision model answers typed questions about a text (choice, yes/no, score) with a probability per option in one
forward pass (``POST /v1/systemone``). The hub runs GGUF decision models in llama.cpp, like any other deployment of
kind ``decision``. Small ones belong on the CPU: they answer in well under a second there and leave the GPU to the
language models (docs/MODELS.md, "Decision models"). This module picks the device, a share of the CPU threads, and
estimates the answer time, from the measurements in that benchmark.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_NAME = "local/router"
GPU_ONLY_ENGINES = ("vllm",)  # serve decision checkpoints, but only on the GPU
DEVICES = ("auto", "cpu", "gpu")

# Decision models up to this size answer in about a second or less on a CPU (d3-lite, d3-edge); bigger ones are worth
# GPU memory when there is room (d3-nano, d3-mini, d1-3B).
CPU_PARAMS_B = 1.5
# Relative CPU time per parameter for each quantization, from the benchmark (Q4_K_M = 1; Q8_0 about 1.8 times slower).
_QUANT_FACTOR = {"Q4_0": 0.95, "Q4_K_M": 1.0, "Q4_K_S": 1.0, "Q5_K_M": 1.07, "Q5_K_S": 1.05, "Q6_K": 1.05, "Q8_0": 1.8,
                 "BF16": 3.0, "F16": 3.0}
# d3-lite (0.85B) at Q4_K_M answered in about 0.6 s on 8 threads: about 700 ms per billion parameters.
_CPU_MS_PER_B = 700.0
_GPU_MS_BASE, _GPU_MS_PER_B = 45.0, 30.0  # d3-lite 52 ms, d3-nano 81 ms, d3-mini 180 ms on an 8 GB laptop GPU


def physical_cores() -> int:
    try:
        import psutil

        return int(psutil.cpu_count(logical=False) or psutil.cpu_count() or 4)
    except Exception:  # noqa: BLE001
        import os

        return max(1, (os.cpu_count() or 8) // 2)


def default_threads(cores: Optional[int] = None) -> int:
    """A share of the CPU for a decision model that runs next to language models.

    The benchmark measured the contention: next to an 8B model generating, a decision took 1.1 s instead of 0.7 s and
    the language model ran 21% slower. Half the physical cores, between 2 and 8, keeps both usable."""
    cores = cores or physical_cores()
    return max(2, min(8, cores // 2))


def quant_of(name: str) -> Optional[str]:
    match = re.search(r"(?i)(?:^|[-_.])((?:I?Q\d(?:_[A-Z0-9]+)*)|BF16|F16)(?:[-_.]|$)", Path(name).name)
    return match.group(1).upper() if match else None


def latency_ms(params_b: Optional[float], quant: Optional[str], device: str, threads: Optional[int] = None) -> Optional[int]:
    """About how long one decision takes (one short question about a message), from the benchmark's measurements."""
    if not params_b:
        return None
    if device == "gpu":
        return int(_GPU_MS_BASE + _GPU_MS_PER_B * params_b)
    factor = _QUANT_FACTOR.get((quant or "Q8_0").upper(), 1.8)
    scale = (8 / max(1, threads or 8)) ** 0.43  # 0.82 s at 4 threads, 0.61 s at 8, 0.51 s at 16
    return int(_CPU_MS_PER_B * params_b * factor * scale)


def choose_device(device: Optional[str], params_b: Optional[float], size_bytes: Optional[int],
                  machine: Optional[Dict[str, Any]] = None) -> str:
    """cpu or gpu for ``device`` auto: small models on the CPU; bigger ones on the GPU when it has room for them."""
    wanted = (device or "auto").lower()
    if wanted not in DEVICES:
        raise ValueError(f"device must be one of: {', '.join(DEVICES)}.")
    if wanted != "auto":
        return wanted
    if params_b is not None and params_b <= CPU_PARAMS_B:
        return "cpu"
    if machine is None:
        from . import estimator

        machine = estimator.budget()
    free_vram = int(machine.get("vram_free_mb") or 0) - int(machine.get("vram_reserve_mb") or 0)
    need = int((size_bytes or 0) / 2**20) + 1024  # the file plus compute buffers
    return "gpu" if machine.get("vram_total_mb") and free_vram >= need else "cpu"


def deployment_settings(device: str, threads: Optional[int] = None) -> Dict[str, Any]:
    """The llama.cpp settings for a decision deployment on ``device`` (cpu or gpu)."""
    if device == "cpu":
        return {"gpu_layers": 0, "threads": int(threads or default_threads()), "device": "cpu"}
    return {"gpu_layers": 999, "device": "gpu"}


def device_of(dep: Dict[str, Any]) -> str:
    settings = dep.get("settings") or {}
    if settings.get("device") in ("cpu", "gpu"):
        return str(settings["device"])
    return "cpu" if settings.get("gpu_layers") == 0 else "gpu"


def on_cpu(dep: Dict[str, Any]) -> bool:
    """A decision deployment that runs on the CPU: it may run beside a model that otherwise runs alone (Strata)."""
    return dep.get("kind") == "decision" and dep.get("engine") not in GPU_ONLY_ENGINES and device_of(dep) == "cpu"


# --- a question to check a deployment with ---------------------------------------------------------------------------

CHECK_STATE = "Can you fix the failing test in src/parser.py? It says KeyError: 'name'."
CHECK_QUESTIONS = {
    "kind": {"type": "choice", "instructions": "What does the user want?",
             "criteria": {"code": "programming help: code, errors, tests, files",
                          "chat": "small talk or a general question"}},
}


# --- quantize once -----------------------------------------------------------------------------------------------------

def quantized_path(source: Path, quant: str) -> Path:
    """Where the quantized copy of ``source`` goes: next to it, named like the published files (vllm-d3-lite-Q4_K_M)."""
    stem = re.sub(r"(?i)[-_.](?:BF16|F16|F32)$", "", source.stem)
    return source.with_name(f"{stem}-{quant.upper()}.gguf")


def quantize(job: Any, source: Path, quant: str) -> Path:
    """Make ``quant`` from a BF16/F16 GGUF once, with the managed llama.cpp build's llama-quantize. A Q4_K_M of a
    decision model answered about 1.8 times faster than Q8_0 on a CPU with the same accuracy (docs/MODELS.md)."""
    from .engines.llamacpp import find_server

    target = quantized_path(source, quant)
    if target.exists() and target.stat().st_size > 0:
        return target
    server = find_server(None)
    quantizer = None
    if server:
        found = Path(server).with_name("llama-quantize.exe" if str(server).endswith(".exe") else "llama-quantize")
        quantizer = found if found.exists() else None
    if not quantizer:
        raise RuntimeError("Making a quantized file needs llama.cpp's llama-quantize. Install llama.cpp from Settings, "
                           "or pick a published file (Q8_0) instead.")
    if job:
        job.update(phase="quantize", message=f"Making {target.name} from {source.name} (once)")
    partial = target.with_suffix(".part")
    result = subprocess.run([str(quantizer), str(source), str(partial), quant.upper()], capture_output=True, text=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=3600)
    if result.returncode != 0 or not partial.exists():
        partial.unlink(missing_ok=True)
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"llama-quantize failed: {' '.join(tail)}")
    partial.replace(target)
    return target

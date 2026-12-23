"""Which other programs hold the memory a model needs.

One answer for the recommendations, the scheduler's refusal and the doctor, so a person reads which program to close
instead of only that memory is short.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from .. import machine

LARGE_MB = 256  # a program holding less than this is not worth closing
MOST_NAMED = 3


def _own_processes() -> set:
    """LocalDeploy and the servers it started: it can stop those itself."""
    from . import state

    try:
        return {os.getpid(), *(int(run["pid"]) for run in state.all_runs() if run.get("pid"))}
    except Exception:  # noqa: BLE001 - no state to read: only this process is known
        return {os.getpid()}


def _enough(rows: List[Dict[str, Any]], short_mb: int, memory: str) -> List[Dict[str, Any]]:
    """The largest holders, until what they hold covers the shortage."""
    named: List[Dict[str, Any]] = []
    for row in rows:
        if len(named) == MOST_NAMED or sum(item["mb"] for item in named) >= short_mb:
            break
        named.append({"name": row["name"], "memory": memory, "mb": row["vram_mb" if memory == "GPU" else "ram_mb"]})
    return named


def holders(short_vram_mb: int = 0, short_ram_mb: int = 0) -> List[Dict[str, Any]]:
    """Programs to close to free this much: {name, memory ("GPU" or "RAM"), mb}. Ollama's models are left out, because
    LocalDeploy unloads those itself."""
    own, found = _own_processes(), []
    if short_vram_mb > 0:
        rows = [r for r in machine.gpu_processes(LARGE_MB) if r["pid"] not in own and not r["name"].lower().startswith("ollama")]
        found += _enough(rows, short_vram_mb, "GPU")
    if short_ram_mb > 0:
        rows = [r for r in machine.ram_programs(2 * LARGE_MB, without=own) if not r["name"].lower().startswith("ollama")]
        found += _enough(rows, short_ram_mb, "RAM")
    return found


def sentence(rows: List[Dict[str, Any]]) -> str:
    """"blender holds 2.0 GB of GPU memory, python (ComfyUI) 1.3 GB", or an empty text when nothing is known."""
    parts = []
    for memory, label in (("GPU", "GPU memory"), ("RAM", "RAM")):
        for index, row in enumerate(r for r in rows if r["memory"] == memory):
            size = f"{row['mb'] / 1024:.1f} GB"
            parts.append(f"{row['name']} {size}" if index else f"{row['name']} holds {size} of {label}")
    return ", ".join(parts)

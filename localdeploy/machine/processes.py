"""Which programs hold GPU memory, and how much each holds."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import nvml, windows

# A program that only runs others: its own name says nothing about what holds the memory.
_INTERPRETERS = {"python", "pythonw", "python3", "node", "java", "javaw"}


def _by_pid() -> Dict[int, Optional[int]]:
    if sys.platform == "win32":
        return {pid: sum(held.values()) for pid, held in windows.process_memory().items()}
    return {pid: row["vram_mb"] for pid, row in nvml.processes().items()}


def process_gpu_mb(pid: Optional[int]) -> Optional[int]:
    """GPU memory one process holds, in MB. None when the system does not report it.

    A start used to be measured as the change in the GPU's total use, which counts whatever other programs allocated or
    freed meanwhile: on a shared GPU a 0.6B model measured 0.9 GB where it held 1.9 GB, and a 0.8B one 4.4 GB."""
    if not pid:
        return None
    try:
        return _by_pid().get(int(pid))
    except (OSError, AttributeError, ValueError):
        return None


def program_name(pid: int) -> str:
    """What a person calls this program: "blender", or "python (ComfyUI)" for a script run by an interpreter."""
    try:
        import psutil

        process = psutil.Process(pid)
        name = Path(process.name()).stem
        if name.lower().rstrip("0123456789.") in _INTERPRETERS:
            try:
                folder = Path(process.cwd()).name
            except (psutil.Error, OSError):
                folder = ""
            return f"{name} ({folder})" if folder else name
        return name
    except Exception:  # noqa: BLE001 - it ended, or belongs to another user
        return f"process {pid}"


def gpu_processes(at_least_mb: int = 0) -> List[Dict[str, Any]]:
    """Programs holding GPU memory, the largest first: {pid, name, vram_mb}. Only those the system gives a figure for."""
    try:
        held = [(pid, mb) for pid, mb in _by_pid().items() if mb and mb >= at_least_mb]
    except (OSError, AttributeError, ValueError):
        return []
    return [{"pid": pid, "name": program_name(pid), "vram_mb": mb} for pid, mb in sorted(held, key=lambda row: -row[1])]

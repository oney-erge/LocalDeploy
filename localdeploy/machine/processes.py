"""Which programs hold GPU memory and RAM, and how much each holds."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
        if _is_interpreter(name):
            try:
                folder = Path(process.cwd()).name
            except (psutil.Error, OSError):
                folder = ""
            return f"{name} ({folder})" if folder else name
        return name
    except Exception:  # noqa: BLE001 - it ended, or belongs to another user
        return f"process {pid}"


def _is_interpreter(name: str) -> bool:
    return name.lower().rstrip("0123456789.") in _INTERPRETERS


def _part_of_the_system(pid: int) -> bool:
    """Windows' own programs (the desktop, the antivirus): nobody can close them to make room."""
    if sys.platform != "win32":
        return False
    try:
        import psutil

        path = Path(psutil.Process(pid).exe())
    except Exception:  # noqa: BLE001 - protected, so not a program a person started
        return True
    system = [os.environ.get("SystemRoot", r"C:\Windows"), str(Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft")]
    return any(path.is_relative_to(folder) for folder in system)


def gpu_processes(at_least_mb: int = 0) -> List[Dict[str, Any]]:
    """Programs holding GPU memory, the largest first: {pid, name, vram_mb}. Only those the system gives a figure for."""
    try:
        held = [(pid, mb) for pid, mb in _by_pid().items() if mb and mb >= at_least_mb]
    except (OSError, AttributeError, ValueError):
        return []
    return [{"pid": pid, "name": program_name(pid), "vram_mb": mb} for pid, mb in sorted(held, key=lambda row: -row[1])
            if not _part_of_the_system(pid)]


def _ram_by_pid() -> List[Tuple[int, str, int]]:
    if sys.platform == "win32":
        return windows.process_ram()
    import psutil

    return [(p.pid, p.info["name"] or "", int(p.info["memory_info"].rss // 1048576))
            for p in psutil.process_iter(["name", "memory_info"]) if p.info["memory_info"]]


def ram_programs(at_least_mb: int = 512, without: Iterable[int] = ()) -> List[Dict[str, Any]]:
    """Programs holding RAM, the largest first: {name, ram_mb, pids}. The processes of one program count together, as a
    browser's do; ``without`` leaves out processes by id."""
    programs: Dict[str, Dict[str, Any]] = {}
    skip = set(without)
    try:
        for pid, file_name, mb in _ram_by_pid():
            if pid in skip or not mb:
                continue
            name = Path(file_name).stem or file_name
            if _is_interpreter(name) and mb >= 128:  # naming one means opening it: only worth it for a large one
                name = program_name(pid)
            row = programs.setdefault(name, {"name": name, "ram_mb": 0, "pids": []})
            row["ram_mb"] += mb
            row["pids"].append(pid)
    except (OSError, AttributeError, ValueError):
        return []
    large = sorted((row for row in programs.values() if row["ram_mb"] >= at_least_mb), key=lambda row: -row["ram_mb"])
    return [row for row in large if not _part_of_the_system(row["pids"][0])]

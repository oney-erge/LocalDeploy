"""Warm page cache: read a recently used, stopped model's file into the operating system's file cache while the machine
is idle, so its next start reads from memory instead of the disk.

Off by default (``"hub": {"speedups": {"warm_page_cache": true}}`` turns it on). It holds no memory of its own: the OS
keeps the file's pages only while RAM is otherwise unused and drops them first under pressure. It only reads, at a
limited rate, when no request came in for a minute, never more than two files at a time, each at most once every six
hours, and only files smaller than half of the available RAM.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, state

CHUNK = 8 * 2**20
RATE_BYTES_PER_S = 400 * 2**20  # a quarter of a typical NVMe drive: reading never competes with a model that starts
MIN_IDLE_S = 60
EVERY_S = 6 * 3600
_LAST: Dict[str, float] = {}
_BUSY = threading.Lock()


def enabled() -> bool:
    return bool(((config.hub_section().get("speedups") or {}).get("warm_page_cache")))


def _model_file(dep: Dict[str, Any]) -> Optional[Path]:
    if dep.get("engine") != "llamacpp":
        return None
    try:
        from .engines.llamacpp import ENGINE

        return Path(ENGINE.resolve_model(dep)["model"])
    except Exception:  # noqa: BLE001
        return None


def choose(now: Optional[float] = None, running: Optional[set] = None) -> List[Path]:
    """The files worth warming now: the two most recently used stopped llama.cpp deployments that fit in half the RAM."""
    from . import estimator

    now = now or time.time()
    machine = estimator.budget()
    room = int(machine.get("ram_available_mb") or 0) * 2**20 // 2
    running = running if running is not None else {r["dep_id"] for r in state.all_runs() if r.get("status") == "running"}
    deps = config.deployments(include_disabled_profiles=True)
    last_used: Dict[str, float] = {}
    for dep_id in deps:
        row = state.latest(dep_id, "last_used")  # recorded when a model stops (scheduler.stop)
        if row:
            last_used[dep_id] = float(row["value"])
    out: List[Path] = []
    for dep_id, dep in sorted(deps.items(), key=lambda kv: -last_used.get(kv[0], 0)):
        if dep_id in running or not last_used.get(dep_id):
            continue
        path = _model_file(dep)
        if not path or not path.exists() or path.stat().st_size > room:
            continue
        if now - _LAST.get(str(path), 0) < EVERY_S:
            continue
        out.append(path)
        if len(out) == 2:
            break
    return out


def warm(path: Path, rate: int = RATE_BYTES_PER_S) -> int:
    """Read the file once, at most ``rate`` bytes a second. Returns the bytes read."""
    read = 0
    started = time.monotonic()
    with open(path, "rb", buffering=0) as handle:
        while True:
            chunk = handle.read(CHUNK)
            if not chunk:
                break
            read += len(chunk)
            ahead = read / rate - (time.monotonic() - started)
            if ahead > 0:
                time.sleep(ahead)
    _LAST[str(path)] = time.time()
    return read


def tick(idle_s: float) -> List[str]:
    """Called by the scheduler's reaper: warm what is worth it when the gateway has been idle long enough."""
    if not enabled() or idle_s < MIN_IDLE_S or not _BUSY.acquire(blocking=False):
        return []
    try:
        files = choose()

        def run() -> None:
            try:
                for path in files:
                    warm(path)
            finally:
                _BUSY.release()

        if not files:
            _BUSY.release()
            return []
        threading.Thread(target=run, name="localdeploy-warm-page-cache", daemon=True).start()
        return [str(p) for p in files]
    except Exception:  # noqa: BLE001 - only an optimization
        if _BUSY.locked():
            _BUSY.release()
        return []

"""Remembering slow probes for a limited time, once per process and safely across threads."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Tuple

STATIC_SECONDS = 600.0  # installed adapters, CPU name, where a tool is: a new driver or an eGPU shows up within this
LIVE_SECONDS = 3.0      # a live reading that needs a separate program

_values: Dict[str, Tuple[float, Any]] = {}
_locks: Dict[str, threading.Lock] = {}
_guard = threading.Lock()


def remember(key: str, seconds: float, read: Callable[[], Any]) -> Any:
    """``read()``'s value, at most ``seconds`` old. Callers that arrive together share one read instead of each
    starting their own (the pages of the UI ask at the same moment). An exception is raised and not remembered."""
    found = _values.get(key)
    if found and time.monotonic() - found[0] < seconds:
        return found[1]
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        found = _values.get(key)
        if found and time.monotonic() - found[0] < seconds:
            return found[1]
        value = read()
        _values[key] = (time.monotonic(), value)
        return value


def forget(key: str = "") -> None:
    """Read ``key`` again next time, or everything (tests, and after an engine or driver install)."""
    if key:
        _values.pop(key, None)
    else:
        _values.clear()

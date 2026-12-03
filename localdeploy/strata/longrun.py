"""Settings that keep a Strata model serving through long agent sessions.

Why agents stop "for no reason", and what this module sets against it:

* the engine is declared dead after 300 s of silence  -> ``engine_silence_s`` raised to an hour;
* the model unloads when idle                          -> ``idle_unload_s`` 0 (never), ``lazy_load`` off;
* runaway thinking eats the whole context              -> ``reasoning_budget_tokens`` caps it, the server then wraps up;
* a call to a tool the client did not declare comes back as plain text, which ends an agent turn
  silently                                              -> ``undeclared_tool_calls: "call"`` lets the client answer with its tool list;
* a requested ``max_tokens`` larger than the room left -> ``fit_max_tokens`` shortens it instead of failing;
* Windows sleeps in the middle of a long run          -> a keep-awake request while the server is up.

Server behaviour goes in Strata's user-wide ``run-defaults.json`` (the documented place, lowest
precedence: a model's own config or a launch flag still wins). Existing keys of the file are kept.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

LONG_RUNNING_DEFAULTS: Dict[str, Any] = {
    "engine_silence_s": 3600,
    "idle_unload_s": 0,
    "lazy_load": False,
    "fit_max_tokens": True,
    "undeclared_tool_calls": "call",
    "reasoning_budget_tokens": 32768,
}


def run_defaults_path() -> Path:
    override = os.getenv("STRATA_RUN_DEFAULTS_PATH")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path(os.getenv("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "run-defaults.json"
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "run-defaults.json"


def apply_long_running(extra: Optional[Dict[str, Any]] = None, path: Optional[Path] = None) -> Dict[str, Any]:
    """Merge the long-running server settings into run-defaults.json. Returns what changed."""
    path = path or run_defaults_path()
    wanted = {**LONG_RUNNING_DEFAULTS, **(extra or {})}
    current: Dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig"))
            current = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            return {"changed": False, "path": str(path), "error": "run-defaults.json is not valid JSON; left untouched."}
    updated = {**current, **wanted}
    changed = sorted(k for k in updated if current.get(k) != updated[k])
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            path.with_name(path.name + f".bak-{time.strftime('%Y%m%d-%H%M%S')}").write_bytes(path.read_bytes())
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return {"changed": bool(changed), "keys": changed, "path": str(path)}


# ------------------------------------------------------------- keep awake ---

_ES_CONTINUOUS, _ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
_state: Dict[str, Any] = {"thread": None, "stop": threading.Event()}


def _hold(stop: threading.Event) -> None:
    """Hold 'system required' on this thread until told to stop; Windows drops it when the thread or process ends."""
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        stop.wait()
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)


def keep_awake(on: bool = True) -> bool:
    """Ask Windows not to sleep while a Strata server is up (display may still turn off). No-op elsewhere. Returns True when active."""
    if sys.platform != "win32":
        return False
    thread = _state["thread"]
    if on and not (thread and thread.is_alive()):
        _state["stop"] = threading.Event()
        _state["thread"] = threading.Thread(target=_hold, args=(_state["stop"],), name="strata-keep-awake", daemon=True)
        _state["thread"].start()
    elif not on and thread and thread.is_alive():
        _state["stop"].set()
        thread.join(timeout=2)
    return bool(_state["thread"] and _state["thread"].is_alive())

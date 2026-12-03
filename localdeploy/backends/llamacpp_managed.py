"""Chat models served by a ``llama-server`` that LocalDeploy starts, switches and stops itself.

A ``llamacpp`` profile with ``"managed": true`` needs no separate launch step and no fixed port. It is a deployment
of the model hub's llama.cpp engine (``hub/config.py`` maps the profile's context, flash attention, KV cache types,
GPU layers, batch sizes, threads, ``server_args`` and ``server_path`` onto it), so one scheduler runs every
llama-server LocalDeploy starts:

- The first request starts ``llama-server`` on a free loopback port, waits until it is ready and forwards to it.
- Several models stay loaded side by side when they fit in VRAM and RAM; when another model needs the room, the
  least recently used idle one is stopped (on an 8 GB card that means one chat model at a time, as before).
- A request holds a lease until its answer is handled. A server with an active request, or whose last request ended
  without an answer (a timeout or a lost connection, so generation may still be running), is not replaced, evicted
  or stopped when idle; an explicit stop reports it busy instead. A stop that fails keeps the server's record.
- A server is restarted with the new settings when its profile changes, restarted after a crash (with back-off),
  stopped after ``idle_stop_seconds`` without a request when the profile sets it, and stopped when LocalDeploy exits.
- A server left over by a LocalDeploy that was killed outright is found from the hub's records on the next start.

``llama-server`` is looked up the same way everywhere (``hub/engines/llamacpp.find_server``): the profile's
``server_path``, ``LLAMACPP_SERVER_PATH``, a build installed from Settings -> Engines, PATH, or a WinGet install.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from ..utils import BackendCallError


def is_managed(profile: Dict[str, Any]) -> bool:
    return str(profile.get("backend", "")).lower() == "llamacpp" and bool(profile.get("managed"))


def _scheduler():
    from ..hub import scheduler

    return scheduler


def _managed_runs() -> List[Dict[str, Any]]:
    """Runs of managed llama.cpp profiles that are up, newest use first."""
    from ..hub import config, state, system

    candidates = [run for run in state.all_runs() if run.get("engine") == "llamacpp"]
    if not candidates:
        return []  # the common case, answered without reading the configuration
    deps = config.deployments(include_disabled_profiles=True)
    runs = []
    for run in candidates:
        dep = deps.get(run["dep_id"]) or {}
        if dep.get("source") == "profile" and dep.get("engine") == "llamacpp" and run.get("status") == "running" \
                and system.pid_alive(run.get("pid")):
            runs.append(run)
    return sorted(runs, key=lambda r: float(r.get("last_used") or 0), reverse=True)


def _not_a_deployment(name: str) -> BackendCallError:
    return BackendCallError(f"Profile '{name}' is not a managed llama.cpp profile (set \"managed\": true and a .gguf "
                            "model_id in config.json).")


def ensure(name: str, profile: Dict[str, Any]) -> str:
    """Make sure the profile's llama-server is running (making room if needed) and return its base URL."""
    from ..hub.engines import EngineError

    scheduler = _scheduler()
    try:
        run = scheduler.ensure_ready(name, reason="request")
    except EngineError as exc:
        if str(exc).startswith("Unknown deployment"):
            raise _not_a_deployment(name) from exc
        raise BackendCallError(f"Could not start llama.cpp for '{name}': {exc}") from exc
    return str(run.get("base_url")).rstrip("/")


@contextmanager
def request_lease(name: str, profile: Dict[str, Any]) -> Iterator[str]:
    """Keep the managed server owned until the full synchronous request ends."""
    from ..hub.engines import EngineError

    scheduler = _scheduler()
    try:
        run = scheduler.acquire(name, reason="request")
    except EngineError as exc:
        if str(exc).startswith("Unknown deployment"):
            raise _not_a_deployment(name) from exc
        raise BackendCallError(f"Could not start llama.cpp for '{name}': {exc}") from exc
    uncertain = False
    try:
        yield str(run.get("base_url")).rstrip("/")
    except Exception as exc:
        uncertain = scheduler.lost_answer(exc)  # a lost response does not prove that generation ended
        raise
    finally:
        scheduler.release(name, uncertain)


def stop_all(*, force: bool = False) -> Optional[str] | bool:
    """Stop every managed profile's server. Returns the stopped profiles (comma-separated), None when none was
    running, or False when active or uncertain work kept one running (the others are still stopped)."""
    from ..hub.engines import EngineError

    scheduler = _scheduler()
    stopped, busy = [], False
    for run in _managed_runs():
        try:
            scheduler.stop(run["dep_id"], "free memory", force=force)
            stopped.append(run["dep_id"])
        except scheduler.Busy:
            busy = True
        except EngineError as exc:
            raise BackendCallError(f"Managed llama-server for '{run['dep_id']}' did not stop: {exc}") from exc
    if busy:
        return False
    return ", ".join(stopped) if stopped else None


def stop_profile(name: str) -> Dict[str, Any]:
    """Stop only the matching managed server, after its requests have ended."""
    from ..hub.engines import EngineError

    scheduler = _scheduler()
    if not any(run["dep_id"] == name for run in _managed_runs()):
        return {"success": False, "confirmed": False, "message": f"Managed profile '{name}' is not loaded."}
    try:
        scheduler.stop(name, "stopped from the UI")
    except scheduler.Busy:
        return {
            "success": False, "confirmed": False, "status": "busy",
            "message": f"Managed profile '{name}' has active or uncertain work; it was not stopped.",
        }
    except EngineError as exc:
        raise BackendCallError(f"Managed llama-server for '{name}' did not stop: {exc}") from exc
    return {"success": True, "confirmed": True, "status": "unloaded", "stopped": name}


def status() -> Dict[str, Any]:
    """The managed servers that are up: ``loaded`` is the most recently used one, ``models`` lists them all."""
    try:
        runs = _managed_runs()
    except Exception:  # noqa: BLE001 - status must never fail
        return {"loaded": None}
    if not runs:
        return {"loaded": None}
    scheduler = _scheduler()
    models = [{"profile": run["dep_id"], "server": str(run.get("base_url") or "").rstrip("/"),
               **scheduler.lease_state(run["dep_id"])} for run in runs]
    first = models[0]
    return {"loaded": first["profile"], "server": first["server"], "active_requests": first["active_requests"],
            "outcome_uncertain": first["outcome_uncertain"], "models": models}


def _stop_at_exit() -> None:
    try:
        stop_all(force=True)
    except Exception:  # noqa: BLE001 - shutting down
        pass


atexit.register(_stop_at_exit)

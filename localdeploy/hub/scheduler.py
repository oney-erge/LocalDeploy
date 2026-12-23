"""Runs several deployments side by side within the machine's VRAM and RAM.

- ``ensure_ready`` starts a deployment if needed (load on first request), first making room by evicting
  idle deployments, least recently used first. Pinned deployments are never evicted; an exclusive
  deployment (Strata) runs alone.
- Footprints are measured after each start and stored, so later decisions use real numbers.
- An idle reaper stops deployments whose idle timeout has passed (vLLM is put to sleep instead).
- Models loaded into Ollama by other clients and Strata launches started elsewhere are counted too.
- A request holds a lease on its deployment (``lease``). A deployment with an active request, or whose last request
  ended without an answer (a timeout or a lost connection, so generation may still be running), is never evicted,
  stopped when idle, or switched away; an explicit stop says it is busy instead.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from . import config, estimator, measurement, pressure, state, system
from .engines import EngineError, get as get_engine, settings_hash

_LOCK = threading.RLock()
_REAPER: Optional[threading.Thread] = None
_REAPER_STOP = threading.Event()
READY_TIMEOUT = 1800


class NoRoom(EngineError):
    """Not enough memory. ``use_reserve``: the model would fit if it may use LocalDeploy's RAM reserve (Start anyway)."""

    def __init__(self, message: str, use_reserve: bool = False) -> None:
        super().__init__(message)
        self.use_reserve = use_reserve


# A deployment started with "Start anyway" (``use_reserve``) may use the RAM reserve down to this much.
RESERVE_FLOOR_MB = 1024


class Busy(EngineError):
    """The deployment is answering a request, or the outcome of its last request is unknown."""


# --- request leases (process-local: one gateway process owns its servers) ---------------------------------------

_LEASES: Dict[str, int] = {}
_UNCERTAIN: set = set()


def busy(dep_id: str) -> bool:
    with _LOCK:
        return bool(_LEASES.get(dep_id)) or dep_id in _UNCERTAIN


def lease_state(dep_id: str) -> Dict[str, Any]:
    with _LOCK:
        return {"active_requests": int(_LEASES.get(dep_id) or 0), "outcome_uncertain": dep_id in _UNCERTAIN}


def _forget_lease(dep_id: str) -> None:
    """The server is gone, so nothing it was generating can still be running."""
    with _LOCK:
        _UNCERTAIN.discard(dep_id)


def acquire(dep_id: str, reason: str = "request") -> Dict[str, Any]:
    """Make the deployment ready and take a lease on it; ``release`` ends the lease. Prefer ``lease``."""
    with _LOCK:
        run = ensure_ready(dep_id, reason=reason)
        _LEASES[dep_id] = _LEASES.get(dep_id, 0) + 1
    return run


def release(dep_id: str, uncertain: bool = False) -> None:
    """End a lease. ``uncertain``: the request ended without an answer, so the server may still be generating."""
    with _LOCK:
        _LEASES[dep_id] = max(0, _LEASES.get(dep_id, 0) - 1)
        if not _LEASES[dep_id]:
            _LEASES.pop(dep_id)
        if uncertain:
            _UNCERTAIN.add(dep_id)
    state.touch(dep_id)


def lost_answer(exc: BaseException) -> bool:
    """Whether a request ended without an answer (a lost connection or a timeout), leaving generation possibly running."""
    import requests

    return isinstance(exc, requests.RequestException) or isinstance(exc.__cause__, requests.RequestException)


@contextmanager
def lease(dep_id: str, reason: str = "request") -> Iterator[Dict[str, Any]]:
    """Make the deployment ready and keep it owned until the request ends. A request that ends without an answer
    (a lost connection or a timeout) leaves the outcome unknown: the server may still be generating, so it is not
    stopped or replaced automatically until it is known to have exited."""
    run = acquire(dep_id, reason)
    uncertain = False
    try:
        yield run
    except Exception as exc:
        uncertain = lost_answer(exc)
        raise
    finally:
        release(dep_id, uncertain)


def _held(resident: Dict[str, Any]) -> bool:
    return bool(resident.get("pinned") or resident.get("busy"))


def _ttl(dep: Dict[str, Any]) -> int:
    if dep.get("pin"):
        return 0
    if dep.get("ttl_minutes") is not None:
        return int(dep["ttl_minutes"])
    return get_engine(dep["engine"]).default_ttl_minutes


def _exclusive(dep: Dict[str, Any]) -> bool:
    if dep.get("exclusive") is not None:
        return bool(dep["exclusive"])
    return get_engine(dep["engine"]).exclusive_default


def _companion(dep: Dict[str, Any]) -> bool:
    """A CPU decision model: it holds no GPU memory and little RAM, so it runs beside a model that otherwise runs alone
    (Strata), in both directions: starting Strata keeps it, and starting it does not stop Strata."""
    from .decisions import on_cpu

    return on_cpu(dep) and dep.get("exclusive") is not True


# --- what is running --------------------------------------------------------------------------------

_RESIDENTS_CACHE: Dict[str, Any] = {"at": 0.0, "value": None}


def invalidate() -> None:
    _RESIDENTS_CACHE["value"] = None


def residents(deps: Optional[Dict[str, Dict[str, Any]]] = None, max_age: float = 0.0) -> List[Dict[str, Any]]:
    """Everything holding memory that the hub knows how to release, with its footprint and last use.

    ``max_age`` lets frequent readers (/v1/models) reuse a result that is a few seconds old."""
    if max_age and _RESIDENTS_CACHE["value"] is not None and time.time() - _RESIDENTS_CACHE["at"] < max_age:
        return _RESIDENTS_CACHE["value"]
    result = _residents(deps)
    _RESIDENTS_CACHE.update({"at": time.time(), "value": result})
    return result


def _residents(deps: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    deps = deps if deps is not None else config.deployments(include_disabled_profiles=True)
    out: List[Dict[str, Any]] = []
    seen: set = set()
    runs = {r["dep_id"]: r for r in state.all_runs()}
    # Managed processes and other hub-started runs.
    for dep_id, run in runs.items():
        dep = deps.get(dep_id)
        if not dep:
            # Unknown here (config edited, or read from another file): forget the run only once its process is gone,
            # so a running server is never orphaned by a config change.
            if run.get("pid") and not system.pid_alive(run["pid"]):
                state.delete_run(dep_id)
            continue
        engine = get_engine(dep["engine"])
        if engine.managed_process and run.get("pid") and not system.pid_alive(run["pid"]):
            _forget_lease(dep_id)
            if run.get("status") == "running":
                _record_crash(dep, run)
            elif run.get("status") not in ("crashed", "failed"):
                state.delete_run(dep_id)
            continue
        if run.get("status") in ("crashed", "failed"):
            continue
        if not engine.managed_process:
            continue  # Ollama and Strata are listed from the engines below
        out.append(_resident(dep, run))
        seen.add(dep_id)
    # Ollama: every loaded model, whoever loaded it.
    ollama = get_engine("ollama")
    by_model: Dict[str, Dict[str, Any]] = {}
    for dep in deps.values():
        if dep["engine"] == "ollama" and not dep.get("duplicate_of"):
            current = by_model.get(str(dep.get("model")))
            if current is None or (dep.get("source") == "hub" and current.get("source") != "hub"):
                by_model[str(dep.get("model"))] = dep
    for loaded in ollama.running():
        dep = by_model.get(str(loaded["model"])) or {"id": f"ollama:{loaded['model']}", "engine": "ollama", "model": loaded["model"], "source": "external"}
        run = runs.get(dep["id"]) or {}
        item = _resident(dep, run)
        item.update({"vram_mb": loaded["vram_mb"], "ram_mb": loaded["ram_mb"], "measured": True})
        out.append(item)
        seen.add(dep["id"])
    # Strata: the profile it is serving now.
    strata = get_engine("strata")
    if strata.running():
        from ..strata import runtime as strata_runtime

        profiles = {d["id"]: d["profile"] for d in deps.values() if d["engine"] == "strata" and d.get("profile")}
        serving = strata_runtime.serving_profiles(profiles) if profiles else []
        for dep_id in serving or [next(iter(profiles), "strata")]:
            dep = deps.get(dep_id) or {"id": dep_id, "engine": "strata", "model": dep_id, "source": "external"}
            out.append(_resident(dep, runs.get(dep_id) or {}))
    unknown = [r for r in out if r.get("vram_mb") is None]
    if len(unknown) == 1:
        gpu = system.gpu_memory()
        if gpu:
            known = sum(int(r.get("vram_mb") or 0) for r in out if r is not unknown[0])
            unknown[0].update({"vram_mb": max(0, gpu["used_mb"] - known), "approximate": True})
    return out


def _resident(dep: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dep_id": dep["id"], "engine": dep["engine"], "model": dep.get("model"), "pid": run.get("pid"), "port": run.get("port"),
        "vram_mb": run.get("vram_mb"), "ram_mb": run.get("ram_mb"), "last_used": run.get("last_used") or run.get("ready_at") or 0,
        "started_at": run.get("started_at"), "pinned": bool(dep.get("pin")), "busy": busy(dep["id"]),
        "exclusive": _exclusive(dep) if dep.get("engine") else False,
        "ttl_minutes": _ttl(dep) if dep.get("engine") else None, "status": run.get("status") or "running",
        "source": dep.get("source"), "log_path": run.get("log_path"),
        "kind": dep.get("kind", "chat"), "companion": _companion(dep) if dep.get("engine") else False,
    }


CRASH_BACKOFF_S = (30, 120, 600)
CRASH_WINDOW_S = 1800


def _record_crash(dep: Dict[str, Any], run: Dict[str, Any]) -> None:
    """A server LocalDeploy started has died: explain why from its log, and plan a restart with back-off."""
    from . import failures

    lines = failures.tail(run.get("log_path"), 120)
    why = failures.explain("\n".join(lines), "running")
    state.record(dep["id"], settings_hash(dep), "crash", 1, {"why": why})
    crashes = state.count(dep["id"], "crash", time.time() - CRASH_WINDOW_S)
    allowed = dep.get("restart", True) and crashes <= len(CRASH_BACKOFF_S)
    delay = CRASH_BACKOFF_S[min(crashes, len(CRASH_BACKOFF_S)) - 1]
    status = "crashed" if allowed else "failed"
    state.save_run(dep["id"], status=status, extra={**(run.get("extra") or {}), "why": why, "crashes": crashes,
                                                     "next_retry": time.time() + delay if allowed else None})
    reason = f": {why['problem']} {why['action']}" if why else ""
    plan = f" Restarting in {delay} s." if allowed else " Not restarting (crashed 3 times in 30 minutes)."
    state.event("crashed", f"{dep['id']} stopped unexpectedly{reason}{plan}", dep["id"])


def restart_crashed(now: Optional[float] = None) -> List[str]:
    now = now or time.time()
    restarted = []
    for run in state.all_runs():
        extra = run.get("extra") or {}
        if run.get("status") != "crashed" or now < float(extra.get("next_retry") or 0):
            continue
        try:
            start(run["dep_id"], reason="restart after a crash")
            restarted.append(run["dep_id"])
        except Exception as exc:  # noqa: BLE001 - try again on the next tick, within the back-off budget
            state.save_run(run["dep_id"], status="failed")
            state.event("error", f"restart of {run['dep_id']} failed: {exc}", run["dep_id"])
    return restarted


def is_running(dep_id: str) -> bool:
    return any(r["dep_id"] == dep_id for r in residents())


# --- admission -------------------------------------------------------------------------------------

def plan(dep: Dict[str, Any], current: Optional[List[Dict[str, Any]]] = None, machine: Optional[Dict[str, Any]] = None,
         protect: Optional[set] = None) -> Dict[str, Any]:
    """Which residents must go so ``dep`` fits. Does not change anything.

    ``protect`` lists deployments that must stay (the other members of a group being started)."""
    protect = protect or set()
    machine = machine or estimator.budget()
    current = [r for r in (current if current is not None else residents()) if r["dep_id"] != dep["id"]]
    est = estimator.estimate(dep, machine=machine)
    need_vram = int(est.get("vram_mb") or 0)
    # A GPU reading may be available without a process RAM reading for that launch.
    need_ram = int((est.get("estimated_ram_mb") if est.get("ram_mb") is None else est["ram_mb"]) or 0)
    # Never below zero: a model that needs no VRAM fits on a machine without a GPU (or with unified memory).
    free_vram = max(0, (machine.get("vram_free_mb") or 0) - machine["vram_reserve_mb"])
    reserve_ram = machine["ram_reserve_mb"]
    if dep.get("use_reserve"):
        reserve_ram = min(reserve_ram, RESERVE_FLOOR_MB)  # its owner chose Start anyway for it
    available_ram = machine.get("ram_available_mb") or 0
    free_ram = max(0, available_ram - reserve_ram)
    evict: List[Dict[str, Any]] = []
    blocked: List[str] = []
    if _exclusive(dep):
        evict = [r for r in current if not _held(r) and not r.get("companion")]
        blocked = [r["dep_id"] for r in current if _held(r) and not r.get("companion")]
    elif _companion(dep):
        evict, blocked = [], []
    else:
        evict = [r for r in current if r["exclusive"] and not _held(r)]
        blocked = [r["dep_id"] for r in current if r["exclusive"] and _held(r)]
    if blocked:
        return {"fits": False, "estimate": est, "evict": [],
                "reason": f"Deployments that are pinned or answering a request are in the way: {', '.join(blocked)}. "
                          "Wait for the request, or unpin or stop them first."}
    if _exclusive(dep):
        # It runs alone and sizes itself to the memory it finds (Strata fills the GPU with expert cache), so everything
        # else is stopped and the engine's own memory check decides whether it can start.
        return {"fits": True, "estimate": est, "evict": evict, "reason": "runs alone" + (f": stopping {', '.join(r['dep_id'] for r in evict)}" if evict else "")}
    freed_vram = sum(int(r.get("vram_mb") or 0) for r in evict)
    freed_ram = sum(int(r.get("ram_mb") or 0) for r in evict)
    if dep["engine"] == "strata":
        need_vram = int(machine.get("vram_total_mb") or 0) - machine["vram_reserve_mb"]
        need_ram = 0  # Strata's own memory check runs inside its deploy and refuses when RAM is short
    for candidate in sorted((r for r in current if r not in evict and not _held(r) and r["dep_id"] not in protect),
                            key=lambda r: r["last_used"] or 0):
        short_vram = need_vram > free_vram + freed_vram
        short_ram = need_ram > free_ram + freed_ram
        if not (short_vram or short_ram):
            break
        if not ((short_vram and int(candidate.get("vram_mb") or 0) > 0) or (short_ram and int(candidate.get("ram_mb") or 0) > 0)):
            continue  # stopping it would free nothing that is short (a CPU-only model when VRAM is the problem)
        evict.append(candidate)
        freed_vram += int(candidate.get("vram_mb") or 0)
        freed_ram += int(candidate.get("ram_mb") or 0)
    fits_vram = need_vram <= free_vram + freed_vram
    fits_ram = need_ram <= free_ram + freed_ram
    partial_ok = dep["engine"] in ("llamacpp", "ollama") and est.get("basis") in ("gguf", "measured")
    if not fits_vram and partial_ok and fits_ram:
        # llama.cpp --fit and Ollama place what does not fit in RAM; accept a slower start over refusing.
        # Change only the budget. The cache layout, projector and launch settings still apply.
        reduced = estimator.estimate(dep, vram_budget_mb=max(0, free_vram + freed_vram), machine=machine)
        if reduced.get("basis") == "gguf" and reduced["ram_mb"] <= free_ram + freed_ram:
            return {"fits": True, "estimate": est, "evict": evict, "degraded": reduced,
                    "reason": f"Runs with {reduced['placement']} placement ({estimator.SPEED_CLASS[reduced['placement']]})."}
    if not (fits_vram and fits_ram):
        short = []
        def gb(need: int, room: int) -> str:
            # Enough digits that "needs 1.2 GB, 1.2 GB can be freed" never reads as a contradiction.
            digits = 1 if f"{need / 1024:.1f}" != f"{max(0, room) / 1024:.1f}" else 2
            return f"needs {need / 1024:.{digits}f} GB, {max(0, room) / 1024:.{digits}f} GB can be freed"

        if not fits_vram:
            short.append(f"VRAM: {gb(need_vram, free_vram + freed_vram)}")
        if not fits_ram:
            short.append(f"RAM: {gb(need_ram, free_ram + freed_ram)} ({available_ram / 1024:.1f} GB is free and LocalDeploy keeps "
                         f"{reserve_ram / 1024:.1f} GB of it for other programs: close some, or keep less free in Settings, "
                         "Memory budget)")
        busy_now = [r["dep_id"] for r in current if r.get("busy")]
        if busy_now:
            short.append(f"{', '.join(busy_now)} cannot be stopped while answering a request")
        held_by = pressure.sentence(pressure.holders(need_vram - free_vram - freed_vram, need_ram - free_ram - freed_ram))
        if held_by:
            short.append(f"{held_by}: close it to make room")
        # Only the reserve is in the way: it would start if it could use the reserve down to the floor.
        use_reserve = (fits_vram and not fits_ram and reserve_ram > RESERVE_FLOOR_MB
                       and need_ram <= max(0, available_ram - RESERVE_FLOOR_MB) + freed_ram)
        return {"fits": False, "estimate": est, "evict": evict, "use_reserve": use_reserve,
                "reason": "Not enough memory. " + "; ".join(short) + "."}
    return {"fits": True, "estimate": est, "evict": evict, "reason": "fits" if not evict else f"after stopping {', '.join(r['dep_id'] for r in evict)}"}


# --- start / stop --------------------------------------------------------------------------------------

def _log(job: Any, text: str) -> None:
    if job is not None:
        job.log(text)


def stop(dep_id: str, reason: str = "requested", job: Any = None, force: bool = False) -> Dict[str, Any]:
    with _LOCK:
        if not force and busy(dep_id):
            raise Busy(f"{dep_id} is answering a request, or its last request ended without an answer and may still be "
                       "running; it was not stopped. Wait for it, or restart LocalDeploy to stop it.")
        deps = config.deployments(include_disabled_profiles=True)
        dep = deps.get(dep_id)
        if dep is None and dep_id.startswith("ollama:"):
            dep = {"id": dep_id, "engine": "ollama", "model": dep_id[len("ollama:"):]}
        if dep is None:
            raise EngineError(f"Unknown deployment '{dep_id}'.")
        run = state.get_run(dep_id) or {}
        engine = get_engine(dep["engine"])
        _log(job, f"stopping {dep_id} ({reason})")
        try:
            engine.stop(dep, run)
        finally:
            invalidate()
        if run.get("last_used") or run.get("ready_at"):  # outlives the run record: what was used recently (prefetch.py)
            state.record(dep_id, str(run.get("settings_hash") or ""), "last_used", float(run.get("last_used") or run.get("ready_at")))
        state.delete_run(dep_id)
        _forget_lease(dep_id)
        state.event("stopped", f"{dep_id} stopped: {reason}", dep_id)
        return {"stopped": dep_id, "reason": reason}


def ensure_ready(dep_id: str, job: Any = None, reason: str = "request", protect: Optional[set] = None) -> Dict[str, Any]:
    """Return the run of a ready deployment, starting it (and making room) when needed."""
    deps = config.deployments(include_disabled_profiles=True)
    dep = deps.get(dep_id)
    if not dep:
        raise EngineError(f"Unknown deployment '{dep_id}'.")
    engine = get_engine(dep["engine"])
    run = state.get_run(dep_id)
    if run and run.get("status") == "sleeping" and engine.supports_sleep:
        with _LOCK:
            engine.wake(dep, run)
            run = state.save_run(dep_id, status="running", last_used=time.time())
            state.event("woke", f"{dep_id} woke from sleep", dep_id)
        return run
    if (run and run.get("status") == "running" and engine.managed_process and run.get("settings_hash")
            and run["settings_hash"] != settings_hash(dep) and not busy(dep_id) and system.pid_alive(run.get("pid"))):
        # Its settings changed since it started (a profile was edited): start it again with the new ones.
        stop(dep_id, "settings changed", job)
        run = None
    if run and run.get("status") == "running" and (not engine.managed_process or system.pid_alive(run.get("pid"))) and engine.ready(dep, run):
        state.touch(dep_id)
        return run
    if not engine.managed_process:
        # A busy server can miss a short health check; when its engine says this model is running, wait for it to
        # answer instead of restarting it (restarting Strata costs a minute and drops its caches).
        deadline = time.time() + (READY_GRACE_S if _engine_runs(engine, dep) else 0)
        while True:
            if engine.ready(dep, run or {}):
                return state.save_run(dep_id, engine=dep["engine"], status="running", base_url=engine.base_url(dep, run or {}),
                                      last_used=time.time(), started_at=(run or {}).get("started_at") or time.time())
            if time.time() >= deadline:
                break
            time.sleep(2.0)
        if _engine_runs(engine, dep):
            raise EngineError(f"{dep_id} is running but did not answer for {READY_GRACE_S} s; it was left running. Check its log.")
    return start(dep_id, job=job, reason=reason, protect=protect)


READY_GRACE_S = 120


def _engine_runs(engine: Any, dep: Dict[str, Any]) -> bool:
    """Whether a self-managed engine (Strata, Ollama) reports this deployment's model as loaded."""
    try:
        loaded = engine.running()
    except Exception:  # noqa: BLE001
        return False
    if dep["engine"] == "strata":
        from ..strata import runtime as strata_runtime

        launch = strata_runtime.launch_id(dep.get("profile") or {}) if dep.get("profile") else None
        return any(str(item.get("model")) == str(launch) for item in loaded) if launch else bool(loaded)
    return any(str(item.get("model")) == str(dep.get("model")) for item in loaded)


def start(dep_id: str, job: Any = None, reason: str = "requested", protect: Optional[set] = None) -> Dict[str, Any]:
    with _LOCK:
        deps = config.deployments(include_disabled_profiles=True)
        dep = deps.get(dep_id)
        if not dep:
            raise EngineError(f"Unknown deployment '{dep_id}'.")
        engine = get_engine(dep["engine"])
        if engine.detect().get("installed") is False:  # None: launching it looks where detect() may not
            raise EngineError(f"{engine.title} is not installed.")
        if not engine.model_present(dep):
            raise EngineError(f"The model for {dep_id} is not on this machine ({dep.get('model')}). Pull or download it first.")
        decision = plan(dep, protect=protect)
        if not decision["fits"]:
            raise NoRoom(decision["reason"], bool(decision.get("use_reserve")))
        for victim in decision["evict"]:
            # Sleeping keeps the weights in RAM; a deployment that runs alone needs that RAM too, so stop instead.
            if victim.get("exclusive") or _exclusive(dep) or not get_engine(victim["engine"]).supports_sleep:
                stop(victim["dep_id"], f"making room for {dep_id}", job)
            else:
                vdep = deps.get(victim["dep_id"])
                vrun = state.get_run(victim["dep_id"]) or {}
                get_engine(victim["engine"]).sleep(vdep, vrun)  # type: ignore[arg-type]
                state.save_run(victim["dep_id"], status="sleeping")
                state.event("slept", f"{victim['dep_id']} put to sleep for {dep_id}", victim["dep_id"])
        to_launch = dep
        if decision.get("degraded"):
            _log(job, decision["reason"])
            to_launch = engine.as_planned(dep, decision["degraded"]["placement"], int(estimator.budget()["vram_reserve_mb"]))
        if hasattr(engine, "prepare") and dep.get("engine") == "afterimage" and not (state.latest(dep_id, "prepared")):
            engine.prepare(dep, job)  # type: ignore[attr-defined]
            state.record(dep_id, settings_hash(dep), "prepared", 1)
        before = system.gpu_memory() or {}
        taken = [r["port"] for r in state.all_runs() if r.get("port")]
        ports = config.hub_section().get("ports") or {}
        port = int(dep.get("port") or 0) or (system.find_free_port(int(ports.get("start", 8100)), int(ports.get("end", 8199)), taken)
                                            if engine.managed_process else 0)
        started_at = time.time()
        state.event("starting", f"{dep_id} starting on {engine.title} ({reason})", dep_id)
        _log(job, f"starting {dep_id} on {engine.title}" + (f" port {port}" if port else ""))
        invalidate()
        digest = settings_hash(dep)
        launched = engine.launch(to_launch, port, job)
        run = state.save_run(dep_id, engine=dep["engine"], status="starting", started_at=started_at, last_used=started_at,
                             settings_hash=digest, **launched)
        deadline = time.time() + READY_TIMEOUT
        while not engine.ready(dep, run):
            if job is not None:
                job.check_cancel()
            if engine.managed_process and run.get("pid") and not system.pid_alive(run["pid"]):
                state.delete_run(dep_id)
                from . import failures

                log = _tail(run.get("log_path"), 60)
                why = failures.explain(log, "loading the model")
                plain = f"{why['problem']} {why['action']} ({why['evidence']})\n" if why else ""
                raise EngineError(f"{dep_id} exited while starting. {plain}Last log lines:\n{_tail(run.get('log_path'))}")
            if time.time() > deadline:
                engine.stop(dep, run)
                state.delete_run(dep_id)
                raise EngineError(f"{dep_id} did not become ready within {READY_TIMEOUT // 60} minutes.")
            time.sleep(1.0)
        load_seconds = time.time() - started_at
        extra = engine.after_ready(dep, run, job) if hasattr(engine, "after_ready") else {}  # type: ignore[attr-defined]
        time.sleep(1.0)
        after = system.gpu_memory() or {}
        measured = engine.footprint(dep, run)
        vram = measured.get("vram_mb")
        source = "process" if dep["engine"] == "llamacpp" else "engine"
        if vram is None and before and after:
            vram = max(0, after["used_mb"] - before["used_mb"])
            source = "gpu_delta"
        ram = measured.get("ram_mb")
        full = int((decision.get("estimate") or {}).get("full_gpu_vram_mb") or 0)
        cpu_by_design = (dep.get("settings") or {}).get("gpu_layers") == 0
        if not engine.loads_at_start:
            vram = ram = None  # nothing is loaded yet; a start-time number would understate the footprint
        partial = bool(vram is not None and full and engine.managed_process and not cpu_by_design and vram < full * 0.6)
        measurement.record(dep, digest, launched, source, vram, ram, partial, observed_context=measured.get("context"))
        if partial:
            # llama.cpp --fit placed part of the model in RAM because VRAM was short; that number describes this
            # start, not the deployment, so it must not replace the estimate for later decisions.
            _log(job, f"{dep_id} started partly on the CPU ({vram} MB on the GPU of {full} MB for a full load)")
        state.record(dep_id, digest, "load_seconds", load_seconds)
        run = state.save_run(dep_id, status="running", ready_at=time.time(), vram_mb=vram, ram_mb=ram,
                             extra={**(run.get("extra") or {}), **(extra or {})})
        state.event("ready", f"{dep_id} ready in {load_seconds:.1f}s, {((vram or 0) / 1024):.1f} GB VRAM", dep_id)
        _log(job, f"{dep_id} ready in {load_seconds:.1f}s; VRAM {vram} MB, RAM {ram} MB")
        ensure_reaper()
        return run


def _tail(path: Optional[str], lines: int = 12) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - 8000))
            return "\n".join(handle.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError:
        return ""


def start_group(name: str, job: Any = None) -> Dict[str, Any]:
    group = config.groups().get(name)
    if not group:
        raise EngineError(f"Unknown group '{name}'.")
    members = list(group.get("members") or [])
    if group.get("mode") == "exclusive":
        for resident in residents():
            if resident["dep_id"] not in members and not resident["pinned"]:
                stop(resident["dep_id"], f"group {name} is exclusive", job)
    started: List[str] = []
    for member in members:
        try:
            ensure_ready(member, job=job, reason=f"group {name}", protect=set(started))
        except NoRoom as exc:
            raise NoRoom(f"Group {name} does not fit together: {member} cannot start next to {', '.join(started)}. {exc} "
                         "Lower a member's context, or move one to another group.") from exc
        started.append(member)
    return {"group": name, "started": started}


# --- idle reaper -----------------------------------------------------------------------------------------

def reap_idle(now: Optional[float] = None) -> List[str]:
    now = now or time.time()
    stopped = []
    deps = config.deployments(include_disabled_profiles=True)
    for run in state.all_runs():
        dep = deps.get(run["dep_id"])
        if not dep or run.get("status") not in ("running",) or busy(run["dep_id"]):
            continue
        engine = get_engine(dep["engine"])
        ttl = _ttl(dep)
        if ttl <= 0 or dep["engine"] == "ollama":
            continue  # Ollama unloads by itself (keep_alive); 0 means stay loaded
        last = next((float(run[k]) for k in ("last_used", "ready_at", "started_at") if run.get(k) is not None), now)
        if now - last > ttl * 60:
            try:
                if engine.supports_sleep:
                    engine.sleep(dep, run)
                    state.save_run(dep["id"], status="sleeping")
                    state.event("slept", f"{dep['id']} idle for {ttl} min, put to sleep", dep["id"])
                else:
                    stop(dep["id"], f"idle for {ttl} min")
                stopped.append(dep["id"])
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the reaper
                state.event("error", f"idle stop of {dep['id']} failed: {exc}", dep["id"])
    return stopped


def ensure_reaper(interval: float = 30.0) -> None:
    global _REAPER
    if not system.ALLOW_CHANGES or (_REAPER and _REAPER.is_alive()):
        return

    def loop() -> None:
        while not _REAPER_STOP.wait(interval):
            try:
                residents()  # notices servers that died
                reap_idle()
                restart_crashed()
                from . import prefetch

                last = max((float(r.get("last_used") or 0) for r in state.all_runs()), default=0.0)
                prefetch.tick(time.time() - last)
            except Exception:  # noqa: BLE001
                pass

    _REAPER = threading.Thread(target=loop, name="localdeploy-idle-reaper", daemon=True)
    _REAPER.start()


def stop_managed(job: Any = None, force: bool = True, skipped: Optional[List[str]] = None) -> List[str]:
    """Stop every process LocalDeploy started itself (llama.cpp, vLLM, Afterimage), by the PIDs it recorded.
    Ollama and Strata manage their own processes and are left alone. Used by scripts/stop.ps1 and at exit.

    With ``force=False`` a deployment that is busy (see ``lease``) is left running and its id added to ``skipped``."""
    stopped: List[str] = []
    deps = config.deployments(include_disabled_profiles=True)
    for run in state.all_runs():
        dep = deps.get(run["dep_id"])
        engine = get_engine(dep["engine"]) if dep else get_engine(str(run.get("engine") or "llamacpp"))
        if not engine.managed_process:
            continue
        if not force and busy(run["dep_id"]):
            if skipped is not None:
                skipped.append(run["dep_id"])
            continue
        try:
            if dep:
                engine.stop(dep, run)
            elif run.get("pid") and system.pid_alive(run["pid"]):
                system.kill_tree(int(run["pid"]))
            stopped.append(run["dep_id"])
        except Exception as exc:  # noqa: BLE001 - keep stopping the others
            _log(job, f"could not stop {run['dep_id']}: {exc}")
        state.delete_run(run["dep_id"])
        _forget_lease(run["dep_id"])
        state.event("stopped", f"{run['dep_id']} stopped" + (": LocalDeploy is shutting down" if force else ""), run["dep_id"])
    invalidate()
    return stopped

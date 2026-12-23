"""Deploy, stop and switch Strata models.

Deploying is ``strata launch --yes --no-tui`` with the flags from the profile's
``strata`` block; this module adds what LocalDeploy owns on top of that: a memory
pre-flight, GPU hand-over from other LocalDeploy backends, readiness checks that look at the
real server (not just the exit code), a warm-up generation, and Kilo registration.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


from ..machine import loopback
from ..backends.strata import auth_headers, served_model_id, strata_health
from ..utils import is_loopback_url
from . import catalog, cli, downloads, fit, longrun, monitor
from ..jobs import Job
from .profile import base_url_of, context_of, launch_flags, strata_block, validate

_LAUNCH_NOTES = ("[X]", "error", "failed", "refus", "cannot", "could not")


def disk_free_gb(path: Optional[str] = None) -> Optional[float]:
    import shutil

    try:
        return shutil.disk_usage(path or str(cli.data_root())).free / 1e9
    except OSError:
        return None


def estimate_profile(profile: Dict[str, Any], hardware: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Memory estimate for a profile on this machine (live free VRAM/RAM unless ``hardware`` is given)."""
    from ..control.hardware import detect_hardware

    block = strata_block(profile)
    entry = catalog.entry_from_block(block)
    state = catalog.installed_state(block.get("family"), block.get("model")) if cli.find_strata() else {"complete": False}
    hw = hardware or detect_hardware()
    base = base_url_of(profile)
    serving = hardware is None and bool(strata_health(base, profile).get("ready"))
    if serving:
        # The VRAM and RAM in use now are held by the Strata server on this port, which a deploy restarts and a
        # stop frees, so "free now" would only measure Strata itself. Judge the fit on the machine's totals.
        hw = {**hw, "gpus": [{**g, "vram_free_mb": g.get("vram_total_mb")} for g in hw.get("gpus") or []],
              "system": {**(hw.get("system") or {}), "ram_available_mb": None}}
    result = fit.estimate_for_hardware(
        entry, hw,
        context=context_of(profile), kv=str(block.get("kv") or "int8"), vision=str(block.get("vision") or "off"),
        drafting=str(block.get("drafting") or "auto"), disk_free_gb=disk_free_gb(block.get("data_dir")),
        installed=bool(state.get("complete")),
    )
    result["installed"] = bool(state.get("complete"))
    result["files"] = state
    result["serving"] = serving
    if serving:
        result["headline"] = f"Strata is serving on {base} and holds this memory now. Judged on this machine's totals: {result['headline']}"
    return result


def release_other_backends(job: Optional[Job] = None) -> int:
    """Unload Ollama models so Strata gets the GPU. Returns how many were unloaded."""
    try:
        from ..control import _ollama

        count, err = _ollama.unload_all()
    except Exception:  # noqa: BLE001 - Ollama may simply not be installed
        return 0
    if job and count:
        job.log(f"Unloaded {count} Ollama model(s) to free GPU memory.")
    return count


def running_servers() -> List[Dict[str, Any]]:
    return cli.running_launches()


_LAUNCH_IDS: Dict[Tuple[str, ...], str] = {}


def launch_id(profile: Dict[str, Any]) -> Optional[str]:
    """Strata's own name for this profile's launch (the ``profile`` of ``strata launch --plan``, for example
    ``launch-iq3_s-128k``). It depends only on the launch flags, so it is cached per set of flags."""
    key = tuple(launch_flags(strata_block(profile)))
    if key not in _LAUNCH_IDS:
        plan = downloads.plan_for(profile)
        name = (plan.get("plan") or {}).get("profile") if plan.get("ok") else None
        if not name:
            return None
        _LAUNCH_IDS[key] = str(name)
    return _LAUNCH_IDS[key]


def serving_profiles(profiles: Dict[str, Dict[str, Any]], launches: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """Names of the profiles Strata is running now. Several profiles can share a port, so the port alone does
    not say which one is up: match Strata's running launches against each profile's launch name."""
    launches = cli.running_launches() if launches is None else launches
    running = {str(item.get("profile")) for item in launches if item.get("profile")}
    if not running:
        return []
    return [name for name, profile in profiles.items() if launch_id(profile) in running]


def _tail(path: Path, start: int) -> Tuple[List[str], int]:
    try:
        with open(path, "rb") as handle:
            handle.seek(start)
            data = handle.read()
    except OSError:
        return [], start
    text = data.decode("utf-8", errors="replace").replace("\r", "\n")
    return [ln.rstrip() for ln in text.split("\n") if ln.strip()], start + len(data)


def _warmup(profile: Dict[str, Any], base: str) -> Dict[str, Any]:
    """One tiny generation proves the engine really answers (health can be green before the model is usable)."""
    started = time.monotonic()
    body = {"model": served_model_id(base, profile) or profile.get("model_id") or "strata",
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 24, "reasoning_effort": "none", "stream": False}
    response = loopback.post(f"{base}/v1/chat/completions", json=body, headers=auth_headers(profile), timeout=900)
    response.raise_for_status()
    data = response.json()
    message = (data.get("choices") or [{}])[0].get("message") or {}
    text = (message.get("content") or message.get("reasoning_content") or "").strip()
    if not text:
        raise RuntimeError(f"Strata is up but returned an empty answer to the warm-up request: {data}")
    return {"seconds": round(time.monotonic() - started, 1), "reply": text[:60], "usage": data.get("usage")}


def deploy(job: Job, profile_name: str, profile: Dict[str, Any], *, restart: bool = True, force: bool = False,
           sync_kilo: bool = True, max_wait_seconds: int = 3600) -> Dict[str, Any]:
    block = strata_block(profile)
    errors = validate(block)
    if errors:
        raise ValueError(" ".join(errors))
    base = base_url_of(profile)
    if not is_loopback_url(base):
        raise ValueError(f"Refusing non-local Strata URL: {base}")
    if cli.find_strata() is None:
        raise RuntimeError("Strata is not installed. Run scripts/install-strata.ps1 (or POST /strata/install).")

    job.update(phase="preflight", message="Checking memory and files…", percent=2.0)
    files = catalog.installed_state(block.get("family"), block.get("model")) if not block.get("model_path") else {"complete": True}
    if not files.get("complete"):
        raise RuntimeError(f"The model files are not downloaded yet ({files.get('partial_gb', 0)} GB partial). Download the model first.")

    already = running_servers()
    if already:
        job.log("Strata is already serving: " + ", ".join(str(r.get("name") or r.get("profile") or r) for r in already))
    release_other_backends(job)
    estimate = estimate_profile(profile)
    job.log(f"Memory check: {estimate.get('headline')}")
    # A running Strata is replaced below (--restart), so its own VRAM does not count against the new start.
    vram_blocked = [b for b in estimate.get("blockers", []) if "VRAM" in b]
    if estimate.get("severity") == "hard" and not force:
        raise RuntimeError(estimate["headline"])
    if vram_blocked and not already and not force:
        holders = [f"{h['name']} (PID {h['pid']})" for h in monitor.gpu_holders() if h["pid"] != os.getpid()]
        raise RuntimeError(vram_blocked[0] + (f". GPU is held by: {', '.join(holders)}" if holders else "") + ". Free it, or retry with force=true.")

    if block.get("long_running", True):
        applied = longrun.apply_long_running(block.get("server_defaults"))
        job.log(f"Long-running server defaults: {applied.get('keys') or 'already set'} ({applied['path']})")
    argv = cli.launch_command([*launch_flags(block), "--yes", "--no-tui", *(["--restart"] if restart else [])])
    log_path = downloads.logs_dir() / f"strata-launch-{profile_name}.log"
    start_offset = log_path.stat().st_size if log_path.exists() else 0
    job.update(phase="starting", message="Starting Strata (loading the model can take several minutes)…", percent=5.0)
    job.log("launch: " + " ".join(argv[1:]))
    proc = cli.spawn_logged(argv, log_path)
    job.procs.append(proc)
    started = time.monotonic()
    offset = start_offset
    last_activity = started
    ready_info: Dict[str, Any] = {}
    while True:
        job.check_cancel()
        lines, offset = _tail(log_path, offset)
        for line in lines:
            last_activity = time.monotonic()
            job.log(line[:300])
            job.update(message=line[:160])
        code = proc.poll()
        health = strata_health(base, profile, timeout=2.0)
        elapsed = time.monotonic() - started
        job.update(percent=min(95.0, 5.0 + elapsed / max_wait_seconds * 90.0))
        if health.get("ready") and served_model_id(base, profile):
            ready_info = health
            break
        if code is not None and code != 0:
            tail = " | ".join(ln for ln in list(job.lines)[-8:])
            raise RuntimeError(f"`strata launch` stopped with exit code {code} before the server was ready. Log: {log_path}. Last lines: {tail}")
        if code == 0 and not health.get("reachable") and elapsed > 20:
            raise RuntimeError(f"`strata launch` finished but nothing answers at {base}. See {log_path}.")
        if elapsed > max_wait_seconds or time.monotonic() - last_activity > 900:
            proc.terminate()
            raise RuntimeError(f"Strata did not become ready (waited {int(elapsed)}s, no new log output for {int(time.monotonic() - last_activity)}s). See {log_path}.")
        time.sleep(2.0)

    job.update(phase="warmup", message="Server is up. Sending a warm-up request…", percent=96.0)
    served = served_model_id(base, profile)
    warm = _warmup(profile, base)
    job.log(f"warm-up ok in {warm['seconds']}s: {warm['reply']!r}")
    result: Dict[str, Any] = {
        "base_url": base, "served_model": served, "profile": profile_name, "seconds_to_ready": round(time.monotonic() - started, 1),
        "warmup": warm, "log": str(log_path), "health": ready_info.get("health"), "estimate": estimate.get("headline"),
    }
    if sync_kilo:
        try:
            from ..hub import clients

            # Kilo reaches Strata through the gateway name (local/coder or local/<model>), which also starts
            # Strata on the first request when it is not running.
            result["kilo"] = clients.register_deployment(profile_name, "kilo", set_default=True)
        except Exception as exc:  # noqa: BLE001 - editor wiring must never fail a deploy
            result["kilo"] = {"ok": False, "error": str(exc)}
            job.log(f"Kilo sync skipped: {exc}")
    if block.get("long_running", True):
        result["keep_awake"] = longrun.keep_awake(True)
    job.update(phase="ready", message=f"Serving {served} at {base}", percent=100.0)
    return result


def stop(job: Optional[Job] = None, profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stop what ``strata launch`` started, then wait until the port is really free."""
    if cli.find_strata() is None:
        return {"success": False, "error": "Strata is not installed."}
    before = running_servers()
    code, out, err = cli.run(["launch", "--stop", "--output", "json"], timeout=300)
    payload = cli.parse_json_output(out) or {}
    base = base_url_of(profile) if profile else None
    deadline = time.monotonic() + 90
    while base and time.monotonic() < deadline and strata_health(base, profile, timeout=1.0).get("reachable"):
        time.sleep(1.0)
    still = strata_health(base, profile, timeout=1.0).get("reachable") if base else bool(running_servers())
    ok = code == 0 and not still
    if ok:
        longrun.keep_awake(False)
    if job:
        job.log(f"stop: exit {code}; still reachable: {still}")
    return {"success": ok, "was_running": bool(before) or bool(payload), "message": "Strata stopped; GPU memory is free." if ok else (err or out or "Strata did not stop.").strip()[-300:]}

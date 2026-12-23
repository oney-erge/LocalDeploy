"""Live monitoring for a Strata runtime: server state, speed, GPU, RAM, engine process.

Reads only loopback endpoints (``/health``, ``/v1/models``, ``/metrics``, ``/status``,
``/slots``) and ``localdeploy.machine``. Metric names differ between Strata
versions, so values are located by candidate names instead of one fixed schema, and
the raw payload is always available for anything this module does not know about.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..backends.strata import fetch_json, strata_health, strata_models
from ..machine import nvidia_gpus, nvml, process_gpu_mb, ram_memory
from ..machine.processes import program_name
from . import cli
from .profile import base_url_of, context_of

# canonical name -> Strata JSON keys it may appear under (first match wins; checked on the flattened payload)
_CANDIDATES: Dict[str, List[str]] = {
    "decode_tok_s": ["live_tok_s", "decode_tok_s", "gen_tok_s", "tokens_per_second", "tok_s"],
    "prompt_tok_s": ["prompt_tok_s", "prefill_tok_s", "last_prompt_tok_s"],
    "gpu_util_pct": ["gpu_util", "gpu_utilization"],
    "gpu_mem_used_mb": ["vram_used_mb", "gpu_mem_used_mb"],
    "ram_used_gb": ["ram_used_gb"],
    "ram_used_bytes": ["ram_used_bytes"],
    "context_used": ["context_used", "n_ctx_used", "ctx_used", "n_prompt_tokens"],
    "context_limit": ["context_limit", "n_ctx", "max_model_len", "context_length"],
    "context_fill": ["context_fill", "kv_cache_usage_perc", "ctx_fill"],
    "experts_in_vram": ["experts_in_vram", "experts_vram", "gpu_experts"],
    "expert_hit_rate": ["last_hit_rate", "hit_rate", "expert_hit_rate"],
    "requests_running": ["requests_running", "num_requests_running", "active_requests"],
    "state": ["state", "status", "activity"],
}


def flatten(value: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None, depth: int = 0) -> Dict[str, Any]:
    out = {} if out is None else out
    if isinstance(value, dict) and depth < 4:
        for key, item in value.items():
            flatten(item, f"{prefix}{key}.", out, depth + 1)
            if not isinstance(item, (dict, list)):
                out.setdefault(str(key), item)
                out[f"{prefix}{key}"] = item
    return out


def normalize_metrics(raw: Any) -> Dict[str, Any]:
    flat = flatten(raw) if isinstance(raw, dict) else {}
    found: Dict[str, Any] = {}
    for canonical, names in _CANDIDATES.items():
        for name in names:
            if name in flat and flat[name] is not None:
                found[canonical] = flat[name]
                break
    if "ram_used_gb" not in found and isinstance(found.get("ram_used_bytes"), (int, float)):
        found["ram_used_gb"] = round(found["ram_used_bytes"] / 1e9, 2)
    return found


def gpu_live() -> Optional[Dict[str, Any]]:
    """The first NVIDIA GPU, the one Strata runs on, with its live memory, load, temperature and power."""
    gpu = next(iter(nvidia_gpus()), None)
    if gpu is None:
        return None
    return {"name": gpu["name"], "vram_total_mb": gpu["total_mb"], "vram_used_mb": gpu["used_mb"], "vram_free_mb": gpu["free_mb"],
            "util_pct": gpu["utilization_pct"], "temp_c": gpu["temp_c"], "power_w": gpu["power_w"], "power_limit_w": gpu["power_limit_w"]}


def gpu_holders(compute_only: bool = True) -> List[Dict[str, Any]]:
    """Processes using the NVIDIA GPU. ``compute_only`` keeps those that only compute and drops the window-drawing apps
    Windows lists for everything on screen."""
    holders: List[Dict[str, Any]] = []
    for pid, row in nvml.processes().items():
        if compute_only and (row["graphics"] or not row["compute"]):
            continue
        item: Dict[str, Any] = {"pid": pid, "type": "C+G" if row["compute"] and row["graphics"] else "C" if row["compute"] else "G",
                                "name": program_name(pid), "used_mb": process_gpu_mb(pid)}
        try:
            import psutil

            proc = psutil.Process(pid)
            item["command"] = " ".join(proc.cmdline())[:240]
            item["rss_gb"] = round(proc.memory_info().rss / 1e9, 2)
        except Exception:  # noqa: BLE001 - process may have exited or be protected
            pass
        holders.append(item)
    return holders


def ram_live() -> Dict[str, Any]:
    memory = ram_memory()
    if not memory:
        return {}
    total, available = memory["total_mb"] * 1048576 / 1e9, memory["available_mb"] * 1048576 / 1e9
    return {"total_gb": round(total, 1), "used_gb": round(total - available, 1), "available_gb": round(available, 1),
            "percent": round(100 * (1 - memory["available_mb"] / memory["total_mb"]), 1)}


def engine_processes() -> List[Dict[str, Any]]:
    try:
        import psutil
    except ImportError:
        return []
    found = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        name = (proc.info.get("name") or "").lower()
        if "strata" in name:
            mem = proc.info.get("memory_info")
            found.append({"pid": proc.info["pid"], "name": proc.info["name"], "rss_gb": round(mem.rss / 1e9, 2) if mem else None})
    return found


def snapshot(profile: Optional[Dict[str, Any]] = None, include_raw: bool = False) -> Dict[str, Any]:
    """Everything the UI's Strata monitor shows, in one call. Safe to poll every couple of seconds."""
    base = base_url_of(profile) if profile else "http://127.0.0.1:8080"
    health = strata_health(base, profile, timeout=1.5)
    models, _ = strata_models(base, profile, timeout=2.0) if health.get("reachable") else ([], None)
    raw_metrics = fetch_json(base, "/metrics", profile, timeout=2.0) if health.get("reachable") else None
    slots = fetch_json(base, "/slots", profile, timeout=2.0) if health.get("reachable") else None
    metrics = normalize_metrics(raw_metrics)
    served = models[0] if models else {}
    limit = served.get("context_length") or served.get("max_model_len") or metrics.get("context_limit") or (context_of(profile) if profile else None)
    used = metrics.get("context_used")
    gpu = gpu_live()
    result: Dict[str, Any] = {
        "installed": cli.find_strata() is not None, "base_url": base,
        "reachable": bool(health.get("reachable")), "ready": bool(health.get("ready")),
        "served_model": served.get("id"), "error": health.get("error"),
        "context": {"limit": limit, "used": used,
                    "fill_pct": round(100.0 * used / limit, 1) if isinstance(used, (int, float)) and limit else metrics.get("context_fill")},
        "speed": {"decode_tok_s": metrics.get("decode_tok_s"), "prompt_tok_s": metrics.get("prompt_tok_s")},
        "placement": {"experts_in_vram": metrics.get("experts_in_vram"), "expert_hit_rate": metrics.get("expert_hit_rate")},
        "activity": metrics.get("state") or ("busy" if metrics.get("requests_running") else ("idle" if health.get("ready") else None)),
        "gpu": gpu, "ram": ram_live(), "engine_processes": engine_processes(), "slots": slots,
        "metrics": metrics,
    }
    if include_raw:
        result["raw_metrics"] = raw_metrics
    return result

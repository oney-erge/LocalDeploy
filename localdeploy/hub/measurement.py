"""A start's memory footprint and the settings that produced it, kept together."""
from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

from . import failures, state
from .engines import settings_hash

_NUMERIC = {
    "-c": "context", "--ctx-size": "context",
    "-ngl": "gpu_layers", "--gpu-layers": "gpu_layers", "--n-gpu-layers": "gpu_layers",
    "-ncmoe": "n_cpu_moe", "--n-cpu-moe": "n_cpu_moe",
    "-np": "parallel", "--parallel": "parallel",
    "-b": "batch", "--batch-size": "batch", "-ub": "ubatch", "--ubatch-size": "ubatch",
}
_CACHE_TYPES = {"f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"}


def llama_settings(command: List[str]) -> Dict[str, Any]:
    """Keep only known memory flags from the final command, including overrides in extra_args.

    These describe what was requested. In particular, --fit can change the actual layer split.
    """
    out: Dict[str, Any] = {}
    key = value = "f16"
    for i, arg in enumerate(command):
        flag, sep, raw = arg.partition("=")
        if not sep:
            raw = command[i + 1] if i + 1 < len(command) else ""
        if flag in _NUMERIC:
            name = _NUMERIC[flag]
            if re.fullmatch(r"[0-9]{1,9}", raw):
                out[name] = int(raw)
            else:
                out.pop(name, None)
        elif flag in ("-ctk", "--cache-type-k"):
            key = raw
        elif flag in ("-ctv", "--cache-type-v"):
            value = raw
        elif flag in ("-cmoe", "--cpu-moe"):
            out["cpu_moe"] = True
        elif flag in ("--swa-full", "--no-swa-full"):
            out["swa_full"] = flag == "--swa-full" and raw not in ("0", "off", "false")
        elif flag in ("-fit", "--fit", "--no-fit"):
            out["fit"] = flag != "--no-fit" and raw not in ("0", "off", "false")
    if key in _CACHE_TYPES and value in _CACHE_TYPES:
        out["kv_type"] = key if value == key else f"{key}/{value}"
    if out.get("context") == 0:
        out.pop("context")  # -c 0 lets the server choose a context.
    return out


def _startup_context(path: Optional[str]) -> Optional[int]:
    """The server can pick a different context from its training limit. Logs append across
    restarts, so require this launch's marker and ignore the header containing the command."""
    lines = failures.tail(path, lines=2000)
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith("--- "):
            for line in lines[index + 1:]:
                match = re.search(r"\bllama_context:\s+n_ctx\s*=\s*([1-9][0-9]{0,8})\b", line)
                if match:
                    return int(match[1])
            break
    return None


@lru_cache(maxsize=1)
def _devices(interval: int) -> Optional[List[List[Any]]]:
    """Cache slow platform probes across a list of deployments. Free memory changes the probe's
    sort order, so compare the installed adapters in a stable order, including duplicate cards."""
    from ..control.hardware import detect_hardware

    try:
        devices = detect_hardware().get("gpus")
        if not devices or not all(g.get("name") for g in devices):
            return None
        return sorted([[g["name"], g.get("backend") or "", g.get("vram_total_mb") or 0] for g in devices])
    except Exception:  # noqa: BLE001 - a failed probe must not prevent starting a model
        return None


def record(dep: Dict[str, Any], digest: str, launched: Dict[str, Any], source: str,
           vram_mb: Optional[int], ram_mb: Optional[int], partial: bool, observed_context: Optional[int] = None) -> None:
    """Keep the independent history series, but never join two 'latest' rows to form a footprint."""
    if vram_mb is None and ram_mb is None:
        return
    devices = _devices(int(time.monotonic() // 60))
    details: Dict[str, Any] = {"engine": dep["engine"], "source": source}
    if devices:
        details["gpu"] = ", ".join(device[0] for device in devices)
    if dep["engine"] == "llamacpp":
        details.update((launched.get("extra") or {}).get("memory_settings") or {})
        if "context" not in details:
            context = _startup_context(launched.get("log_path"))
            if context:
                details["context"] = context
    elif dep["engine"] == "ollama":
        # Ollama sets the context on its server. A local deployment setting can differ.
        if type(observed_context) is int and observed_context > 0:
            details["context"] = observed_context
    elif dep.get("context"):
        details["context"] = int(dep["context"])
    extra = {"devices": devices, "measurement": details, "ram_mb": ram_mb}
    if vram_mb is not None:
        kind = "partial_vram_mb" if partial else "footprint_vram_mb"
        state.record(dep["id"], digest, kind, vram_mb, extra)
    if ram_mb is not None:
        state.record(dep["id"], digest, "footprint_ram_mb", ram_mb, extra)


def lookup(dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Only reuse a complete, matching observation. Older rows have no hardware or paired RAM."""
    row = state.latest(dep["id"], "footprint_vram_mb", settings_hash(dep))
    if not row or not isinstance(row.get("extra"), dict):
        return None
    extra = row["extra"]
    details = extra.get("measurement")
    if not isinstance(details, dict) or details.get("engine") != dep["engine"] or "ram_mb" not in extra:
        return None
    if dep["engine"] == "llamacpp":
        from .placement import Placement

        plan = Placement.read({**(dep.get("settings") or {}), **(dep.get("tuned") or {})})
        # Old launches silently dropped the expert count when both settings were supplied.
        if plan.gpu_layers != 0 and plan.cpu_experts is not None and details.get("n_cpu_moe") != plan.cpu_experts:
            return None
    if not extra.get("devices") or extra["devices"] != _devices(int(time.monotonic() // 60)):
        return None
    return {"basis": "measured", "vram_mb": int(row["value"]), "ram_mb": extra.get("ram_mb"),
            "measured_at": row["at"], "measurement": details}

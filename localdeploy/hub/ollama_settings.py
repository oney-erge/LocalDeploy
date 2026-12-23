"""LocalDeploy owns Ollama's server settings: it shows them, recommends values for this machine,
and applies them by saving the user environment and restarting Ollama with them."""
from __future__ import annotations

from typing import Any, Dict, Optional

from . import system

KEYS = {
    "OLLAMA_FLASH_ATTENTION": "Flash attention (needed for a quantized KV cache)",
    "OLLAMA_KV_CACHE_TYPE": "KV cache type for every model (f16, q8_0, q4_0)",
    "OLLAMA_CONTEXT_LENGTH": "Context window of models that have none of their own",
    "OLLAMA_MAX_LOADED_MODELS": "How many models can stay loaded at once",
    "OLLAMA_NUM_PARALLEL": "Parallel requests per model (each multiplies the KV cache)",
    "OLLAMA_KEEP_ALIVE": "How long an idle model stays loaded",
}


def current() -> Dict[str, Optional[str]]:
    return {key: system.get_user_env(key) for key in KEYS}


def recommended() -> Dict[str, str]:
    """Several models at once, quantized KV, one request per model (single user)."""
    gpu = system.gpu_memory() or {}
    total = gpu.get("total_mb") or 0
    loaded = "3" if total >= 20000 else "2" if total >= 10000 else "1"
    return {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
        "OLLAMA_CONTEXT_LENGTH": current().get("OLLAMA_CONTEXT_LENGTH") or "32768",
        "OLLAMA_MAX_LOADED_MODELS": loaded,
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_KEEP_ALIVE": "30m",
    }


def desired() -> Dict[str, str]:
    from .config import hub_section

    configured = {k: str(v) for k, v in (hub_section().get("ollama") or {}).items() if k in KEYS and v is not None}
    return {**recommended(), **configured}


def status() -> Dict[str, Any]:
    now, want = current(), desired()
    differs = {k: {"current": now.get(k), "desired": v} for k, v in want.items() if (now.get(k) or "") != v}
    return {"current": now, "desired": want, "differs": differs, "descriptions": KEYS}


def apply(values: Optional[Dict[str, str]] = None, restart: bool = True) -> Dict[str, Any]:
    """Save the settings for the user and restart Ollama so they take effect now."""
    from .config import save_hub
    from .engines.ollama import restart_daemon

    want = {**desired(), **{k: str(v) for k, v in (values or {}).items() if k in KEYS}}
    if values:
        save_hub(lambda hub, _c: hub.setdefault("ollama", {}).update({k: str(v) for k, v in values.items() if k in KEYS}))
    for key, value in want.items():
        if system.get_user_env(key) != value:
            system.set_user_env(key, value)
    result: Dict[str, Any] = {"applied": want}
    if restart:
        result["restart"] = restart_daemon(want)
    return result


def effective_context(info: Optional[Dict[str, Any]] = None) -> int:
    value = current().get("OLLAMA_CONTEXT_LENGTH")
    try:
        ctx = int(value) if value else 4096
    except ValueError:
        ctx = 4096
    native = int((info or {}).get("context_length") or 0)
    return min(ctx, native) if native else ctx


def effective_kv() -> str:
    flash = (current().get("OLLAMA_FLASH_ATTENTION") or "").strip() in ("1", "true")
    return (current().get("OLLAMA_KV_CACHE_TYPE") or "f16") if flash else "f16"

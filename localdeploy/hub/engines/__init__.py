"""Engine plug-ins, keyed by name. Adding an engine means adding one module here."""
from __future__ import annotations

from typing import Dict

from .base import Engine, EngineError, settings_hash


def registry() -> Dict[str, Engine]:
    from . import afterimage, external, llamacpp, ollama, strata, vllm

    return {e.name: e for e in (ollama.ENGINE, llamacpp.ENGINE, strata.ENGINE, afterimage.ENGINE, vllm.ENGINE, external.ENGINE)}


def get(name: str) -> Engine:
    engines = registry()
    if name not in engines:
        raise EngineError(f"Unknown engine '{name}'. Known: {', '.join(engines)}.")
    return engines[name]


__all__ = ["Engine", "EngineError", "registry", "get", "settings_hash"]

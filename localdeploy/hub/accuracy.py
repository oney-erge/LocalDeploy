"""How good LocalDeploy's estimates are on this computer: the memory and speed it expected of each model, next to what
was measured when that model ran.

The estimates are made again each time, so they judge the estimator as it is now. A measurement counts only for the
deployment's current settings and this computer's GPU (measurement.py). Nothing here is sent anywhere: ``shared`` is what
a user may save as a file, and it names no deployment, no file of theirs and no computer."""
from __future__ import annotations

import platform
from statistics import median
from typing import Any, Dict, List, Optional

from .. import __version__
from . import config, estimator, recommender
from .engines import EngineError, get as get_engine

SMALLEST_MB = 256  # below it a difference says more about rounding than about the estimate
_MODEL = ("arch", "params_b", "quant", "layers", "experts")


def _compared(expected: Optional[float], measured: Optional[float]) -> Optional[Dict[str, Any]]:
    if not measured or expected is None:
        return None
    return {"expected": expected, "measured": measured, "off_percent": round(100 * (expected - measured) / measured)}


def _row(dep: Dict[str, Any], machine: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    estimate = estimator.estimate(dep)
    if estimate.get("basis") != "measured" or not estimate.get("model"):
        return None
    memory = {kind: _compared(estimate.get(f"estimated_{kind}"), estimate.get(kind)) if (estimate.get(kind) or 0) >= SMALLEST_MB else None
              for kind in ("vram_mb", "ram_mb")}
    speed = None
    measured_tps = recommender.measured_here(dep)
    if measured_tps and not dep.get("tuned"):  # tuning adds what the prediction leaves out on purpose
        info = get_engine(dep["engine"]).model_info(dep) or {}
        speed = _compared(recommender.predict_tps(info, estimate, machine, dep["engine"]), measured_tps)
    if not any((*memory.values(), speed)):
        return None
    return {"deployment": dep["id"], "model": str(dep.get("model")), "engine": dep["engine"], "context": estimate.get("context"),
            "kv_type": estimate.get("kv_type"), "placement": estimate.get("placement"), "measured_at": estimate.get("measured_at"),
            "details": estimate["model"], **memory, "speed_tps": speed}


def _row_or_none(dep: Dict[str, Any], machine: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        return _row(dep, machine)
    except EngineError:  # an engine this version does not know: the other models still have a row
        return None


def _typical(rows: List[Dict[str, Any]], *kinds: str) -> Optional[int]:
    off = [abs(row[kind]["off_percent"]) for row in rows for kind in kinds if row[kind]]
    return round(median(off)) if off else None


def report() -> Dict[str, Any]:
    """``typical``: half of the estimates are at most this far off, in percent. ``too_low``: the memory estimate that fell
    shortest, which is the kind of mistake that keeps a model from starting."""
    machine = recommender.hardware()
    rows = [row for row in (_row_or_none(dep, machine) for dep in config.deployments().values() if not dep.get("duplicate_of")) if row]
    low = [(row[kind]["off_percent"], row["deployment"]) for row in rows for kind in ("vram_mb", "ram_mb") if row[kind] and row[kind]["off_percent"] < 0]
    worst = min(low, default=None)
    return {"rows": rows, "typical": {"memory": _typical(rows, "vram_mb", "ram_mb"), "speed": _typical(rows, "speed_tps")},
            "too_low": {"off_percent": worst[0], "deployment": worst[1]} if worst else None, "shared": _shared(rows, machine)}


def _shared(rows: List[Dict[str, Any]], machine: Dict[str, Any]) -> Dict[str, Any]:
    """Only what is copied here can be shared. No model is named: a name can be a private folder's or a customer's, also
    for a file in LocalDeploy's own model folder. Its size, quantization and layers are what the estimate is made from."""
    return {
        "format": "localdeploy-estimates-1", "localdeploy": __version__,
        "computer": {"gpu": machine.get("gpu"), "vram_mb": machine.get("vram_mb"), "ram_mb": machine.get("ram_mb"),
                     "gpu_bandwidth_gbs": machine.get("bandwidth_gbs"), "unified_memory": machine.get("unified_memory"),
                     "system": platform.system()},
        "models": [{**{key: row["details"].get(key) for key in _MODEL},
                    **{key: row[key] for key in ("engine", "context", "kv_type", "placement", "vram_mb", "ram_mb", "speed_tps")}} for row in rows]}

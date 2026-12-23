"""The hardware route. The facts come from ``localdeploy.machine``, the one owner of machine probes."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from ..machine import detect_hardware, estimate_gpu_placement, summarize_gpus

__all__ = ["detect_hardware", "estimate_gpu_placement", "router", "summarize_gpus"]

router = APIRouter()


@router.get("/system/hardware")
def system_hardware() -> Dict[str, Any]:
    return detect_hardware()

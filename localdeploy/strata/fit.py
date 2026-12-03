"""Memory estimate for Strata's three-tier placement (GPU / system RAM / SSD).

Strata does not load a model "onto the GPU or the CPU". Per its docs
(docs/DETAILS.md "Memory modes", docs/MODELS.md "Will it fit?"):

* the dense/attention weights, the KV cache and a few buffers live on the GPU;
* the MoE experts live in system RAM (pinned) and the GPU keeps a cache of the
  hottest ones, so every GB of spare VRAM holds more experts;
* the model fits when RAM >= the experts + about 10 GB; below that Strata maps
  experts from the SSD (works, much slower);
* the n-gram embedding table (28.8 GB for Qwen3.8-Flash-Next) stays on the SSD.

The numbers below are an estimate for planning and for the fit badge. Strata
itself decides the real split at start; its plan and engine log are authoritative.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .profile import KV_FACTOR

GPU_OVERHEAD_GB = 1.0          # CUDA context, activations, scratch
DRAFTER_GB = 0.34              # DFlash2 drafter (Strata docs: 0.34 GB for tuned models)
VISION_READER_GB = 1.4         # GPU picture reader (Strata docs: about 1 to 1.4 GB)
VRAM_RESERVE_GB = 0.7          # the engine's default VRAM left free (--vram-reserve-mib 700)
RAM_HEADROOM_GB = 10.0         # Strata: "RAM is at least the experts plus about 10 GB"
COMFORT_GB = 2.0
RAM_TIGHT_GB = 4.0             # RAM beyond the experts that Strata uses for extras (conversation cache, prompt chunks)


def _r(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 2)


def estimate(
    entry: Dict[str, Any],
    *,
    context: int,
    kv: str = "int8",
    vision: str = "off",
    drafting: str = "auto",
    vram_total_gb: Optional[float],
    vram_free_gb: Optional[float],
    ram_total_gb: Optional[float],
    ram_available_gb: Optional[float],
    disk_free_gb: Optional[float] = None,
    installed: bool = False,
) -> Dict[str, Any]:
    """Return a fit verdict shaped like ``/system/fit-check`` plus a ``strata`` breakdown."""
    assumptions = []
    experts = entry.get("experts_gb")
    weights = entry.get("weights_gb")
    ram_all = entry.get("ram_gb")
    if experts is None and ram_all is not None:
        experts = max(ram_all - RAM_HEADROOM_GB, 0.0)
    if weights is None and experts is not None:
        weights = experts + 4.8  # dense share seen in the documented sizes (54.8 - 50.0)
        assumptions.append("dense weights assumed ~4.8 GB")
    if experts is None or weights is None:
        return {
            "success": False, "verdict": "UNKNOWN", "tier": "unknown", "severity": "unknown",
            "headline": "Strata needs `strata launch --plan` to size this model (no documented memory figures).",
            "message": "No memory figures for this model; run the Strata plan.",
        }

    dense = max(weights - experts, 0.0)
    kv_bpt = entry.get("kv_bytes_per_token_int8")
    if kv_bpt is None:
        kv_bpt = 13700
        assumptions.append("KV size assumed 13.7 KB/token (Qwen3.8-Flash-Next figure)")
    kv_gb = context * kv_bpt * KV_FACTOR.get(str(kv).lower(), 1.0) / 1e9
    extras = GPU_OVERHEAD_GB
    if str(drafting).lower() not in {"off", "none"}:
        extras += DRAFTER_GB
    if str(vision).lower() in {"gpu", "on"} and entry.get("vision"):
        extras += VISION_READER_GB
    gpu_fixed = dense + kv_gb + extras

    cache_potential = max((vram_total_gb or 0) - gpu_fixed - VRAM_RESERVE_GB, 0.0) if vram_total_gb is not None else None
    cache_now = max((vram_free_gb or 0) - gpu_fixed - VRAM_RESERVE_GB, 0.0) if vram_free_gb is not None else None
    full_ram_need = experts + RAM_HEADROOM_GB
    normal_mode = ram_total_gb is not None and ram_total_gb >= full_ram_need
    spill = lambda cache: max(experts - (cache or 0.0), 0.0)  # experts the GPU does not hold  # noqa: E731
    resident_need = spill(cache_potential) + RAM_HEADROOM_GB if cache_potential is not None else full_ram_need
    ram_need = full_ram_need if normal_mode else resident_need

    breakdown = {
        "dense_gpu": _r(dense), "kv_cache": _r(kv_gb), "gpu_buffers": _r(extras), "gpu_fixed": _r(gpu_fixed),
        "experts": _r(experts), "expert_cache_gpu": _r(cache_potential), "expert_cache_gpu_now": _r(cache_now),
        "experts_ram_if_all_resident": _r(experts), "experts_ram_if_gpu_cached": _r(spill(cache_potential)) if cache_potential is not None else None,
        "ram_needed": _r(ram_need), "ram_headroom": RAM_HEADROOM_GB,
        "ssd_ngram_table": _r(entry.get("ngram_table_gb")),
        "placement_mode": "all experts in RAM, hottest cached on GPU" if normal_mode else "GPU holds a large expert cache; RAM holds the rest (low-RAM mode)",
        "download": entry.get("download_gb"),
    }
    required = gpu_fixed + ram_need
    estimate_gb = {"weights": _r(weights), "kv_cache": _r(kv_gb), "overhead": _r(extras), "required": _r(required)}

    blockers = []
    verdict, tier, severity = "FITS", "comfortable", "ok"
    headline = "Fits: GPU holds the dense layers, KV cache and an expert cache; RAM holds the experts."
    if vram_total_gb is not None and gpu_fixed + VRAM_RESERVE_GB > vram_total_gb:
        verdict, tier, severity = "WONT_FIT", "wont_fit", "hard"
        headline = f"The dense layers + {kv_gb:.1f} GB KV cache need {gpu_fixed:.1f} GB of VRAM; this GPU has {vram_total_gb:.1f} GB."
    elif ram_total_gb is not None and ram_total_gb < resident_need:
        verdict, tier, severity = "WONT_FIT", "ssd_streaming", "soft"
        headline = (f"RAM ({ram_total_gb:.0f} GB) is below the ~{resident_need:.0f} GB needed even with a large GPU cache: "
                    "Strata will read many experts from the SSD (works, much slower).")
    else:
        if vram_free_gb is not None and vram_free_gb < gpu_fixed + VRAM_RESERVE_GB:
            blockers.append(f"only {vram_free_gb:.1f} GB of VRAM is free now (need {gpu_fixed + VRAM_RESERVE_GB:.1f} GB): close or unload other GPU programs")
        elif cache_potential is not None and cache_now is not None and cache_potential > COMFORT_GB and cache_now < 0.5 * cache_potential:
            blockers.append(f"only {vram_free_gb:.1f} GB of VRAM is free now, so the GPU expert cache would be {cache_now:.1f} GB instead of "
                            f"{cache_potential:.1f} GB (several times slower): close or unload other GPU programs")
        experts_ram = ram_need - RAM_HEADROOM_GB  # what Strata keeps in RAM: all experts, or what the GPU cache leaves
        ram_note = None
        if ram_available_gb is not None and ram_available_gb < experts_ram:
            blockers.append(f"only {ram_available_gb:.1f} GB of RAM is available now and the experts need ~{experts_ram:.0f} GB "
                            "(the rest would be read from the SSD, much slower): close other programs")
        elif ram_available_gb is not None and ram_available_gb < experts_ram + RAM_TIGHT_GB:
            # Seen on a 64 GB machine with 49 GB available: Strata starts at full speed and gives up only its extras.
            ram_note = (f"RAM is tight ({ram_available_gb:.1f} GB available, experts take ~{experts_ram:.0f} GB): Strata turns off "
                        "its conversation cache and reads long prompts in smaller chunks.")
        if disk_free_gb is not None and entry.get("download_gb") and not installed and disk_free_gb < entry["download_gb"] + 10:
            verdict, tier, severity = "WONT_FIT", "disk", "hard"
            headline = f"Not enough disk space: the download is {entry['download_gb']:.1f} GB and {disk_free_gb:.0f} GB is free."
        elif blockers:
            verdict, tier, severity = "FITS", "tight", "soft"
            headline = "Fits this machine, but not right now: " + "; ".join(blockers) + "."
        elif cache_potential is not None and cache_potential < COMFORT_GB:
            verdict, tier, severity = "FITS", "tight", "soft"
            headline = "Fits, with little spare VRAM for the expert cache (slower)."
        elif not normal_mode:
            verdict, tier, severity = "FITS", "tight", "soft"
            headline = "Fits in low-RAM mode: the GPU's expert cache carries most of the load."
        if ram_note and severity != "hard":
            headline = f"{headline} {ram_note}"

    return {
        "success": True,
        "verdict": verdict, "tier": tier, "severity": severity, "headline": headline,
        "cpu_deployable": severity != "hard",
        "model": {"quant": entry.get("model"), "context": context, "kv": kv, "size_gb": entry.get("download_gb")},
        "estimate_gb": estimate_gb,
        "free_vram_gb": _r(vram_free_gb), "ram_available_gb": _r(ram_available_gb),
        "margin_gb": _r((vram_free_gb - gpu_fixed - VRAM_RESERVE_GB) if vram_free_gb is not None else None),
        "strata": breakdown,
        "blockers": blockers,
        "assumptions": assumptions,
        "note": "Planning estimate from Strata's documented memory rules. Strata decides the real split at start; its plan and engine log are authoritative.",
        "suggestions": [] if severity == "ok" else [
            "Free GPU memory (unload other models, close GPU apps) before deploying.",
            "Use a smaller size (for example IQ3_XXS) or a shorter context.",
            "kv=k8v4 or q4_0 shrinks the KV cache; kv-streaming keeps it in RAM.",
        ],
        "vram_total_gb": _r(vram_total_gb), "ram_total_gb": _r(ram_total_gb),
    }


def estimate_for_hardware(entry: Dict[str, Any], hardware: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """Run :func:`estimate` against the output of ``detect_hardware()``."""
    gpus = hardware.get("gpus") or []
    gpu = gpus[0] if gpus else {}
    system = hardware.get("system") or {}
    mb = 1024.0
    pick = lambda value: (value / mb) if isinstance(value, (int, float)) else None  # noqa: E731
    return estimate(
        entry,
        vram_total_gb=pick(gpu.get("vram_total_mb")), vram_free_gb=pick(gpu.get("vram_free_mb")),
        ram_total_gb=pick(system.get("ram_total_mb")), ram_available_gb=pick(system.get("ram_available_mb")),
        **kwargs,
    )

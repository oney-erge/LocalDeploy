"""Memory estimates from the model file itself, corrected by what was measured on this machine.

The GGUF tensor table gives exact weight sizes and separates mixture-of-experts weights; the
attention metadata gives the KV cost per token. The estimate places weights the way llama.cpp's
``--fit`` does: everything on the GPU when it fits, otherwise MoE experts move to RAM first (the
dense part stays on the GPU), otherwise whole layers move to RAM. Once a deployment has run, its
measured footprint replaces the estimate (``basis: "measured"``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from . import state, system
from .engines import base as engine_base

KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "int8": 34 / 32, "fp8": 1.0, "q5_1": 24 / 32,
            "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}
MB = 1048576


def kv_bytes_per_token(info: Dict[str, Any], kv_type: str = "f16") -> float:
    return float(info.get("kv_elems_per_token") or 0) * KV_BYTES.get(str(kv_type).lower(), 2.0)


# Memory llama-server needs besides weights, KV cache and compute buffers. Measured with llama.cpp b12931 (2026-12):
# with a discrete GPU, the CUDA runtime holds about 520 MB of GPU memory and 300-450 MB of RAM in the process, whatever
# the model; the CPU build of the same release needs almost nothing beyond the three (SmolLM2-135M: 281 MB at 4K
# context, 551 MB at 16K, against 278 and 548 estimated). Apple's Metal backend has no such runtime either.
GPU_RUNTIME_MB = 450
HOST_MB = {"gpu": 512, "cpu": 1024}  # with a GPU runtime loaded: on top of the model, by where the weights are
HOST_MB_NO_GPU_RUNTIME = 256  # CPU-only and unified-memory machines: the process, threads and a margin


def discrete_gpu(machine: Dict[str, Any]) -> bool:
    """A GPU with its own memory, and so a GPU runtime (CUDA, ROCm) in every llama-server process."""
    return bool(machine.get("vram_total_mb")) and not machine.get("unified_memory")


def overhead_mb(info: Dict[str, Any], ubatch: int = 512, gpu_runtime: bool = True) -> int:
    """The compute buffer (dominated by the logits of one micro-batch), plus the GPU runtime's context."""
    compute = (info.get("vocab_size") or 150000) * ubatch * 4 / MB + (info.get("embedding_length") or 4096) * ubatch * 24 / MB
    return int((GPU_RUNTIME_MB if gpu_runtime else 0) + compute)


def place(info: Dict[str, Any], context: int, kv_type: str, vram_budget_mb: Optional[int],
          gpu_runtime: bool = True) -> Dict[str, Any]:
    """Where the weights go for a given VRAM budget, and what that costs in VRAM and RAM. ``gpu_runtime`` False is a
    machine without a discrete GPU (CPU only, or Apple's unified memory): no CUDA context, and a small process."""
    weights = int(info.get("tensor_bytes") or 0)
    experts = int(info.get("expert_bytes") or 0)
    dense = weights - experts
    kv = int(kv_bytes_per_token(info, kv_type) * max(1, context))
    extra = overhead_mb(info, gpu_runtime=gpu_runtime) * MB
    host_gpu = HOST_MB["gpu"] if gpu_runtime else HOST_MB_NO_GPU_RUNTIME
    host_cpu = (HOST_MB["cpu"] if gpu_runtime else HOST_MB_NO_GPU_RUNTIME) * MB
    full = weights + kv + extra
    result: Dict[str, Any] = {"weights_mb": weights // MB, "experts_mb": experts // MB, "kv_mb": kv // MB, "overhead_mb": extra // MB,
                              "full_gpu_vram_mb": full // MB}
    budget = None if vram_budget_mb is None else int(vram_budget_mb) * MB
    if budget is None or full <= budget:
        return {**result, "placement": "gpu", "vram_mb": full // MB, "ram_mb": host_gpu, "gpu_layer_share": 1.0}
    layers = max(1, int(info.get("layers") or 1))
    if experts and dense + kv + extra <= budget:
        per_layer = experts / layers
        gpu_layers = int((budget - dense - kv - extra) // per_layer) if per_layer else layers
        gpu_layers = max(0, min(layers, gpu_layers))
        on_gpu = int(per_layer * gpu_layers)
        return {**result, "placement": "moe-hybrid", "vram_mb": (dense + kv + extra + on_gpu) // MB,
                "ram_mb": (experts - on_gpu + host_cpu) // MB, "cpu_moe_layers": layers - gpu_layers,
                "gpu_layer_share": round(gpu_layers / layers, 2)}
    per_layer = weights / layers
    room = budget - kv - extra
    gpu_layers = max(0, min(layers, int(room // per_layer))) if room > 0 else 0
    if gpu_layers == 0:
        buffers_in_ram = 0 if gpu_runtime else extra
        return {**result, "placement": "cpu", "vram_mb": (extra - buffers_in_ram) // MB,
                "ram_mb": (weights + kv + host_cpu + buffers_in_ram) // MB, "gpu_layer_share": 0.0}
    on_gpu = int(per_layer * gpu_layers)
    return {**result, "placement": "partial", "vram_mb": (on_gpu + kv + extra) // MB, "ram_mb": (weights - on_gpu + host_cpu) // MB,
            "gpu_layers": gpu_layers, "gpu_layer_share": round(gpu_layers / layers, 2)}


SPEED_CLASS = {
    "gpu": "fast: everything on the GPU",
    "moe-hybrid": "good: experts partly in RAM (MoE models stay usable this way)",
    "partial": "slow: some layers run from RAM",
    "cpu": "runs on the CPU: fine for small models, slow for large ones",
}


def default_ram_reserve_mb(ram_total_mb: Optional[int]) -> int:
    """RAM kept free for the system and other programs: 6 GB, but at most a quarter of RAM on small machines."""
    return min(6144, int(ram_total_mb * 0.25)) if ram_total_mb else 6144


def budget() -> Dict[str, Any]:
    """What the machine has and what the hub keeps in reserve.

    ``unified_memory``: the GPU uses system RAM (Apple Silicon). There is no separate VRAM figure, and whatever a model
    puts on the GPU is counted against RAM (``fold_unified``)."""
    from .config import hub_section

    reserve = hub_section().get("budget") or {}
    gpu = system.gpu_memory() or {}
    ram = system.ram_memory() or {}
    return {
        "vram_total_mb": gpu.get("total_mb"), "vram_free_mb": gpu.get("free_mb"), "vram_used_mb": gpu.get("used_mb"),
        "ram_total_mb": ram.get("total_mb"), "ram_available_mb": ram.get("available_mb"),
        "vram_reserve_mb": int(reserve.get("vram_reserve_mb", 1536)),
        "ram_reserve_mb": int(reserve.get("ram_reserve_mb") or default_ram_reserve_mb(ram.get("total_mb"))),
        "unified_memory": not gpu and system.unified_memory(),
    }


def fold_unified(placed: Dict[str, Any], machine: Dict[str, Any]) -> Dict[str, Any]:
    """Without separate GPU memory, all of a model's memory is RAM: with unified memory the GPU's share is RAM, and
    with no GPU the compute buffers are too. Counting it there means admission checks one pool."""
    if (machine.get("unified_memory") or not machine.get("vram_total_mb")) and placed.get("vram_mb"):
        placed["ram_mb"] = int(placed.get("ram_mb") or 0) + int(placed["vram_mb"])
        placed["vram_mb"] = 0
    return placed


def _vram_budget(machine: Dict[str, Any]) -> Optional[int]:
    """GPU memory a model may use: None means no limit of its own (unified memory: RAM decides); 0 means no GPU."""
    if machine.get("vram_total_mb"):
        return int(machine["vram_total_mb"]) - int(machine.get("vram_reserve_mb", 0))
    return None if machine.get("unified_memory") else 0


def context_for(dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> int:
    if dep.get("context"):
        return int(dep["context"])
    if dep.get("engine") == "ollama":
        from .ollama_settings import effective_context

        return effective_context(info)
    return int(min((info or {}).get("context_length") or 8192, 32768))


def estimate(dep: Dict[str, Any], vram_budget_mb: Optional[int] = None, machine: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Memory estimate for a deployment.

    ``vram_budget_mb`` is the VRAM the deployment may use (default: the whole GPU minus the reserve),
    so the same call answers "does it fit this machine" and "does it fit next to what is running".
    """
    from .engines import get as get_engine

    engine = get_engine(dep["engine"])
    machine = machine or budget()
    if dep["engine"] == "strata":
        strata = engine.estimate(dep)  # type: ignore[attr-defined]
        measured = _measured(dep)
        gpu_total = machine.get("vram_total_mb") or 0
        ram_need = int((strata.get("ram") or {}).get("need_gb", 0) * 1024) if isinstance(strata.get("ram"), dict) else None
        out = {"basis": "strata", "placement": "strata", "vram_mb": gpu_total - machine.get("vram_reserve_mb", 0) if gpu_total else None,
               "ram_mb": ram_need, "verdict": "fits" if strata.get("severity") != "hard" else "wont_fit",
               "headline": strata.get("headline"), "exclusive": True, "strata": strata}
        if measured:
            out.update(measured)
        return out
    info = engine.model_info(dep)
    settings = {**engine.default_settings(dep, info), **(dep.get("settings") or {}), **(dep.get("tuned") or {})}
    kv_type = str(dep.get("kv") or settings.get("kv") or ("q8_0" if dep["engine"] in ("llamacpp", "ollama") else "f16"))
    if dep["engine"] == "ollama":
        from .ollama_settings import effective_kv

        kv_type = effective_kv()
    context = int(dep.get("context") or settings.get("default_context") or 0) or context_for(dep, info)
    projector_mb = 0
    if dep["engine"] == "llamacpp" and dep.get("kind", "chat") == "chat":
        try:
            mmproj = engine.resolve_model(dep).get("mmproj")  # type: ignore[attr-defined]
            projector_mb = int(mmproj.stat().st_size / MB) + 256 if mmproj else 0
        except Exception:  # noqa: BLE001
            projector_mb = 0
    if vram_budget_mb is None:
        vram_budget_mb = _vram_budget(machine)
    if not info and not engine.model_present(dep):
        out: Dict[str, Any] = {"basis": "missing", "verdict": "missing", "context": context,
                               "headline": f"Not installed: {dep.get('model')} is not on this machine. Pull or download it first."}
    elif not info:
        out = {"basis": "unknown", "verdict": "unknown", "context": context,
                               "headline": "Could not read the model file, so there is no estimate yet. It is measured after the first start."}
    else:
        cpu_only = settings.get("gpu_layers") == 0
        if cpu_only:
            projector_mb = 0
            vram_budget_mb = 0
        placement_budget = None if vram_budget_mb is None else vram_budget_mb - projector_mb
        placed = place(info, context, kv_type, placement_budget,
                       gpu_runtime=discrete_gpu(machine) and not cpu_only)
        if projector_mb:
            placed["vram_mb"] += projector_mb
            placed["projector_mb"] = projector_mb
        fold_unified(placed, machine)
        ram_room = (machine.get("ram_total_mb") or 0) - machine.get("ram_reserve_mb", 0)
        verdict = "fits" if placed["placement"] in ("gpu", "moe-hybrid") else "tight" if placed["placement"] == "partial" else "slow"
        if ram_room and placed["ram_mb"] > ram_room:
            verdict = "wont_fit"
        if dep.get("kind") == "decision" and verdict == "slow":
            verdict = "fits"  # a small decision model belongs on the CPU: it answers in about a second there
        out = {"basis": "gguf", "verdict": verdict, "context": context, "kv_type": kv_type, **placed,
               "speed": SPEED_CLASS[placed["placement"]], "model": {k: info.get(k) for k in ("arch", "quant", "params_b", "experts", "experts_used", "mtp_layers", "layers")},
               "headline": f"{placed['vram_mb'] / 1024:.1f} GB VRAM + {placed['ram_mb'] / 1024:.1f} GB RAM at {context // 1024}K context ({SPEED_CLASS[placed['placement']]})"}
    measured = _measured(dep)
    if measured:
        out.update({"estimated_vram_mb": out.get("vram_mb"), "estimated_ram_mb": out.get("ram_mb"), **measured})
        out["headline"] = f"Measured here: {measured['vram_mb'] / 1024:.1f} GB VRAM + {(measured.get('ram_mb') or 0) / 1024:.1f} GB RAM"
    return out


def _measured(dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    digest = engine_base.settings_hash(dep)
    vram = state.latest(dep["id"], "footprint_vram_mb", digest)
    if not vram:
        return None
    ram = state.latest(dep["id"], "footprint_ram_mb", digest)
    return {"basis": "measured", "vram_mb": int(vram["value"]), "ram_mb": int(ram["value"]) if ram else None, "measured_at": vram["at"]}


def estimate_remote(info: Dict[str, Any], context: Optional[int] = None, kv_type: str = "q8_0") -> Dict[str, Any]:
    """Fit check for a file that is not downloaded yet (header read over HTTP)."""
    machine = budget()
    ctx = int(context or min(info.get("context_length") or 8192, 32768))
    placed = fold_unified(place(info, ctx, kv_type, _vram_budget(machine), gpu_runtime=discrete_gpu(machine)), machine)
    ram_room = (machine.get("ram_total_mb") or 0) - machine["ram_reserve_mb"]
    verdict = "fits" if placed["placement"] in ("gpu", "moe-hybrid") else "tight" if placed["placement"] == "partial" else "slow"
    if ram_room and placed["ram_mb"] > ram_room:
        verdict = "wont_fit"
    return {"verdict": verdict, "context": ctx, **placed, "speed": SPEED_CLASS[placed["placement"]]}

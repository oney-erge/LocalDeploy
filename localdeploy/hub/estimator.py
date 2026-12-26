"""Memory estimates from the model file itself, corrected by what was measured on this machine.

The GGUF tensor table gives exact weight sizes and separates mixture-of-experts weights; the
attention metadata gives the KV cost per token. The estimate places weights the way llama.cpp's
``--fit`` does: everything on the GPU when it fits, otherwise MoE experts move to RAM first (the
dense part stays on the GPU), otherwise whole layers move to RAM. Once a deployment has run, its
measured footprint replaces the estimate (``basis: "measured"``).
"""
from __future__ import annotations

from bisect import bisect_left
from typing import Any, Dict, Optional

from . import measurement, system
from .placement import Placement, expert_prefix, gpu_weights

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


def _llama_batch(settings: Dict[str, Any], context: int) -> tuple[int, int, bool, str]:
    """Mirror llama.cpp command defaults and final overrides without exposing command arguments."""
    # The launcher sends -ub only alongside -b, defaulting to the requested batch in that case.
    batch = settings.get("batch")
    values = {"batch": batch or 2048, "ubatch": (settings.get("ubatch") or batch) if batch else 512,
              "parallel": settings.get("parallel", 1)}
    numeric = {"-ub": "ubatch", "--ubatch-size": "ubatch", "-b": "batch", "--batch-size": "batch",
               "-np": "parallel", "--parallel": "parallel"}
    unified = False
    reason = ""
    if settings.get("flavor") not in (None, "llama.cpp") or settings.get("binary"):
        reason = "The selected llama.cpp build may allocate a full cache."
    args = settings.get("extra_args") or []
    try:
        if not isinstance(args, (list, tuple)):
            raise ValueError
        for i, arg in enumerate(args):
            flag, sep, value = str(arg).partition("=")
            if flag in numeric:
                values[numeric[flag]] = value if sep else args[i + 1]
            elif flag in ("--kv-unified", "-kvu", "--no-kv-unified", "-no-kvu"):
                unified = flag in ("--kv-unified", "-kvu")
            elif flag == "--swa-full":
                reason = "The --swa-full option reserves the full context for every layer."
            elif flag in ("--override-kv", "-c", "--ctx-size", "-ctk", "-ctv", "--cache-type-k", "--cache-type-v",
                          "--kv-unified-per-slot"):
                reason = "Runtime overrides make the sliding cache size uncertain."
        batch, ubatch, parallel = (int(values[k]) for k in ("batch", "ubatch", "parallel"))
        if min(batch, ubatch, parallel) < 1:
            raise ValueError
    except (IndexError, TypeError, ValueError, OverflowError):
        return min(context, 512), 1, False, "The batch size or parallel sequence count is uncertain."
    return min(ubatch, batch, context), parallel, unified, reason


def _cache(info: Dict[str, Any], context: int, kv_type: str, engine: Optional[str],
           kind: str, settings: Optional[Dict[str, Any]]) -> tuple[int, Dict[str, Any]]:
    swa = info.get("swa") or {}
    ubatch, parallel, unified = 512, 1, False
    reason = "The runtime may allocate a full cache."
    full_tokens = context
    if engine == "llamacpp":
        from .engines import get as get_engine

        defaults = get_engine(engine).default_settings({"kind": kind}, info)
        ubatch, parallel, unified, reason = _llama_batch({**defaults, **(settings or {})}, context)
        # llama-context.cpp pads the pool before splitting slots and padding each slot again.
        full_tokens = (context + 255) // 256 * 256
        if not unified:
            full_tokens = (full_tokens // parallel + 255) // 256 * 256 * parallel
            full_tokens = max(context, full_tokens)
    full = int(kv_bytes_per_token(info, kv_type) * full_tokens)
    layers = int(info.get("attention_layers", info.get("layers")) or 0)
    details = {"mode": "full", "source": "default", "reason": "All attention layers use the full context.",
               "window": swa.get("window"), "window_tokens": full_tokens, "sliding_layers": 0, "full_layers": layers,
               "ubatch": ubatch, "parallel": parallel, "unified": unified, "full_mb": round(full / MB)}
    if not swa:
        return full, details
    if swa.get("source") not in ("gguf", "gpt-oss") or not swa.get("window"):
        reason = "The GGUF does not identify a reliable window and layer pattern."
    if reason:
        return full, {**details, "source": "fallback", "reason": reason}
    if not swa["layers"]:
        return full, details

    # llama-kv-cache-iswa.cpp: a unified pool shares one micro-batch, otherwise each stream gets one.
    streams = 1 if unified else parallel
    cells = swa["window"] * (parallel if unified else 1) + ubatch
    tokens = min(full_tokens, (cells + 255) // 256 * 256 * streams)
    elems = swa["full_elems_per_token"] * full_tokens + swa["elems_per_token"] * tokens
    size = int(elems * KV_BYTES.get(kv_type.lower(), 2.0))
    reason = ("llama.cpp alternates sliding and full attention for GPT-OSS." if swa["source"] == "gpt-oss"
              else "The GGUF specifies which layers use sliding attention.")
    return size, {**details, "mode": "sliding", "source": swa["source"], "reason": reason, "window_tokens": tokens,
                  "sliding_layers": swa["layers"], "full_layers": layers - swa["layers"]}


def place(info: Dict[str, Any], context: int, kv_type: str, vram_budget_mb: Optional[int],
          gpu_runtime: bool = True, *, engine: Optional[str] = None, kind: str = "chat",
          settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Where the weights go for a given VRAM budget, and what that costs in VRAM and RAM. ``gpu_runtime`` False is a
    machine without a discrete GPU (CPU only, or Apple's unified memory): no CUDA context, and a small process."""
    plan = Placement.read(settings or {}) if engine == "llamacpp" else Placement(None, None, False)
    if plan.gpu_layers == 0:
        gpu_runtime = False
        vram_budget_mb = 0
    weights = int(info.get("tensor_bytes") or 0)
    experts = int(info.get("expert_bytes") or 0)
    dense = weights - experts
    kv, cache = _cache(info, max(1, context), kv_type, engine, kind, settings)
    extra = overhead_mb(info, ubatch=cache["ubatch"], gpu_runtime=gpu_runtime) * MB
    host_gpu = HOST_MB["gpu"] if gpu_runtime else HOST_MB_NO_GPU_RUNTIME
    host_cpu = (HOST_MB["cpu"] if gpu_runtime else HOST_MB_NO_GPU_RUNTIME) * MB
    full = weights + kv + extra
    result: Dict[str, Any] = {"weights_mb": weights // MB, "experts_mb": experts // MB, "kv_mb": round(kv / MB), "overhead_mb": extra // MB,
                              "full_gpu_vram_mb": full // MB, "kv_cache": cache}
    budget = None if vram_budget_mb is None else int(vram_budget_mb) * MB
    layers = max(1, int(info.get("layers") or 1))
    if plan.explicit and plan.gpu_layers != 0 and gpu_runtime:
        # Keep explicit settings even when they exceed the budget. Partial offload divides
        # the KV cache in proportion to block count, an approximation for hybrid attention.
        gpu = min(layers, plan.gpu_layers if plan.gpu_layers is not None else layers)
        cpu = min(layers, layers if plan.all_experts else plan.cpu_experts or 0) if experts else 0
        on_gpu = gpu_weights(info, layers, gpu, cpu)
        gpu_kv = kv * gpu // layers
        placement = "partial" if gpu < layers else "moe-hybrid" if on_gpu < weights else "gpu"
        host = host_gpu * MB if placement == "gpu" else host_cpu
        if experts:
            result["cpu_moe_layers"] = cpu
        share = (on_gpu - dense) / experts if placement == "moe-hybrid" else gpu / layers
        return {**result, "placement": placement, "gpu_layers": gpu, "gpu_layer_share": round(share, 3),
                "vram_mb": (on_gpu + gpu_kv + extra + MB - 1) // MB,
                "ram_mb": (weights - on_gpu + kv - gpu_kv + host + MB - 1) // MB}
    if budget is None or full <= budget:
        return {**result, "placement": "gpu", "vram_mb": full // MB, "ram_mb": host_gpu, "gpu_layer_share": 1.0}
    if experts and dense + kv + extra <= budget:
        prefix = expert_prefix(info, layers)
        cpu = bisect_left(prefix, full - budget)
        moved = prefix[cpu]
        return {**result, "placement": "moe-hybrid", "vram_mb": (full - moved) // MB,
                "ram_mb": (moved + host_cpu) // MB, "cpu_moe_layers": cpu,
                "gpu_layer_share": round(1 - moved / experts, 2)}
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


def _verdict(placed: dict, machine: dict, vram_limit: int | None) -> str:
    """Use the same memory limits for a remote file and an installed deployment."""
    ram = machine.get("ram_total_mb")
    if ram and placed["ram_mb"] > ram - machine.get("ram_reserve_mb", 0):
        return "wont_fit"
    if placed["placement"] == "cpu":
        return "slow"
    if vram_limit is not None and placed["vram_mb"] > vram_limit:
        return "wont_fit"
    return "tight" if placed["placement"] == "partial" else "fits"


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
    if dep.get("engine") == "llamacpp":
        # Without -c the server starts from the trained context. Automatic fitting may reduce it.
        return int((dep.get("tuned") or {}).get("default_context") or (dep.get("settings") or {}).get("default_context")
                   or (info or {}).get("context_length") or 8192)
    return int(min((info or {}).get("context_length") or 8192, 32768))


def estimate(dep: Dict[str, Any], vram_budget_mb: Optional[int] = None, machine: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Memory estimate for a deployment.

    ``vram_budget_mb`` is the VRAM the deployment may use (default: the whole GPU minus the reserve),
    so the same call answers "does it fit this machine" and "does it fit next to what is running". A measurement
    describes a start that had the memory it needed, so it does not answer for a smaller budget than it used.
    """
    from .engines import get as get_engine

    asked_mb = vram_budget_mb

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
            out.update({"estimated_vram_mb": out["vram_mb"], "estimated_ram_mb": out["ram_mb"], **measured})
        return out
    info = engine.model_info(dep)
    settings = {**engine.default_settings(dep, info), **(dep.get("settings") or {}), **(dep.get("tuned") or {})}
    if dep["engine"] == "ollama":
        from .ollama_settings import effective_kv

        kv_type = effective_kv()
    elif dep["engine"] == "llamacpp":
        # Chat defaults already incorporate dep["kv"]. With no cache flags the server uses f16.
        kv_type = str(settings.get("kv") or "f16")
    else:
        kv_type = str(settings.get("kv") or dep.get("kv") or "f16")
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
        cpu_only = (Placement.read(settings).gpu_layers == 0 if dep["engine"] == "llamacpp"
                    else settings.get("gpu_layers") == 0)
        if cpu_only:
            projector_mb = 0
            vram_budget_mb = 0
        placement_budget = None if vram_budget_mb is None else vram_budget_mb - projector_mb
        placed = place(info, context, kv_type, placement_budget,
                       gpu_runtime=discrete_gpu(machine) and not cpu_only, engine=dep["engine"],
                       kind=dep.get("kind", "chat"), settings=settings)
        if projector_mb:
            placed["vram_mb"] += projector_mb
            placed["projector_mb"] = projector_mb
        fold_unified(placed, machine)
        verdict = _verdict(placed, machine, vram_budget_mb)
        if dep.get("kind") == "decision" and verdict == "slow":
            verdict = "fits"  # a small decision model belongs on the CPU: it answers in about a second there
        out = {"basis": "gguf", "verdict": verdict, "context": context, "kv_type": kv_type, **placed,
               "speed": SPEED_CLASS[placed["placement"]], "model": {k: info.get(k) for k in ("arch", "quant", "params_b", "experts", "experts_used", "mtp_layers", "layers")},
               "headline": f"{placed['vram_mb'] / 1024:.1f} GB VRAM + {placed['ram_mb'] / 1024:.1f} GB RAM at {context // 1024}K context ({SPEED_CLASS[placed['placement']]})"}
    measured = _measured(dep)
    if measured and (asked_mb is None or measured["vram_mb"] <= asked_mb):
        out.update({"estimated_vram_mb": out.get("vram_mb"), "estimated_ram_mb": out.get("ram_mb"), **measured})
        ram = measured.get("ram_mb")
        ram_text = f"{ram / 1024:.1f} GB RAM" if ram is not None else "RAM unavailable"
        out["headline"] = f"Measured here: {measured['vram_mb'] / 1024:.1f} GB VRAM + {ram_text}"
    return out


def _measured(dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return measurement.lookup(dep)


def default_kv_type(engine: Optional[str], kind: str, settings: Optional[Dict[str, Any]] = None) -> str:
    """Cache precision used before a deployment exists, for both Discover and recommendations."""
    if engine == "ollama":
        from .ollama_settings import effective_kv

        return effective_kv()
    return str((settings or {}).get("kv") or ("f16" if kind == "decision" else "q8_0"))


def expert_options(info: dict, context: int, machine: dict, kind: str) -> list[dict]:
    """Compare fixed expert placements with the same file, cache and machine snapshot."""
    layers = info.get("layers") or 0
    if not (layers and info.get("expert_bytes") and discrete_gpu(machine)) or info.get("split_count", 1) > 1:
        return []
    options = []
    for count in sorted({0, layers // 2, layers}):
        row = estimate_remote(info, context, machine=machine, engine="llamacpp", kind=kind,
                              settings={"gpu_layers": layers + 1, "n_cpu_moe": count})
        options.append({key: row[key] for key in ("cpu_moe_layers", "vram_mb", "ram_mb", "verdict")})
    return options


def estimate_remote(info: Dict[str, Any], context: Optional[int] = None, kv_type: Optional[str] = None, *,
                    machine: Optional[Dict[str, Any]] = None, engine: Optional[str] = None,
                    kind: str = "chat", settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fit check for a file that is not downloaded yet (header read over HTTP)."""
    machine = machine or budget()
    kv_type = kv_type or default_kv_type(engine, kind, settings)
    ctx = int(context or min(info.get("context_length") or 8192, 32768))
    placed = fold_unified(place(info, ctx, kv_type, _vram_budget(machine), gpu_runtime=discrete_gpu(machine),
                                engine=engine, kind=kind, settings=settings), machine)
    verdict = _verdict(placed, machine, _vram_budget(machine))
    return {"verdict": verdict, "context": ctx, "kv_type": kv_type, **placed, "speed": SPEED_CLASS[placed["placement"]]}

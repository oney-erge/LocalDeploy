"""Which models are worth trying on this machine, per use case.

Candidates come from the curated list, the models already on disk, and (online) the Ollama library's popular
models. Each candidate's best variant is checked against this machine: memory from the model file's header
(read remotely before download when needed), placement the way llama.cpp's --fit places it, and a speed
prediction from the GPU's memory bandwidth (replaced by a measurement once the model has run here). The ranking
favours quality, then fit and speed; ``prefer`` shifts that balance.
"""
from __future__ import annotations

import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import estimator, gguf, pressure, state, system
from .catalog import USE_CASES, CatalogError, cached
from .catalog import curated as curated_source

UNIFIED_GPU_SHARE = 0.7  # macOS lets the GPU use about this much of unified memory by default
RAM_BANDWIDTH = 60  # GB/s, dual-channel DDR5; experts read from RAM are bound by this
EFFICIENCY = 0.7    # share of peak bandwidth llama.cpp reaches when decoding (measured 0.75 on an RTX 5090)
MTP_SPEEDUP = 2.3   # measured with Qwen3.8 27B on llama.cpp: 184 vs 80 tok/s
PER_TOKEN_OVERHEAD_S = 0.0025
MIN_ONLINE_DOWNLOADS = 500_000  # Ollama library models outside the curated list must be widely used
CONTEXT = {"coding": 65536, "long": 131072, "chat": 16384, "vision": 16384, "fast": 16384, "embed": 8192, "rerank": 8192,
           "decision": 4096}
MIN_TPS = {"coding": 20, "long": 10, "chat": 15, "vision": 10, "fast": 30, "embed": 0, "rerank": 0, "decision": 0}


def hardware() -> Dict[str, Any]:
    from ..control.hardware import detect_hardware
    from . import paths
    from .engines import get as get_engine

    hw = detect_hardware()
    gpu = (hw.get("gpus") or [{}])[0]
    system_info = hw.get("system") or {}
    ram_mb = int(system_info.get("ram_total_mb") or 0)
    unified = bool(gpu.get("unified_memory"))
    # Unified: the GPU's memory is part of RAM. Placement uses its share, and the RAM check counts both parts.
    vram_mb = int(ram_mb * UNIFIED_GPU_SHARE) if unified else int((hw.get("gpu_summary") or {}).get("best_pool_total_mb") or gpu.get("vram_total_mb") or 0)
    # Decode speed is bound by it. Cards whose driver does not report it get an estimate from their size.
    bandwidth = gpu.get("bandwidth_gbs") or (100 if unified else max(200, int(vram_mb / 1024 * 30)) if vram_mb else 0)
    machine = estimator.budget()
    ollama = get_engine("ollama").detect()
    vram_available, ram_available = _available_with_unloadable(machine, vram_mb, ram_mb)
    def free_space(path):
        while not path.exists() and path != path.parent:
            path = path.parent
        try:
            return shutil.disk_usage(path).free
        except OSError:
            return None

    return {"gpu": gpu.get("name"), "vram_mb": vram_mb, "ram_mb": ram_mb, "unified_memory": unified,
            "vram_available_mb": vram_available, "ram_available_mb": ram_available,
            "vram_reserve_mb": machine.get("vram_reserve_mb", 1536), "ram_reserve_mb": machine.get("ram_reserve_mb", 0),
            "ollama_installed": bool(ollama.get("installed") or ollama.get("running")),
            "model_disk_free": free_space(paths.models_dir()), "ollama_disk_free": free_space(paths.ollama_models_dir()),
            "bandwidth_gbs": bandwidth, "cpu_cores": system_info.get("physical_cores"),
            "wsl": system.wsl_available()}


def header_for(ref: str) -> Optional[Dict[str, Any]]:
    """GGUF summary for a variant, from disk when present, otherwise from the remote file's header (cached)."""
    from .engines.ollama import ollama_blobs

    tag = ref[len("ollama:"):] if ref.startswith("ollama:") else ref
    if ":" in tag and not tag.startswith(("hf:", "strata:")) and not tag.lower().endswith(".gguf"):
        blob = ollama_blobs(tag).get("model")
        if blob and blob.exists():
            return gguf.read_cached(blob)

        def remote() -> Dict[str, Any]:
            from .catalog.ollama_library import blob_url

            url = blob_url(tag)
            if not url:
                raise CatalogError(f"No model file for {tag} in Ollama's registry.")
            return _slim(gguf.read_remote(url))

        return cached(f"header:{ref}", 30 * 24 * 3600, remote, version=3)
    if ref.lower().endswith(".gguf") and not ref.startswith("hf:"):  # a file in a folder of the user's
        return gguf.read_cached(Path(ref)) if Path(ref).is_file() else None
    if ref.startswith("hf:"):
        from . import paths

        local = paths.models_dir() / ref[3:]
        if local.exists():
            return gguf.read_cached(local)
        repo, path = "/".join(ref[3:].split("/")[:2]), "/".join(ref[3:].split("/")[2:])
        from .catalog.huggingface import header

        return cached(f"header:{ref}", 30 * 24 * 3600, lambda: _slim(header(repo, path)), version=3)
    return None


def _slim(info: Dict[str, Any]) -> Dict[str, Any]:
    return info if info.get("expert_bytes") else {**info, "layer_bytes": [], "expert_layer_bytes": []}


def _approx_info(size_bytes: int, params_b: float, active_b: Optional[float], context_len: int) -> Dict[str, Any]:
    """When no header can be read: weights from the download size, KV from a typical layout for the size."""
    layers = max(16, int(12 + 1.6 * math.sqrt(max(params_b, 0.5)) * 6))
    experts_share = 1 - (active_b / params_b) if active_b and params_b else 0
    return {"tensor_bytes": size_bytes, "expert_bytes": int(size_bytes * experts_share * 0.95), "layers": layers,
            "kv_elems_per_token": layers * 8 * 256 // (4 if active_b else 2), "vocab_size": 150000, "embedding_length": 4096,
            "experts": 128 if active_b else 0, "experts_used": 8 if active_b else 0}


def predict_tps(info: Dict[str, Any], placed: Dict[str, Any], hw: Dict[str, Any], engine: str) -> Optional[float]:
    """Decode speed from the bytes each token reads: weights on the GPU at its bandwidth, the rest at RAM bandwidth.
    None when part of the model would be on a GPU whose bandwidth is unknown."""
    gpu_bw = (hw.get("bandwidth_gbs") or 0) * 1e9
    ram_bw = RAM_BANDWIDTH * 1e9
    total = float(info.get("tensor_bytes") or 0)
    experts = float(info.get("expert_bytes") or 0)
    active_share = (info.get("experts_used") or 0) / (info.get("experts") or 1) if experts else 0
    bytes_per_token = (total - experts) + experts * active_share
    placement = placed["placement"]
    share_gpu = 1.0 if placement == "gpu" else 0.0 if placement == "cpu" else float(placed.get("gpu_layer_share") or 0)
    if placement == "moe-hybrid":
        cpu_bytes = experts * active_share * (1 - share_gpu)
    else:
        cpu_bytes = bytes_per_token * (1 - share_gpu)
    gpu_bytes = bytes_per_token - cpu_bytes
    if gpu_bytes > 0 and not gpu_bw:
        return None
    seconds = (gpu_bytes / gpu_bw if gpu_bytes > 0 else 0.0) + cpu_bytes / ram_bw
    # Bandwidth bounds the weights' share; a fixed per-token cost (kernel launches, sampling, attention) bounds the
    # rest, which matters for small and mixture-of-experts models.
    tps = 1.0 / (seconds / EFFICIENCY + PER_TOKEN_OVERHEAD_S)
    # MTP drafting was measured on a dense model (Qwen3.8 27B) with all of it on the GPU; elsewhere its gain is unknown,
    # so none is assumed. A mixture of experts reads other experts for every drafted token: applying the dense gain
    # predicted 530 tok/s for Qwen3.6 35B-A3B and made it the "Speed" pick.
    if engine == "llamacpp" and info.get("mtp_layers") and placement == "gpu" and not experts:
        tps *= MTP_SPEEDUP
    return round(tps, 1)


def _installed_refs() -> Dict[str, str]:
    from . import library

    out = {}
    for item in library.items(usage=False):  # what is on disk; what is loaded does not matter here
        if item["store"] == "strata" and item.get("strata_id"):
            from ..strata import catalog as strata_catalog

            for entry in strata_catalog.entries():
                if str(entry.get("model", "")).lower() == str(item["strata_id"]).lower():
                    out[f"strata:{entry['id']}"] = item["id"]
        if item["store"] == "ollama":
            out[item["name"]] = item["id"]
            out[f"ollama:{item['name']}"] = item["id"]
        elif item.get("model_ref"):
            out[item["model_ref"]] = item["id"]
        elif item["store"] == "strata" and item.get("strata_id"):
            out[f"strata:{item['strata_id']}"] = item["id"]
    return out


def measured_here(dep: Dict[str, Any]) -> Optional[float]:
    """Generation speed measured on this machine with the deployment's current settings."""
    from .engines import settings_hash

    digest = settings_hash(dep)
    row = state.latest(dep["id"], "decode_tps", digest) or state.latest(dep["id"], "quick_decode_tps", digest)
    return float(row["value"]) if row else None


def _measured_tps(variant: Dict[str, Any], card: Dict[str, Any], hw: Dict[str, Any]) -> tuple[Optional[float], Optional[str]]:
    """Generation speed measured on this machine: a deployment of this model with its current settings, or the
    curated list's measurement when it was taken on the same GPU."""
    from . import config

    for dep in config.deployments(include_disabled_profiles=True).values():
        if dep["id"] == variant.get("deployment") or plain_ref(dep.get("model")) == plain_ref(variant["ref"]):
            tps = measured_here(dep)
            if tps:
                return tps, "local"
    gpu = str(hw.get("gpu") or "").lower()
    for machine, tps in (card.get("measured_tps") or {}).items():
        if gpu.endswith(machine.lower()):  # the same card: not its laptop version or its Ti
            return float(tps), "reference"
    return None, None


def _projector(ref: str, online: bool) -> Optional[Dict[str, Any]]:
    """The vision projector llama.cpp loads with a chat model from Hugging Face ({path, size} in bytes, on_disk): the
    one next to the file once downloaded, otherwise the repo's first, which Get & run downloads."""
    if not ref.startswith("hf:"):
        return None
    from . import paths

    local = paths.models_dir() / ref[3:]
    try:
        if local.exists():
            siblings = [p for p in local.parent.glob("*.gguf") if "mmproj" in p.name.lower()]
            return {"path": siblings[0].name, "size": siblings[0].stat().st_size, "on_disk": True} if len(siblings) == 1 else None
        if not online:
            return None
        from .catalog.huggingface import _api

        repo = "/".join(ref[3:].split("/")[:2])
        tree = cached(f"hf-tree:{repo}", 6 * 3600, lambda: _api(f"models/{repo}/tree/main", recursive="true"))
        found = [{"path": f["path"], "size": int((f.get("lfs") or {}).get("size") or f.get("size") or 0), "on_disk": False} for f in tree
                 if f.get("type") == "file" and f.get("path", "").lower().endswith(".gguf") and "mmproj" in f["path"].lower()]
        return found[0] if found else None
    except Exception:  # noqa: BLE001 - an estimate without the projector beats no pick
        return None


def _projector_mb(ref: str, online: bool) -> int:
    """GPU memory of that projector, counted as the estimator counts it once the files are on disk (size plus 256 MB)."""
    found = _projector(ref, online)
    return int(found["size"] / estimator.MB) + 256 if found else 0


def _available_with_unloadable(machine: Dict[str, Any], vram_total_mb: int, ram_total_mb: int) -> tuple:
    """Memory a recommended model can have: what is free now plus what the models LocalDeploy can unload hold (its
    own deployments, every model loaded in Ollama, a running Strata), never more than the machine has. Without the
    second part, a model loaded a minute ago made the best model "not fit" and a small one came first."""
    vram_free, ram_free = machine.get("vram_free_mb"), machine.get("ram_available_mb")
    held_vram = held_ram = 0
    try:
        from . import scheduler

        for resident in scheduler.residents(max_age=5.0):
            held_vram += int(resident.get("vram_mb") or 0)
            held_ram += int(resident.get("ram_mb") or 0)
    except Exception:  # noqa: BLE001 - without the residents, the free memory alone is the safe answer
        held_vram = held_ram = 0
    if vram_free is not None:
        vram_free = int(vram_free) + held_vram
        if vram_total_mb:
            vram_free = min(vram_free, int(vram_total_mb))
    if ram_free is not None:
        ram_free = int(ram_free) + held_ram
        if ram_total_mb:
            ram_free = min(ram_free, int(ram_total_mb))
    return vram_free, ram_free


def _budgets(hw: Dict[str, Any]) -> tuple[int, int]:
    """(VRAM, RAM) in MB a model may take: what is available less what LocalDeploy keeps free."""
    available_vram, available_ram = hw.get("vram_available_mb"), hw.get("ram_available_mb")
    vram = (available_vram if available_vram is not None else hw["vram_mb"]) - hw.get("vram_reserve_mb", 1536)
    ram = (available_ram if available_ram is not None else hw["ram_mb"]) - hw.get("ram_reserve_mb", estimator.default_ram_reserve_mb(hw["ram_mb"]))
    return max(0, vram), max(0, ram)


def _all_freed(hw: Dict[str, Any]) -> Dict[str, Any]:
    """The same machine with other programs closed."""
    return {**hw, "vram_available_mb": hw["vram_mb"], "ram_available_mb": hw["ram_mb"]}


def _shortage(estimate: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, int]:
    """How much more memory a placement needs than there is now."""
    vram_budget, ram_budget = _budgets(hw)
    vram, ram = int(estimate.get("vram_mb") or 0), int(estimate.get("ram_mb") or 0)
    if hw.get("unified_memory"):
        vram, ram = 0, vram + ram
    return {"vram_mb": max(0, vram - vram_budget), "ram_mb": max(0, ram - ram_budget)}


def _merge(now: List[Dict[str, Any]], freed: List[Dict[str, Any]], hw: Dict[str, Any], usable, beats) -> tuple:
    """One ranking out of two: models that fit now, and models that fit once other programs give their memory back.

    Asking only what fits now left a person with ComfyUI open without a single suggestion, although their machine runs
    a dozen models. A model that fits now comes first, unless it is too slow for the use case (``usable``) and one that
    is not would fit. Returns the ranking and the best model worth freeing memory for: one that outranks (``beats``)
    the first pick when that one fits now. It may be a model that runs now too, only slower."""
    for option in now:
        option["short"] = {"vram_mb": 0, "ram_mb": 0}
    for option in freed:
        option["short"] = _shortage(option["placement"], hw)
    ready = {option["card"]["id"] for option in now if usable(option)}
    freed = [option for option in freed if any(option["short"].values())]
    better = freed[0] if ready and freed and usable(freed[0]) and beats(freed[0], now[0]) else None
    freed = [option for option in freed if option["card"]["id"] not in ready]
    worth_freeing = {option["card"]["id"] for option in freed if usable(option)}
    merged = ([o for o in now if usable(o)] + [o for o in freed if usable(o)]
              + [o for o in now if not usable(o) and o["card"]["id"] not in worth_freeing] + [o for o in freed if not usable(o)])
    return merged, better


def _with_memory(pick: Dict[str, Any], short: Dict[str, int]) -> Dict[str, Any]:
    """Says on a pick whether it fits now, and if not, how much is missing and which programs hold it."""
    pick["fits_now"] = not any(short.values())
    pick["freeing"] = None
    if not pick["fits_now"]:
        held_by = pressure.holders(short["vram_mb"], short["ram_mb"])
        needs = " and ".join(f"{mb / 1024:.1f} GB more {label}" for mb, label in
                             ((short["vram_mb"], "GPU memory"), (short["ram_mb"], "RAM")) if mb)
        message = f"needs {needs} than is free now"
        if held_by:
            message += f" ({pressure.sentence(held_by)})"
        pick["freeing"] = {**short, "held_by": held_by, "message": message}
        pick["reason"] = f"{pick['reason'].rstrip('.')}; {message}."
    return pick


def _evaluate(card: Dict[str, Any], variant: Dict[str, Any], use_case: str, hw: Dict[str, Any], installed: Dict[str, str],
              exact: bool) -> Optional[Dict[str, Any]]:
    engine = variant["engine"]
    ref = variant["ref"]
    is_installed = ref in installed or ref.replace("ollama:", "") in installed
    ollama_source = not ref.startswith(("hf:", "strata:")) and engine not in ("vllm", "afterimage")
    disk_free = hw.get("ollama_disk_free" if ollama_source else "model_disk_free")
    if not is_installed and disk_free is not None and variant.get("size_bytes") and variant["size_bytes"] > disk_free:
        return None
    needs_ollama = (engine == "ollama" or (ollama_source and not is_installed)) and hw.get("ollama_installed") is False
    ctx = min(CONTEXT.get(use_case, 16384), int(variant.get("context") or card.get("context") or 32768))
    vram_budget, ram_budget = _budgets(hw)
    projector: Optional[Dict[str, Any]] = None
    if engine == "strata":
        from ..strata import cli as strata_cli

        if not strata_cli.find_strata():
            return None
        needs = card.get("needs") or {}
        if vram_budget < needs.get("min_vram_gb", 12) * 1024 or ram_budget < needs.get("min_ram_gb", 60) * 1024:
            return None
        placed = {"placement": "strata", "vram_mb": vram_budget, "ram_mb": int(needs.get("min_ram_gb", 60) * 1024)}
        tps = None
        info = None
    else:
        info = None
        if exact:
            try:
                info = header_for(variant["ref"])
            except Exception:  # noqa: BLE001 - fall back to an approximation from the size
                info = None
        if not info:
            if not variant.get("size_bytes"):
                return None
            info = _approx_info(int(variant["size_bytes"]), float(card.get("params_b") or 7), card.get("active_params_b"), ctx)
        # A llama.cpp chat model from Hugging Face comes with its vision projector, which loads on the GPU too.
        projector = _projector(ref, exact) if engine == "llamacpp" and use_case not in ("embed", "rerank", "decision") else None
        projector_mb = int(projector["size"] / estimator.MB) + 256 if projector and hw["vram_mb"] else 0
        kind = use_case if use_case in ("embed", "rerank", "decision") else "chat"
        kv_type = estimator.default_kv_type(engine, kind)
        placed = estimator.place(info, ctx, kv_type, max(0, vram_budget - projector_mb) if hw["vram_mb"] else 0,
                                 gpu_runtime=bool(hw["vram_mb"]) and not hw.get("unified_memory"), engine=engine,
                                 kind=kind)
        if projector_mb:
            placed["vram_mb"] = (placed.get("vram_mb") or 0) + projector_mb
            placed["projector_mb"] = projector_mb
        uses_ram = placed["ram_mb"] + ((placed.get("vram_mb") or 0) if hw.get("unified_memory") else 0)
        if uses_ram > ram_budget:
            return None
        tps = predict_tps(info, placed, hw, engine)
    measured, measurement_source = _measured_tps(variant, card, hw)
    speed = measured or tps
    # Too slow for the use case: kept only so a machine where nothing is fast enough still gets an answer.
    slow = speed is not None and speed < MIN_TPS.get(use_case, 10) and placed["placement"] != "strata"
    return {"card": card, "variant": variant, "context": ctx, "placement": placed, "predicted_tps": tps, "slow": slow,
            "measured_tps": measured, "measurement_source": measurement_source, "installed": is_installed, "needs_ollama": needs_ollama,
            "exact": bool(info and exact and "file_bytes" in info), "projector": projector}


# Speed counts in full from this many tok/s. 60 is "fast enough to read along": past it, Balanced and Quality choose by
# quality. Speed keeps counting up to 300, or every model past 60 tok/s would tie and the largest would win (a 22.6 GB
# model at 64 tok/s came first for "Chat, Speed" when a 0.5 GB one answered at 343).
SPEED_SCALE = {"balanced": 60.0, "quality": 60.0, "speed": 300.0}


def _score(c: Dict[str, Any], use_case: str, prefer: str, speed_scale: Optional[float] = None) -> float:
    card = c["card"]
    rank = (card.get("rank") or {}).get(use_case)
    # Outside the curated list only the size speaks for a model. It grows fast enough that a 0.8B model someone once
    # downloaded does not come before the curated 2B one.
    quality = 1.0 / (1 + 0.15 * (rank - 1)) if rank else 0.35 + 0.1 * math.log1p(card.get("params_b") or 1)
    fit = {"gpu": 1.0, "strata": 1.0, "moe-hybrid": 0.85, "partial": 0.5, "cpu": 0.3}[c["placement"]["placement"]]
    if use_case in ("embed", "rerank") and c["placement"]["placement"] == "cpu":
        fit = 0.95  # small models run well on the CPU
    speed = c["measured_tps"] or c["predicted_tps"] or 40
    speed_factor = min(1.0, speed / (speed_scale or SPEED_SCALE[prefer]))
    weights = {"quality": (0.75, 0.25), "speed": (0.35, 0.65), "balanced": (0.6, 0.4)}[prefer]
    bonus = 0.05 if c["installed"] else 0.0
    return round((weights[0] * quality + weights[1] * speed_factor + bonus) * fit, 4)


def _order(c: Dict[str, Any], use_case: str, prefer: str) -> tuple:
    """Sort key: candidates fast enough for the use case by score; too-slow ones (the fallback when nothing is fast
    enough) after them. Speed then limits the choice, so it is preferred and judged against the speed the use case
    wants: 2 tok/s for a coding agent ranks far below 10."""
    if c["slow"]:
        return (bool(c.get("needs_ollama")), 1, -_score(c, use_case, "speed", speed_scale=MIN_TPS.get(use_case, 10)))
    return (bool(c.get("needs_ollama")), 0, -_score(c, use_case, prefer))


def _reason(c: Dict[str, Any], hw: Dict[str, Any], use_case: str) -> str:
    placed = c["placement"]
    card = c["card"]
    where = {
        "gpu": (f"runs on the GPU in your {hw['ram_mb'] // 1024} GB of unified memory" if hw.get("unified_memory")
                else f"fits entirely on your {hw['vram_mb'] // 1024} GB GPU"),
        "strata": f"runs through Strata on your {hw['vram_mb'] // 1024} GB GPU with its experts in your {hw['ram_mb'] // 1024} GB of RAM (it runs alone)",
        "moe-hybrid": f"its dense layers fit on your GPU and its experts in RAM ({placed.get('vram_mb', 0) / 1024:.0f} GB VRAM + {placed.get('ram_mb', 0) / 1024:.0f} GB RAM)",
        "partial": "part of it runs from RAM, so it is slower",
        "cpu": "runs on the CPU",
    }[placed["placement"]]
    speed = f"{c['measured_tps']:.0f} tok/s measured {'on this machine' if c.get('measurement_source') == 'local' else 'on a similar GPU'}" if c["measured_tps"] else (
        f"about {c['predicted_tps']:.0f} tok/s predicted" if c["predicted_tps"] else "")
    measured_note = next(iter((card.get("measured") or {}).items()), None)
    parts = [f"{card['name']}: {where} at {c['context'] // 1024}K context"]
    if speed:
        parts.append(speed)
    if c.get("slow"):
        parts.append(f"slower than the {MIN_TPS.get(use_case, 10)} tok/s this use case wants, but the best fit for this machine")
    if c["installed"]:
        parts.append("already downloaded")
    if c.get("needs_ollama"):
        parts.append("requires Ollama, which is not installed")
    if measured_note and not c["measured_tps"]:
        parts.append(f"Reference on {measured_note[0]}: {measured_note[1]}")
    return "; ".join(parts) + "."


def _card_of(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A model on disk as a catalog card with one variant; None when its size is not known."""
    from .catalog import card, use_cases_for

    info = item.get("info") or {}
    if item.get("error") or item["store"] not in ("ollama", "localdeploy", "gguf-folder") or not info.get("params_b"):
        return None
    engine = "ollama" if item["store"] == "ollama" else "llamacpp"
    caps = (["vision"] if item.get("vision") else []) + (["tools"] if (info.get("params_b") or 0) >= 3 else [])
    uses = use_cases_for(caps, f"{item['name']} {info.get('arch') or ''}", info.get("params_b"))
    if info.get("pooling") not in (None, 0):
        uses = ["embed"]
    return card("installed", item["id"], item["name"], params_b=info.get("params_b"), capabilities=caps, use_cases=uses,
                context=info.get("context_length"), formats=["ollama" if engine == "ollama" else "gguf"], engines=[engine],
                variants=[{"ref": item["name"] if engine == "ollama" else item.get("model_ref") or item.get("path"), "engine": engine,
                           "quant": info.get("quant"), "size_bytes": item.get("size_bytes"), "context": info.get("context_length")}])


def _current(dep: Dict[str, Any], cards: List[Dict[str, Any]]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """(card, variant) of the model a deployment runs. The same model may be listed in another package (another
    quantization, Ollama instead of a file): it is that card, or someone would be offered the model they have."""
    from . import library

    item = library.item_for(dep)
    own = _card_of(item) if item else None
    variant = own["variants"][0] if own else None
    ref = variant["ref"] if variant else dep.get("model")
    for card in cards:
        listed = next((v for v in card["variants"] if plain_ref(v["ref"]) == plain_ref(ref)), None)
        if listed:
            return card, {**listed, "deployment": dep["id"]}
    if not own or not variant:
        return None
    variant = {**variant, "deployment": dep["id"]}
    name = gguf.model_name(ref)
    same = next((c for c in cards if name in {gguf.model_name(c["name"]), *(gguf.model_name(v["ref"]) for v in c["variants"])}), None)
    return same or own, variant


def _installed_cards(use_case: str, known: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Models already on disk that the curated list does not cover, as candidates (no download needed)."""
    from . import library

    covered = {v["ref"].replace("ollama:", "") for c in known for v in c["variants"]}
    out = []
    for item in library.items():
        found = _card_of(item)
        if found and found["variants"][0]["ref"] not in covered and use_case in found["use_cases"]:
            out.append(found)
    return out


def plain_ref(ref: Any) -> str:
    """One spelling for a model, whichever part of LocalDeploy wrote it down: Ollama's prefix and its default tag are
    optional, and a file may be written with either slash."""
    text = str(ref or "").removeprefix("ollama:").removesuffix(":latest").replace("\\", "/")
    return text.lower()


def recommend(use_case: str = "coding", prefer: str = "balanced", limit: int = 3, online: bool = True,
              current: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The best models for a use case. With ``current`` (the deployment someone uses now) the answer also places its model
    in the same ranking: ``current`` holds it as a pick, and every other pick says whether it comes before it
    (``ahead``). None when nothing is known about that model."""
    if use_case not in USE_CASES:
        raise ValueError(f"Unknown use case '{use_case}'. Choose one of: {', '.join(USE_CASES)}.")
    if prefer not in ("balanced", "quality", "speed"):
        raise ValueError("prefer must be balanced, quality or speed.")
    if use_case == "decision":
        return recommend_decision(prefer, limit)
    hw = hardware()
    installed = _installed_refs()
    cards: List[Dict[str, Any]] = list(curated_source.for_use_case(use_case))
    cards.extend(_installed_cards(use_case, cards))
    if online:
        try:
            from .catalog import ollama_library

            seen = {v["ref"].replace("ollama:", "").split(":")[0] for c in cards for v in c["variants"]}
            wanted = [c for c in ollama_library.search("", limit=40)
                      if use_case in c["use_cases"] and c["key"] not in seen and (c.get("downloads") or 0) >= MIN_ONLINE_DOWNLOADS]
            # Each model's tag page is a request of its own: fetch them side by side (a first run has none cached).
            with ThreadPoolExecutor(max_workers=8) as pool:
                details = list(pool.map(lambda c: ollama_library.detail(c["key"], found=c), wanted))
            for detail in details:
                detail["variants"] = [v for v in detail["variants"] if v.get("size_bytes") and v["quant"] == "default"
                                      and not v["ref"].endswith(("-cloud", ":latest")) and "mlx" not in v["ref"]]
                if detail["variants"]:
                    cards.append(detail)
        except Exception:  # noqa: BLE001 - the curated list still answers offline
            pass
    def ranked(view: Dict[str, Any]) -> List[Dict[str, Any]]:
        evaluated: List[Dict[str, Any]] = []
        for c in cards:
            # The best variant of a model is the largest one that still fits and is fast enough.
            options = [result for variant in sorted(c["variants"], key=lambda v: -(v.get("size_bytes") or 0))
                       if (result := _evaluate(c, variant, use_case, view, installed, exact=False))]
            if options:
                evaluated.append(min(options, key=lambda r: _order(r, use_case, prefer)))
        evaluated.sort(key=lambda r: _order(r, use_case, prefer))
        # The exact check reads each candidate's GGUF header over HTTP the first time: read them side by side.
        candidates = evaluated[: limit + 3]
        with ThreadPoolExecutor(max_workers=max(1, len(candidates))) as pool:
            exacts = list(pool.map(lambda r: _evaluate(r["card"], r["variant"], use_case, view, installed, exact=online), candidates))
        considered.update(r["card"]["id"] for r in evaluated)
        return sorted((e for e in exacts if e), key=lambda r: _order(r, use_case, prefer))

    considered: set = set()
    now, everything = ranked(hw), _all_freed(hw)
    freed = ranked(everything) if _budgets(everything) != _budgets(hw) else []
    merged, better = _merge(now, freed, hw, usable=lambda r: not r["slow"],
                            beats=lambda r, best: _order(r, use_case, prefer) < _order(best, use_case, prefer))

    yours = None
    if current:
        known = _current(current, cards)
        if known:  # it runs here already, so it is judged as if other programs were closed
            yours = _evaluate(*known, use_case, everything, {**installed, known[1]["ref"]: current["id"]}, exact=online)

    def pick(rank: int, r: Dict[str, Any]) -> Dict[str, Any]:
        return _with_memory({
            "ahead": _order(r, use_case, prefer) < _order(yours, use_case, prefer) if yours else None,
            "rank": rank, "score": _score(r, use_case, prefer), "model": {k: r["card"].get(k) for k in _MODEL_FIELDS},
            "variant": r["variant"], "engine": r["variant"]["engine"], "context": r["context"], "installed": r["installed"],
            "projector": r.get("projector"),  # downloaded with it when not on disk: Get & run counts it in the download
            "estimate": {k: r["placement"].get(k) for k in ("placement", "vram_mb", "ram_mb")}, "exact_estimate": r["exact"],
            "predicted_tps": r["predicted_tps"], "measured_tps": r["measured_tps"], "measurement_source": r["measurement_source"], "reason": _reason(r, hw, use_case),
            "get_and_run": {"ref": r["variant"]["ref"], "engine": r["variant"]["engine"], "use_case": use_case, "context": r["context"]},
        }, r["short"])

    return {"use_case": use_case, "description": USE_CASES[use_case], "prefer": prefer, "hardware": hw,
            "picks": [pick(i, r) for i, r in enumerate(merged[:limit], 1)],
            "current": pick(0, {**yours, "short": {"vram_mb": 0, "ram_mb": 0}}) if yours else None,
            "better_if_freed": pick(0, better) if better else None, "considered": len(considered)}


_MODEL_FIELDS = ("id", "source", "name", "description", "params_b", "active_params_b", "capabilities", "license", "url")


def recommend_decision(prefer: str = "balanced", limit: int = 3) -> Dict[str, Any]:
    """Decision models for this machine, from the curated list: each placed on the CPU or the GPU (see decisions.py),
    with its estimated answer time. Accuracy order comes from the curated ranks (LocalDeploy's routing benchmark)."""
    from . import decisions

    hw = hardware()
    installed = _installed_refs()
    threads = decisions.default_threads()
    order = {
        "speed": lambda o: (o["latency_ms"] or 10**9, o["rank"]),
        "quality": lambda o: (o["rank"], o["latency_ms"] or 10**9),
        # balanced: the most accurate one that answers within about 1.5 s
        "balanced": lambda o: ((o["latency_ms"] or 10**9) > 1500, o["rank"], o["latency_ms"] or 10**9),
    }[prefer]

    def ranked(view: Dict[str, Any]) -> List[Dict[str, Any]]:
        free_vram, free_ram = _budgets(view)
        options = []
        for card in curated_source.for_use_case("decision"):
            variant = card["variants"][0]
            size_mb = int((variant.get("size_bytes") or 0) / 2**20)
            run_mb = int(size_mb * float(variant.get("run_size_ratio") or 1.0))  # a quantized copy is smaller than its source
            device = decisions.choose_device("auto", card.get("params_b"), run_mb * 2**20, {
                "vram_total_mb": view["vram_mb"], "vram_free_mb": free_vram, "vram_reserve_mb": 0})
            if device == "gpu" and run_mb + 1024 > free_vram:
                continue
            if device == "cpu" and run_mb + 512 > free_ram:
                continue
            latency = decisions.latency_ms(card.get("params_b"), variant.get("run_quant") or variant.get("quant"), device, threads)
            estimate = ({"placement": "cpu", "vram_mb": 0, "ram_mb": run_mb + 300} if device == "cpu"
                        else {"placement": "gpu", "vram_mb": run_mb + 600, "ram_mb": 300})
            options.append({"card": card, "variant": variant, "device": device, "latency_ms": latency, "placement": estimate,
                            "installed": variant["ref"] in installed, "rank": (card.get("rank") or {}).get("decision", 9)})
        return sorted(options, key=order)

    now, freed = ranked(hw), ranked(_all_freed(hw))
    merged, better = _merge(now, freed, hw, usable=lambda o: True, beats=lambda o, best: order(o) < order(best))

    def pick(rank: int, o: Dict[str, Any]) -> Dict[str, Any]:
        where = f"on the CPU ({threads} threads)" if o["device"] == "cpu" else "on the GPU"
        return _with_memory({
            "rank": rank, "score": None, "model": {k: o["card"].get(k) for k in _MODEL_FIELDS},
            "variant": o["variant"], "engine": o["variant"]["engine"], "context": CONTEXT["decision"], "installed": o["installed"],
            "estimate": o["placement"], "exact_estimate": False, "predicted_tps": None, "measured_tps": None, "measurement_source": None,
            "device": o["device"], "latency_ms": o["latency_ms"],
            "reason": f"About {o['latency_ms'] / 1000:.1f} s per question {where}." if o["latency_ms"] else f"Runs {where}.",
            "get_and_run": {"ref": o["variant"]["ref"], "engine": o["variant"]["engine"], "use_case": "decision",
                            "context": CONTEXT["decision"], "device": o["device"], "quantize": o["variant"].get("quantize")},
        }, o["short"])

    return {"use_case": "decision", "description": USE_CASES["decision"], "prefer": prefer, "hardware": hw,
            "picks": [pick(i, o) for i, o in enumerate(merged[:limit], 1)],
            "better_if_freed": pick(0, better) if better else None,
            "considered": len({o["card"]["id"] for o in [*now, *freed]})}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]

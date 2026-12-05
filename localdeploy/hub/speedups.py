"""Speed-ups: research-backed techniques that make local models faster or smaller, as switches per deployment.

Each technique records its evidence, the engines and builds that support it, what it changes (load time, prompt
speed, generation speed, memory) and whether it is exact (the same answers) or lossy (answers can change). A technique
is a set of the engine's existing settings, so nothing here changes how a configured deployment runs until a switch
is used or the tuner keeps one. "Auto" means measured: the tuner (tune.py) tries the available techniques on this
machine, keeps a change only when it wins, and for a lossy one only when the quality check does not drop.

Experimental techniques (new research, or builds where they are young) are listed with ``experimental`` and are
never tried by the tuner unless asked.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config

EVIDENCE = {
    "speculative": {"title": "Fast inference via speculative decoding (Leviathan et al., 2023)", "url": "https://arxiv.org/abs/2211.17192"},
    "mtp": {"title": "DeepSeek-V3 multi-token prediction", "url": "https://arxiv.org/abs/2412.19437"},
    "prompt_lookup": {"title": "Prompt lookup decoding", "url": "https://github.com/apoorvumang/prompt-lookup-decoding"},
    "eagle3": {"title": "EAGLE-3 (Li et al., 2025)", "url": "https://arxiv.org/abs/2503.01840"},
    "dflash": {"title": "DFlash: block diffusion drafting", "url": "https://nvidia.github.io/TensorRT-LLM/latest/features/speculative-decoding.html"},
    "kv_quant": {"title": "KIVI: 2-bit KV cache quantization", "url": "https://arxiv.org/abs/2402.02750"},
    "fp8_kv": {"title": "vLLM: FP8 KV cache remains the best default (TurboQuant study, 2026)", "url": "https://vllm.ai/blog/2026-05-11-turboquant"},
    "turboquant": {"title": "TurboQuant: online KV cache quantization (Google Research, 2026)", "url": "https://vllm.ai/blog/2026-05-11-turboquant"},
    "flash_attn": {"title": "FlashAttention-2 (Dao, 2023)", "url": "https://arxiv.org/abs/2307.08691"},
    "prefix_cache": {"title": "SGLang RadixAttention / vLLM automatic prefix caching", "url": "https://arxiv.org/abs/2312.07104"},
    "sleep": {"title": "vLLM sleep mode: wake 18-20x faster than a fresh load", "url": "https://vllm.ai/blog/sleep-mode"},
    "streamer": {"title": "Run:ai Model Streamer: up to 6x faster cold starts (Microsoft, 2026)",
                 "url": "https://devblogs.microsoft.com/azure-sdk/eliminate-llm-cold-starts-load-models-up-to-6x-faster-with-azure-blob-storage-and-runai-model-streamer/"},
    "direct_io": {"title": "llama.cpp --load-mode (direct I/O into GPU memory)", "url": "https://github.com/ggml-org/llama.cpp/tree/master/tools/server"},
    "batching": {"title": "Orca: continuous batching (Yu et al., 2022)", "url": "https://www.usenix.org/conference/osdi22/presentation/yu"},
}

# The fields of each technique:
#   id, title, what (one sentence for the UI), category, engines, exact, experimental, metric, lower_is_better,
#   evidence (EVIDENCE keys), on / off (the deployment settings), available(dep, info, build_help) -> None or why not.
Technique = Dict[str, Any]


def _spec(name: str) -> Callable[[Dict[str, Any], Optional[Dict[str, Any]], str], Optional[str]]:
    def check(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
        if dep.get("kind", "chat") != "chat":
            return "only for chat models"
        if build_help and not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", build_help):
            return f"this llama.cpp build has no {name}"
        return None
    return check


def _chat_only(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
    return None if dep.get("kind", "chat") == "chat" else "only for chat models"


def _mtp(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
    if not (info or {}).get("mtp_layers"):
        return "the model has no MTP heads"
    return _spec("draft-mtp")(dep, info, build_help)


def _draft(kind: str) -> Callable[[Dict[str, Any], Optional[Dict[str, Any]], str], Optional[str]]:
    def check(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
        problem = _spec(kind)(dep, info, build_help)
        if problem:
            return problem
        settings = dep.get("settings") or {}
        if kind == "draft-simple" and not (settings.get("draft_model") or find_draft(dep, info)):
            return "no smaller model of the same family is on this machine to draft with"
        if kind != "draft-simple" and not settings.get("draft_model"):
            label = {"draft-eagle3": "EAGLE-3", "draft-dflash": "DFlash"}.get(kind, kind)
            return f"needs a {label} draft trained for this model, set as settings.draft_model"
        return None
    return check


def _kv_type(name: str) -> Callable[[Dict[str, Any], Optional[Dict[str, Any]], str], Optional[str]]:
    def check(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
        if build_help and not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", build_help):
            return f"this llama.cpp build has no {name} KV cache"
        return None
    return check


def _turboquant(dep: Dict[str, Any], info: Optional[Dict[str, Any]], build_help: str) -> Optional[str]:
    return None if turboquant_type(build_help) else "this llama.cpp build has no TurboQuant KV cache type"


def turboquant_type(build_help: str) -> Optional[str]:
    """The KV cache type name a build uses for TurboQuant (community builds name it tq3_0, tq4_0 or turbo*)."""
    match = re.search(r"allowed values:[^\n]*?\b(tq\d_\d|turbo\w*)\b", build_help or "")
    return match.group(1) if match else None


TECHNIQUES: List[Technique] = [
    # --- llama.cpp -----------------------------------------------------------------------------------------------------
    {"id": "mtp", "title": "Multi-token prediction drafting", "category": "speculation", "engines": ("llamacpp",),
     "what": "The model's own MTP heads draft several tokens, which it then checks in one step: same answers, faster.",
     "exact": True, "metric": "decode_tps", "evidence": ["mtp", "speculative"],
     "on": {"spec": "draft-mtp"}, "off": {"spec": None}, "available": _mtp},
    {"id": "ngram", "title": "N-gram self-speculation", "category": "speculation", "engines": ("llamacpp",),
     "what": "Drafts tokens from text already in the conversation; a big win when answers repeat the input (code edits).",
     "exact": True, "metric": "decode_tps", "evidence": ["prompt_lookup", "speculative"],
     "on": {"spec": "ngram-simple"}, "off": {"spec": None}, "available": _spec("ngram-simple")},
    {"id": "ngram_cache", "title": "N-gram cache speculation", "category": "speculation", "engines": ("llamacpp",),
     "what": "Like n-gram self-speculation, with a cache of n-grams kept across requests.",
     "exact": True, "metric": "decode_tps", "evidence": ["prompt_lookup"], "experimental": True,
     "on": {"spec": "ngram-cache"}, "off": {"spec": None}, "available": _spec("ngram-cache")},
    {"id": "draft", "title": "Draft model speculation", "category": "speculation", "engines": ("llamacpp",),
     "what": "A small model of the same family drafts tokens and the big one checks them: same answers, often 1.5-2x faster.",
     "exact": True, "metric": "decode_tps", "evidence": ["speculative"],
     "on": {"spec": "draft-simple"}, "off": {"spec": None}, "available": _draft("draft-simple"), "needs_draft": True},
    {"id": "eagle3", "title": "EAGLE-3 drafting", "category": "speculation", "engines": ("llamacpp",),
     "what": "A small head trained on the model's hidden states drafts tokens; needs an EAGLE-3 draft made for this model.",
     "exact": True, "metric": "decode_tps", "evidence": ["eagle3"], "experimental": True,
     "on": {"spec": "draft-eagle3"}, "off": {"spec": None}, "available": _draft("draft-eagle3")},
    {"id": "dflash", "title": "DFlash drafting", "category": "speculation", "engines": ("llamacpp",),
     "what": "A block-diffusion drafter proposes many tokens at once; needs a DFlash draft trained for this model.",
     "exact": True, "metric": "decode_tps", "evidence": ["dflash"], "experimental": True,
     "on": {"spec": "draft-dflash"}, "off": {"spec": None}, "available": _draft("draft-dflash")},
    {"id": "kv_q8", "title": "8-bit KV cache", "category": "kv_cache", "engines": ("llamacpp",),
     "what": "Stores attention keys and values in 8 bits: about half the context memory, with a very small quality cost.",
     "exact": False, "metric": "decode_tps", "evidence": ["kv_quant"],
     "on": {"kv": "q8_0"}, "off": {"kv": "f16"}, "available": _chat_only},
    {"id": "kv_q4", "title": "4-bit KV cache", "category": "kv_cache", "engines": ("llamacpp",),
     "what": "A quarter of the context memory, for long contexts that do not fit otherwise; kept only if quality holds.",
     "exact": False, "metric": "decode_tps", "evidence": ["kv_quant"],
     "on": {"kv": "q4_0"}, "off": {"kv": "q8_0"}, "available": _kv_type("q4_0")},
    {"id": "kv_fp8", "title": "FP8 KV cache", "category": "kv_cache", "engines": ("llamacpp",),
     "what": "8-bit floating point keys and values (llama.cpp's f8_e4m3); the format vLLM found best for KV quantization.",
     "exact": False, "metric": "decode_tps", "evidence": ["fp8_kv"], "experimental": True,
     "on": {"kv": "f8_e4m3"}, "off": {"kv": "q8_0"}, "available": _kv_type("f8_e4m3")},
    {"id": "kv_turboquant", "title": "TurboQuant KV cache", "category": "kv_cache", "engines": ("llamacpp",),
     "what": "About 3-4 bits per value with rotations that keep accuracy; for builds that include it.",
     "exact": False, "metric": "decode_tps", "evidence": ["turboquant"], "experimental": True,
     "on": {"kv": "turboquant"}, "off": {"kv": "q8_0"}, "available": _turboquant},
    {"id": "flash_attn", "title": "Flash attention", "category": "attention", "engines": ("llamacpp",),
     "what": "Computes attention without materializing the full attention matrix: faster and needed for a quantized KV cache.",
     "exact": True, "metric": "decode_tps", "evidence": ["flash_attn"],
     "on": {"flash_attn": "on"}, "off": {"flash_attn": "off"}, "available": _chat_only},
    {"id": "prompt_cache", "title": "Prompt cache reuse", "category": "prefix_cache", "engines": ("llamacpp",),
     "what": "Keeps the processed prompt between requests and across restarts, so an agent's long system prompt is read once.",
     "exact": True, "metric": "agent_prefill_s", "lower_is_better": True, "evidence": ["prefix_cache"],
     "on": {"cache_reuse": 256, "slot_persist": True}, "off": {"cache_reuse": 0, "slot_persist": False}, "available": _chat_only},
    {"id": "direct_io", "title": "Direct I/O loading", "category": "loading", "engines": ("llamacpp",),
     "what": "Reads the model file straight into GPU memory instead of memory-mapping it: faster loads, less RAM held.",
     "exact": True, "metric": "load_seconds", "lower_is_better": True, "evidence": ["direct_io"],
     "on": {"load_mode": "dio"}, "off": {"load_mode": None}, "available": _kv_type("--load-mode")},
    {"id": "parallel", "title": "Two parallel slots", "category": "batching", "engines": ("llamacpp",),
     "what": "Two clients are answered at once instead of in turn (each gets half the context).",
     "exact": True, "metric": "decode_tps", "evidence": ["batching"],
     "on": {"parallel": 2}, "off": {"parallel": 1}, "available": _chat_only, "tune": False},
    # --- vLLM --------------------------------------------------------------------------------------------------------------
    {"id": "vllm_prefix", "title": "Automatic prefix caching", "category": "prefix_cache", "engines": ("vllm",),
     "what": "Reuses the attention cache of shared prompt prefixes across requests.",
     "exact": True, "metric": "agent_prefill_s", "lower_is_better": True, "evidence": ["prefix_cache"],
     "on": {"prefix_caching": True}, "off": {"prefix_caching": False}, "available": _chat_only},
    {"id": "vllm_fp8_kv", "title": "FP8 KV cache", "category": "kv_cache", "engines": ("vllm",),
     "what": "Halves the context memory; vLLM's 2026 study found it the best default for KV quantization.",
     "exact": False, "metric": "decode_tps", "evidence": ["fp8_kv"],
     "on": {"kv": "fp8"}, "off": {"kv": "auto"}, "available": _chat_only},
    {"id": "vllm_ngram", "title": "N-gram speculation", "category": "speculation", "engines": ("vllm",),
     "what": "vLLM drafts tokens from the prompt (prompt lookup), checked by the model: same answers, faster on edits.",
     "exact": True, "metric": "decode_tps", "evidence": ["prompt_lookup"],
     "on": {"speculative": {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}}, "off": {"speculative": None},
     "available": _chat_only},
    {"id": "vllm_sleep", "title": "Sleep mode", "category": "switching", "engines": ("vllm",),
     "what": "An idle model sleeps instead of stopping: its GPU memory is freed and it wakes in about a second.",
     "exact": True, "metric": "load_seconds", "lower_is_better": True, "evidence": ["sleep"],
     "on": {"sleep_mode": True}, "off": {"sleep_mode": False}, "available": lambda d, i, h: None, "tune": False},
    {"id": "vllm_streamer", "title": "Run:ai Model Streamer", "category": "loading", "engines": ("vllm",),
     "what": "Streams safetensors into GPU memory with many readers at once; needs the runai streamer package in vLLM's environment.",
     "exact": True, "metric": "load_seconds", "lower_is_better": True, "evidence": ["streamer"], "experimental": True,
     "on": {"load_format": "runai_streamer"}, "off": {"load_format": None}, "available": lambda d, i, h: None},
]

BY_ID = {t["id"]: t for t in TECHNIQUES}
LOSSY_TOLERANCE = 0.05  # a lossy change is dropped when the quality check loses more than this (0-1 scale)


# --- draft models -------------------------------------------------------------------------------------------------------

def _family(arch: str) -> str:
    """qwen3moe and qwen3 share a tokenizer family; so do llama and llama4 variants."""
    return re.sub(r"(moe|vl|next|_.*)$", "", str(arch or "").lower())


def find_draft(dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Optional[str]:
    """A GGUF on this machine that can draft for ``dep``: same tokenizer (vocabulary size and family), at most an
    eighth of its size and no more than 4B parameters. The smallest such model drafts fastest."""
    if not info or not info.get("vocab_size") or not info.get("params_b"):
        return None
    from . import gguf, library

    best = None
    try:
        items = library.items()
    except Exception:  # noqa: BLE001 - no draft is better than a failed start
        return None
    for item in items:
        if item.get("format") not in ("gguf", "ollama") or not item.get("path"):
            continue
        brief = item.get("info") or {}
        params = brief.get("params_b") or 0
        if not params or params > min(4.0, info["params_b"] / 8) or _family(brief.get("arch")) != _family(info.get("arch")):
            continue
        path = Path(item["files"][0]) if item.get("files") else Path(item["path"])
        try:
            full = gguf.read_cached(path)
        except Exception:  # noqa: BLE001
            continue
        if not full or full.get("vocab_size") != info.get("vocab_size"):
            continue
        if best is None or params < best[0]:
            best = (params, str(path))
    return best[1] if best else None


# --- what is on --------------------------------------------------------------------------------------------------------

def _effective(dep: Dict[str, Any], engine: Any, info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {**engine.default_settings(dep, info), **(dep.get("settings") or {}), **(dep.get("tuned") or {})}


def _matches(effective: Dict[str, Any], values: Dict[str, Any]) -> bool:
    return all(effective.get(k) == v for k, v in values.items())


def _source(dep: Dict[str, Any], keys: List[str]) -> str:
    if any(k in (dep.get("tuned") or {}) for k in keys):
        return "tuned"
    if any(k in (dep.get("settings") or {}) for k in keys):
        return "set"
    return "default"


def _build_help(engine: Any, dep: Dict[str, Any]) -> str:
    if getattr(engine, "name", "") != "llamacpp":
        return ""
    try:
        from .engines.llamacpp import find_server, server_help

        exe = find_server((dep.get("settings") or {}).get("binary"))
        return server_help(exe) if exe else ""
    except Exception:  # noqa: BLE001
        return ""


def list_for(dep_id: str) -> Dict[str, Any]:
    """Every technique for one deployment: available or why not, on or off, where that came from, the last measured gain."""
    from . import state
    from .engines import get as get_engine

    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    info = engine.model_info(dep)
    effective = _effective(dep, engine, info)
    build_help = _build_help(engine, dep)
    out = []
    for t in TECHNIQUES:
        if dep["engine"] not in t["engines"]:
            continue
        why_not = t["available"](dep, info, build_help)
        on_values = dict(t["on"])
        if t["id"] == "kv_turboquant" and turboquant_type(build_help):
            on_values["kv"] = turboquant_type(build_help)
        measured = state.latest(dep_id, f"speedup:{t['id']}")
        out.append({
            "id": t["id"], "title": t["title"], "what": t["what"], "category": t["category"], "exact": t["exact"],
            "experimental": bool(t.get("experimental")), "metric": t["metric"],
            "evidence": [EVIDENCE[e] for e in t["evidence"]], "available": why_not is None, "why_not": why_not,
            "on": _matches(effective, on_values), "source": _source(dep, list(t["on"])),
            "measured": {"gain": measured["value"], "at": measured["at"], **(measured.get("extra") or {})} if measured else None,
        })
    return {"deployment": dep_id, "engine": dep["engine"], "techniques": out}


def set_technique(dep_id: str, technique_id: str, on: bool) -> Dict[str, Any]:
    """Turn a technique on or off for a deployment: its settings are written to the deployment and removed from the
    tuner's choices, so the user's switch wins. The deployment restarts with it on its next start."""
    from .engines import get as get_engine

    technique = BY_ID.get(technique_id)
    if not technique:
        raise ValueError(f"Unknown speed-up '{technique_id}'.")
    dep = config.get_deployment(dep_id)
    if dep["engine"] not in technique["engines"]:
        raise ValueError(f"{technique['title']} does not apply to {dep['engine']}.")
    engine = get_engine(dep["engine"])
    info = engine.model_info(dep)
    build_help = _build_help(engine, dep)
    values = dict(technique["on"] if on else technique["off"])
    if on:
        why_not = technique["available"](dep, info, build_help)
        if why_not:
            raise ValueError(f"{technique['title']} is not available here: {why_not}.")
        if technique_id == "kv_turboquant":
            values["kv"] = turboquant_type(build_help)
        if technique.get("needs_draft") and not (dep.get("settings") or {}).get("draft_model"):
            values["draft_model"] = find_draft(dep, info)

    def mutate(hub: Dict[str, Any], _cfg: Dict[str, Any]) -> None:
        raw = hub["deployments"][dep_id]
        settings = dict(raw.get("settings") or {})
        settings.update(values)
        raw["settings"] = settings
        tuned = {k: v for k, v in (raw.get("tuned") or {}).items() if k not in values}
        if tuned:
            raw["tuned"] = tuned
        else:
            raw.pop("tuned", None)

    if dep_id not in (config.hub_section().get("deployments") or {}):
        raise ValueError("Only hub deployments have speed-up switches (profiles keep their own settings).")
    config.save_hub(mutate, reason=f"{dep_id}: {technique['title']} {'on' if on else 'off'}")
    return list_for(dep_id)


def candidates(dep: Dict[str, Any], info: Optional[Dict[str, Any]], engine: Any, experimental: bool = False) -> List[Dict[str, Any]]:
    """What the tuner tries: every available technique that is off now (and, for MTP drafting, turning it off), with
    the metric it should improve. Lossy techniques are marked for the quality gate."""
    effective = _effective(dep, engine, info)
    build_help = _build_help(engine, dep)
    out = []
    for t in TECHNIQUES:
        if dep["engine"] not in t["engines"] or t.get("tune") is False:
            continue
        if t.get("experimental") and not experimental:
            continue
        if t["available"](dep, info, build_help):
            continue
        on_values = dict(t["on"])
        if t["id"] == "kv_turboquant":
            on_values["kv"] = turboquant_type(build_help)
        if t.get("needs_draft"):
            draft = (dep.get("settings") or {}).get("draft_model") or find_draft(dep, info)
            if not draft:
                continue
            on_values["draft_model"] = draft
        currently_on = _matches(effective, {k: v for k, v in on_values.items() if k != "draft_model"})
        if currently_on:
            if t["id"] == "mtp":  # on by default: also measure without it, in case drafting costs more than it gains
                out.append({"id": t["id"], "name": f"no {t['title'].lower()}", "settings": dict(t["off"]), "metric": t["metric"],
                            "lossy": False, "lower_is_better": False})
            continue
        out.append({"id": t["id"], "name": t["title"], "settings": on_values, "metric": t["metric"],
                    "lossy": not t["exact"], "lower_is_better": bool(t.get("lower_is_better"))})
    return out

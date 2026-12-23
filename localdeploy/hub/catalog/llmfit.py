"""llmfit's model database (github.com/AlexsJones/llmfit, MIT): sizing and popularity data for thousands of
Hugging Face models. Downloaded once a week and filtered to models worth recommending: real language, vision,
embedding or rerank models with a runnable format and some use."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import requests

from ... import internet
from . import CatalogError, cache_dir, card, use_cases_for

URL = "https://raw.githubusercontent.com/AlexsJones/llmfit/main/llmfit-core/data/hf_models.json"
_PIPELINES = {"text-generation", "image-text-to-text", "feature-extraction", "sentence-similarity", "text-ranking"}
_INDEX: Dict[str, Any] = {"at": 0.0, "items": None}
WEEK = 7 * 24 * 3600


def _load() -> List[Dict[str, Any]]:
    import time

    from ...utils import offline_mode

    if _INDEX["items"] is not None and time.time() - _INDEX["at"] < 3600:
        return _INDEX["items"]
    path = cache_dir() / "llmfit-hf_models.json"
    fresh = path.exists() and time.time() - path.stat().st_mtime < WEEK
    if not fresh and not offline_mode():
        try:
            resp = internet.get(URL, timeout=120)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        except requests.RequestException:
            pass  # use the older copy when there is one
    if not path.exists():
        raise CatalogError("llmfit's model list is not downloaded yet (needs one online fetch, about 20 MB).")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = [m for m in raw if _useful(m)]
    _INDEX.update({"at": time.time(), "items": items})
    return items


def _useful(m: Dict[str, Any]) -> bool:
    if m.get("pipeline_tag") not in _PIPELINES or m.get("_audio_backends"):
        return False
    params = float(m.get("parameters_raw") or 0)
    if params < 1e8:  # adapters, draft heads and test uploads
        return False
    if (m.get("hf_downloads") or 0) < 500 and (m.get("hf_likes") or 0) < 20:
        return False
    return bool(m.get("gguf_sources")) or m.get("format") in ("gguf", "safetensors")


def _to_card(m: Dict[str, Any]) -> Dict[str, Any]:
    params = round(float(m.get("parameters_raw") or 0) / 1e9, 2) or None
    active = round(float(m["active_parameters"]) / 1e9, 2) if m.get("active_parameters") else None
    caps = list(m.get("capabilities") or [])
    text = f"{m['name']} {m.get('use_case', '')} {m.get('pipeline_tag', '')}"
    if m.get("pipeline_tag") in ("feature-extraction", "sentence-similarity"):
        text += " embed"
    if m.get("pipeline_tag") == "text-ranking":
        text += " rerank"
    sources = [s["repo"] for s in m.get("gguf_sources") or []]
    formats = (["gguf"] if sources or m.get("format") == "gguf" else []) + (["safetensors"] if m.get("format") == "safetensors" else [])
    return card("llmfit", m["name"], m["name"], description=m.get("use_case") or "", params_b=params, active_params_b=active,
                context=m.get("context_length"), capabilities=caps, use_cases=use_cases_for(caps, text, active or params),
                license=m.get("license"), downloads=m.get("hf_downloads") or 0, likes=m.get("hf_likes") or 0,
                updated=m.get("release_date"), formats=formats or ["safetensors"],
                engines=(["llamacpp", "ollama"] if sources else []) + (["vllm"] if m.get("format") == "safetensors" else []),
                url=f"https://huggingface.co/{m['name']}", gguf_repos=sources, family=m.get("architecture"),
                arch={k: m.get(k) for k in ("num_hidden_layers", "num_key_value_heads", "head_dim", "hidden_size", "vocab_size", "is_moe", "num_experts", "active_experts")})


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    q = query.lower().split()
    items = [m for m in _load() if all(word in m["name"].lower() for word in q)]
    items.sort(key=lambda m: -(m.get("hf_downloads") or 0))
    return [_to_card(m) for m in items[:limit]]


def candidates(use_case: str, since: str = "2025-06-01", limit: int = 200) -> List[Dict[str, Any]]:
    """Recent, used models for a use case: the recommender's wide net."""
    out = []
    for m in _load():
        if (m.get("release_date") or "") < since:
            continue
        c = _to_card(m)
        if use_case in c["use_cases"]:
            out.append(c)
    out.sort(key=lambda c: -(c["downloads"] + 50 * c["likes"]))
    return out[:limit]


def detail(key: str) -> Dict[str, Any]:
    found: Optional[Dict[str, Any]] = next((m for m in _load() if m["name"] == key), None)
    if not found:
        raise CatalogError(f"'{key}' is not in llmfit's model list.")
    return _to_card(found)

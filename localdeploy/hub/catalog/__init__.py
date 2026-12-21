"""Discover: model catalogs as plug-ins, like the engines.

Every source returns the same model card shape:

    {"id": "<source>:<key>", "source": ..., "key": ..., "name": ..., "description": ...,
     "family": ..., "params_b": ..., "active_params_b": ..., "context": ..., "capabilities": [...],
     "use_cases": [...], "license": ..., "gated": bool, "downloads": int, "likes": int, "updated": "YYYY-MM-DD",
     "formats": ["gguf" | "ollama" | "strata" | "safetensors"], "engines": [...], "variants": [...],
     "url": ...}

A variant is one thing you can download and run: {"ref", "engine", "quant", "size_bytes", "files"?, "context"?}.
``ref`` is what get-and-run uses: an Ollama tag, ``hf:<repo>/<file>``, ``strata:<family>/<model>`` or an HF repo id
for vLLM/Afterimage.

Network results are cached on disk (``<data dir>/catalog-cache``). OFFLINE=true serves only the cache and the files
bundled with LocalDeploy.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ...utils import offline_mode
from .. import paths

USE_CASES = {
    "coding": "Coding agent: strong tool calling and long context",
    "chat": "General chat and writing",
    "vision": "Reads images and screenshots",
    "long": "Long documents (128K+ context)",
    "embed": "Embeddings for search and RAG",
    "rerank": "Reranking search results",
    "fast": "Small and quick, for helper tasks",
    "decision": "Decision models: typed answers with probabilities, for routing and checks",
}


class CatalogError(RuntimeError):
    pass


def cache_dir() -> Path:
    path = paths.data_dir() / "catalog-cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cached(key: str, ttl_seconds: float, fetch: Callable[[], Any], *, version: int = 1) -> Any:
    """Return a fresh cached value, fetch a new one, or fall back to a stale copy when offline or the fetch fails."""
    name = hashlib.sha1(key.encode()).hexdigest()[:20] + ".json"
    path = cache_dir() / name
    stale: Optional[Any] = None
    if path.exists():
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if entry.get("version", 1) == version and time.time() - entry["at"] < ttl_seconds:
                return entry["value"]
            stale = entry["value"]
        except (ValueError, KeyError, OSError):
            stale = None
    if offline_mode():
        if stale is not None:
            return stale
        raise CatalogError("OFFLINE=true and this catalog has not been cached yet.")
    try:
        value = fetch()
    except Exception as exc:  # noqa: BLE001 - a stale answer beats no answer
        if stale is not None:
            return stale
        raise CatalogError(f"Could not reach the catalog: {exc}") from exc
    path.write_text(json.dumps({"at": time.time(), "key": key, "version": version, "value": value}), encoding="utf-8")
    return value


def card(source: str, key: str, name: str, **fields: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "id": f"{source}:{key}", "source": source, "key": key, "name": name, "description": "", "family": None,
        "params_b": None, "active_params_b": None, "context": None, "capabilities": [], "use_cases": [], "license": None,
        "gated": False, "downloads": 0, "likes": 0, "updated": None, "formats": [], "engines": [], "variants": [], "url": None,
    }
    out.update({k: v for k, v in fields.items() if v is not None})
    return out


def use_cases_for(capabilities: List[str], text: str, params_b: Optional[float]) -> List[str]:
    """A generic mapping from what a model can do (and its size) to the use cases it suits."""
    text = text.lower()
    caps = {c.lower() for c in capabilities}
    out: List[str] = []
    if "rerank" in text:
        return ["rerank"]
    if "embed" in text or "embedding" in caps:
        return ["embed"]
    if "tools" in caps or "tool_use" in caps or "coder" in text or "code" in text:
        out.append("coding")
    if "vision" in caps or "-vl" in text or "vl-" in text:
        out.append("vision")
    out.append("chat")
    if params_b is not None and params_b <= 10:
        out.append("fast")
    return out


def sources() -> Dict[str, Any]:
    from . import curated, huggingface, llmfit, lmstudio, modelscope, ollama_library, strata_catalog

    return {"curated": curated, "ollama": ollama_library, "huggingface": huggingface, "lmstudio": lmstudio,
            "modelscope": modelscope, "strata": strata_catalog, "llmfit": llmfit}


def search(query: str = "", source: Optional[str] = None, use_case: Optional[str] = None, fmt: Optional[str] = None,
           limit: int = 30) -> Dict[str, Any]:
    """Search every source (or one). Sources that fail report an error instead of hiding the others."""
    results: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}
    for name, module in sources().items():
        if source and name != source:
            continue
        try:
            if use_case and use_case in getattr(module, "USE_CASE_SEARCH", ()):
                results.extend(module.search(query, limit=limit, use_case=use_case))  # e.g. Hugging Face's decision-model tag
            else:
                results.extend(module.search(query, limit=limit))
        except Exception as exc:  # noqa: BLE001
            errors[name] = str(exc)
    if use_case:
        results = [r for r in results if use_case in (r.get("use_cases") or [])]
    if fmt:
        results = [r for r in results if fmt in (r.get("formats") or [])]
    # Models named like the query first, in source order: a curated model that only mentions "llama.cpp" in its
    # description came before every Llama for "llama".
    words = query.lower().split()
    if words:
        results.sort(key=lambda r: not all(w in f"{r.get('name', '')} {r.get('key', '')}".lower() for w in words))
    return {"results": results, "errors": errors, "sources": list(sources())}


def detail(source: str, key: str) -> Dict[str, Any]:
    mods = sources()
    if source not in mods:
        raise CatalogError(f"Unknown catalog source '{source}'.")
    return mods[source].detail(key)

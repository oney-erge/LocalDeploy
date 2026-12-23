"""Hugging Face: GGUF repos (llama.cpp, or Ollama through ``hf.co/...``) and safetensors repos (vLLM, Afterimage).
Uses the public Hub API; gated repos need the user's token in HF_TOKEN."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional


from ... import internet
from .. import gguf
from . import cached, card, use_cases_for

HF = "https://huggingface.co"
_PIPELINES = {"text-generation", "image-text-to-text", "feature-extraction", "sentence-similarity", "text-ranking", "text-classification"}
# Decision models (d3 and the GGUF conversions of it) carry this Hub tag; vLLM recognizes the full checkpoints by their
# decision_config.json. Their pipeline tag says nothing useful (zero-shot-classification, image-text-to-text).
DECISION_TAG = "decision-model"
USE_CASE_SEARCH = ("decision",)  # use cases this source searches for itself instead of filtering a general search


def _headers() -> Dict[str, str]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _api(path: str, **params: Any) -> Any:
    resp = internet.get(f"{HF}/api/{path}", params=params, headers=_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()


def _params_from_name(name: str) -> float:
    match = re.search(r"(?i)(\d+(?:\.\d+)?)[bm](?![a-z])", name.split("/")[-1])
    if not match:
        return 0.0
    value = float(match.group(1))
    return value / 1000 if match.group(0)[-1].lower() == "m" else value


def is_decision(model: Dict[str, Any]) -> bool:
    tags = {t.lower() for t in model.get("tags") or []}
    files = {str(s.get("rfilename") or "") for s in model.get("siblings") or []}
    return DECISION_TAG in tags or "system-one" in tags or "decision_config.json" in files


def _to_card(model: Dict[str, Any]) -> Dict[str, Any]:
    repo = model["id"]
    tags = [t.lower() for t in model.get("tags") or []]
    is_gguf = "gguf" in tags or repo.lower().endswith("-gguf")
    pipeline = model.get("pipeline_tag") or ""
    caps = (["vision"] if pipeline == "image-text-to-text" or "vision" in tags else []) + (["tools"] if "tool-use" in tags or "function-calling" in tags else [])
    params = _params_from_name(repo) or None
    kind_text = f"{repo} {pipeline}"
    if pipeline in ("feature-extraction", "sentence-similarity"):
        kind_text += " embed"
    if pipeline == "text-ranking":
        kind_text += " rerank"
    lic = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    use_cases = ["decision"] if is_decision(model) else use_cases_for(caps, kind_text, params)
    return card("huggingface", repo, repo, params_b=params, capabilities=caps,
                use_cases=use_cases, license=lic, gated=bool(model.get("gated")),
                downloads=model.get("downloads") or 0, likes=model.get("likes") or 0,
                updated=(model.get("lastModified") or model.get("createdAt") or "")[:10] or None,
                formats=["gguf"] if is_gguf else ["safetensors"], engines=["llamacpp", "ollama"] if is_gguf else ["vllm", "afterimage"],
                url=f"{HF}/{repo}")


def search(query: str = "", limit: int = 30, use_case: Optional[str] = None) -> List[Dict[str, Any]]:
    """Trending or matching repos; with ``use_case`` decision, only repos tagged as decision models."""
    decision = use_case == "decision"

    def fetch() -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit, "full": "false", "sort": "trendingScore" if not query and not decision else "downloads",
                                  "direction": -1}
        if query:
            params["search"] = query
        if decision:
            params["filter"] = DECISION_TAG
        found = _api("models", **params)
        return [m for m in found if decision or is_decision(m) or (m.get("pipeline_tag") or "text-generation") in _PIPELINES]

    return [_to_card(m) for m in cached(f"hf-search:{query}:{limit}:{'decision' if decision else ''}", 3600, fetch)]


def detail(repo: str) -> Dict[str, Any]:
    info = cached(f"hf-model:{repo}", 6 * 3600, lambda: _api(f"models/{repo}"))
    base = _to_card(info)
    if "gguf" in base["formats"]:
        from ..browse import repo_files

        listing = cached(f"hf-files:{repo}", 6 * 3600, lambda: repo_files(repo))
        base["variants"] = [{"ref": f"hf:{repo}/{q['files'][0]['path']}", "engine": "llamacpp", "quant": q.get("quant") or q["name"],
                             "size_bytes": q["size"], "files": q["files"], "fit": q.get("fit")} for q in listing["quants"]]
        base["projectors"] = listing.get("projectors") or []
    else:
        siblings = cached(f"hf-tree:{repo}", 6 * 3600, lambda: _api(f"models/{repo}/tree/main", recursive="true"))
        size = sum(int((f.get("lfs") or {}).get("size") or f.get("size") or 0) for f in siblings if f.get("path", "").endswith(".safetensors"))
        base["variants"] = [{"ref": repo, "engine": "vllm", "quant": "BF16", "size_bytes": size or None}]
        if "decision" not in base["use_cases"]:  # vLLM serves decision checkpoints (/v1/systemone); Afterimage does not
            base["variants"].append({"ref": repo, "engine": "afterimage", "quant": "BF16 (exact)", "size_bytes": size or None})
    config = (info.get("config") or {})
    base["family"] = config.get("model_type") or base.get("family")
    return base


def header(repo: str, path: str) -> Dict[str, Any]:
    """Exact GGUF summary of a remote file (only the header is read)."""
    return gguf.read_remote(f"{HF}/{repo}/resolve/main/{path}", headers=_headers())

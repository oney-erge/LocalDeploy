"""LM Studio's picks: the GGUF builds its team publishes in the ``lmstudio-community`` Hugging Face organization.

LM Studio's older JSON catalog (github.com/lmstudio-ai/model-catalog) stopped changing in 2024; the organization is
where its current picks appear, quantized and tested for LM Studio, which runs them on llama.cpp. So a model listed
here is one someone has already packaged for local use, which makes it a useful "recommended" signal. Only the GGUF
repositories are listed (the organization's MLX builds run on Apple silicon only).
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import cached, huggingface

ORG = "lmstudio-community"


def _to_card(model: Dict[str, Any]) -> Dict[str, Any]:
    base = huggingface._to_card(model)
    name = model["id"].split("/", 1)[-1]
    base.update({"id": f"lmstudio:{model['id']}", "source": "lmstudio", "key": model["id"],
                 "name": name.removesuffix("-GGUF"), "description": "Packaged for local use by LM Studio's team."})
    return base


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    def fetch() -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"author": ORG, "filter": "gguf", "limit": limit, "full": "false",
                                  "sort": "downloads", "direction": -1}
        if query:
            params["search"] = query
        found = huggingface._api("models", **params)
        return [m for m in found if (m.get("pipeline_tag") or "text-generation") in huggingface._PIPELINES]

    return [_to_card(m) for m in cached(f"lmstudio-search:{query}:{limit}", 6 * 3600, fetch)]


def detail(repo: str) -> Dict[str, Any]:
    if not repo.startswith(f"{ORG}/"):
        repo = f"{ORG}/{repo}"
    out = huggingface.detail(repo)
    out.update({"id": f"lmstudio:{repo}", "source": "lmstudio", "key": repo,
                "description": "Packaged for local use by LM Studio's team."})
    return out

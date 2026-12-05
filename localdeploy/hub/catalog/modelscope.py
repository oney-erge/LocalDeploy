"""ModelScope (modelscope.cn): GGUF repositories, pulled through Ollama (`ollama pull modelscope.cn/<repo>:<file>.gguf`).

The search is the registry's (control/registry.py), shared with the older /registry/search-models route; this
module only turns its rows into catalog cards, so Discover lists ModelScope next to the other sources. OFFLINE=true
answers with nothing, as the registry search does.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from . import CatalogError, card, use_cases_for


def _rows(query: str, limit: int) -> List[Dict[str, Any]]:
    from ...control import registry

    rows, error = registry._modelscope_rows(query, limit)  # noqa: SLF001 - one search for both routes
    if error and error != "offline":
        raise CatalogError(error)
    return rows


def _to_card(row: Dict[str, Any]) -> Dict[str, Any]:
    # A split model is pulled by its first part; the other parts are not models of their own.
    later_part = re.compile(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", re.I)
    variants = [{"ref": v.get("pull_name"), "engine": "ollama", "quant": v.get("quant") or v.get("label"),
                 "size_bytes": v.get("download_bytes")} for v in row.get("variants") or []
                if v.get("pull_name") and not later_part.search(v["pull_name"])]
    params = next((v.get("params_b") for v in row.get("variants") or [] if v.get("params_b")), None)
    caps = [c for c in row.get("capabilities") or [] if c in ("vision", "tools", "thinking", "embedding")]
    return card("modelscope", row["name"], row["name"], description=row.get("description") or "", params_b=params,
                capabilities=caps, use_cases=use_cases_for(caps, row["name"], params), formats=["gguf"], engines=["ollama"],
                variants=variants, url=f"https://modelscope.cn/models/{row['name']}")


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    return [_to_card(r) for r in _rows(query, limit)]


def detail(key: str) -> Dict[str, Any]:
    for row in _rows(key, 10):
        if row["name"] == key:
            return _to_card(row)
    raise CatalogError(f"ModelScope repository '{key}' was not found.")

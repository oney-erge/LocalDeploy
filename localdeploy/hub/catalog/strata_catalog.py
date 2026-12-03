"""Strata's catalog (localdeploy/strata/catalog.json plus the user's local additions)."""
from __future__ import annotations

from typing import Any, Dict, List

from ...strata import catalog as strata
from . import CatalogError, card


def _to_card(entry: Dict[str, Any]) -> Dict[str, Any]:
    caps = [c for c, on in (("vision", entry.get("vision")), ("tools", entry.get("tools")), ("thinking", entry.get("reasoning"))) if on]
    weights = entry.get("download_gb")
    return card("strata", entry["id"], entry.get("title") or entry["id"], description=entry.get("quality") or entry.get("notes") or "",
                capabilities=caps, use_cases=["coding", "long", "chat"] + (["vision"] if entry.get("vision") else []),
                context=entry.get("max_context"), formats=["strata"], engines=["strata"],
                url=f"https://huggingface.co/{entry['hf_repo']}" if entry.get("hf_repo") else None,
                variants=[{"ref": f"strata:{entry['id']}", "engine": "strata", "quant": entry.get("model"),
                           "size_bytes": int(weights * 1e9) if weights else None, "context": entry.get("default_context")}],
                strata=entry)


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    q = query.lower()
    out = []
    for entry in strata.entries():
        text = f"{entry.get('id')} {entry.get('title')} {entry.get('provider')}".lower()
        if not q or all(word in text for word in q.split()):
            out.append(_to_card(entry))
    return out[:limit]


def detail(key: str) -> Dict[str, Any]:
    entry = strata.find(entry_id=key)
    if not entry:
        raise CatalogError(f"No Strata catalog entry '{key}'.")
    return _to_card(entry)

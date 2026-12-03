"""LocalDeploy's hand-picked models (curated.json): a few strong choices per use case, with results measured here."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from . import CatalogError, card

FILE = Path(__file__).with_name("curated.json")


def entries() -> List[Dict[str, Any]]:
    return json.loads(FILE.read_text(encoding="utf-8"))["models"]


def _to_card(m: Dict[str, Any]) -> Dict[str, Any]:
    variants = [{**v, "size_bytes": int(v["size_gb"] * 1e9) if v.get("size_gb") else None} for v in m["variants"]]
    engines = sorted({v["engine"] for v in variants})
    formats = sorted({"strata" if v["engine"] == "strata" else "ollama" if v["engine"] == "ollama" else "gguf" for v in variants})
    return card("curated", m["id"], m["name"], description=m.get("description", ""), params_b=m.get("params_b"),
                active_params_b=m.get("active_params_b"), context=m.get("context"), capabilities=m.get("capabilities") or [],
                use_cases=sorted(m["use_cases"], key=lambda u: m["use_cases"][u]), license=m.get("license"),
                formats=formats, engines=engines, variants=variants, rank=m["use_cases"], needs=m.get("needs") or {},
                measured=m.get("measured") or {}, measured_tps=m.get("measured_tps") or {})


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    q = query.lower().split()
    out = [_to_card(m) for m in entries() if all(w in f"{m['id']} {m['name']} {m.get('description', '')}".lower() for w in q)]
    return out[:limit]


def detail(key: str) -> Dict[str, Any]:
    for m in entries():
        if m["id"] == key:
            return _to_card(m)
    raise CatalogError(f"No curated model '{key}'.")


def for_use_case(use_case: str) -> List[Dict[str, Any]]:
    found = [m for m in entries() if use_case in m["use_cases"]]
    return [_to_card(m) for m in sorted(found, key=lambda m: m["use_cases"][use_case])]

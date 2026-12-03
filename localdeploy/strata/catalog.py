"""Strata model catalog: a data file plus live checks, never model-specific code.

* ``catalog.json`` (shipped) lists models Strata documents, with only documented figures.
* ``strata_catalog.local.json`` (or ``STRATA_CATALOG_PATH``) adds or overrides entries,
  so a new Strata-compatible model needs no code change.
* ``supported_choices`` asks the installed Strata which families/models it accepts.
* ``installed_state`` asks it where a model's files are and whether the download finished.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from . import cli

_HERE = Path(__file__).resolve().parent
_APP_DIR = _HERE.parent.parent
_cache: Dict[str, Any] = {}


def _read(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def local_catalog_path() -> Path:
    override = os.getenv("STRATA_CATALOG_PATH")
    return Path(override) if override else _APP_DIR / "strata_catalog.local.json"


def load_catalog() -> Dict[str, Any]:
    """Shipped catalog, overlaid by the user's entries (matched by ``id``)."""
    base = _read(_HERE / "catalog.json")
    merged: Dict[str, Dict[str, Any]] = {m["id"]: dict(m) for m in base.get("models", []) if m.get("id")}
    local = local_catalog_path()
    if local.is_file():
        try:
            for item in _read(local).get("models", []):
                if item.get("id"):
                    merged[item["id"]] = {**merged.get(item["id"], {}), **item}
        except (OSError, ValueError):
            pass  # a broken local file must never take the whole catalog down
    for entry in merged.values():
        entry.setdefault("ngram_table_gb", base.get("ngram_table_gb"))
        entry.setdefault("kv_bytes_per_token_int8", base.get("kv_bytes_per_token_int8"))
        entry.setdefault("slug", re.sub(r"[^a-z0-9]+", "-", f"{entry.get('family')}-{entry.get('model')}".lower()).strip("-"))
    return {**base, "models": list(merged.values())}


def entries() -> List[Dict[str, Any]]:
    return list(load_catalog()["models"])


def find(entry_id: Optional[str] = None, family: Optional[str] = None, model: Optional[str] = None) -> Optional[Dict[str, Any]]:
    for entry in entries():
        if entry_id and entry["id"].lower() == entry_id.lower():
            return entry
        if family and model and str(entry.get("family")).lower() == family.lower() and str(entry.get("model")).lower() == model.lower():
            return entry
    return None


def entry_from_block(block: Dict[str, Any]) -> Dict[str, Any]:
    """The catalog entry behind a profile's strata block, or a minimal stand-in for a custom model."""
    found = find(block.get("catalog_id"), block.get("family"), block.get("model"))
    if found:
        return found
    label = block.get("custom_label") or block.get("model") or "custom model"
    return {
        "id": block.get("catalog_id") or f"{block.get('family') or 'custom'}/{label}",
        "family": block.get("family"), "model": block.get("model") or label, "title": str(label),
        "slug": re.sub(r"[^a-z0-9]+", "-", str(label).lower()).strip("-") or "custom",
        "download_gb": None, "weights_gb": None, "experts_gb": None, "custom": True,
    }


def supported_choices(max_age: float = 600.0) -> Optional[Dict[str, Set[str]]]:
    """Families and model sizes the installed Strata accepts (parsed from its installer's own --help)."""
    cached = _cache.get("supported")
    if cached and time.time() - cached[0] < max_age:
        return cached[1]
    code, out, _ = cli.run(["install", "--help"], timeout=60)
    if code != 0:
        return None
    text = re.sub(r"\s+", "", out)
    families = re.search(r"--family\{([^}]*)\}", text)
    models = re.search(r"--model\{([^}]*)\}", text)
    if not families or not models:
        return None
    result = {"family": set(families.group(1).split(",")), "model": set(models.group(1).split(","))}
    _cache["supported"] = (time.time(), result)
    return result


def is_supported(entry: Dict[str, Any]) -> Optional[bool]:
    choices = supported_choices()
    if choices is None or entry.get("custom"):
        return None
    return str(entry.get("family")) in choices["family"] and str(entry.get("model")) in choices["model"]


def installed_state(family: Optional[str], model: Optional[str]) -> Dict[str, Any]:
    """Where a model's files are and whether the download is complete (no partial ``.part`` files)."""
    if not family or not model:
        return {"found": False, "complete": False, "folder": None, "weights_gb": 0.0, "partial_gb": 0.0}
    code, out, _ = cli.run(["models", "explain", f"{family}/{model}", "--output", "json"], timeout=60)
    info = cli.parse_json_output(out) if code == 0 else None
    if not info or not info.get("ok"):
        return {"found": False, "complete": False, "folder": None, "weights_gb": 0.0, "partial_gb": 0.0}
    folder = Path(info["folder"]) if info.get("folder") else None
    partial = 0
    if folder and folder.is_dir():
        partial = sum(p.stat().st_size for p in folder.glob("*.part"))
    ggufs = info.get("gguf_files") or []
    weights = float(info.get("weights_bytes") or 0)
    return {
        "found": bool(info.get("found")),
        "complete": bool(ggufs) and partial == 0,
        "folder": str(folder) if folder else None,
        "weights_gb": round(weights / 1e9, 2),
        "partial_gb": round(partial / 1e9, 2),
        "gguf_files": len(ggufs),
    }

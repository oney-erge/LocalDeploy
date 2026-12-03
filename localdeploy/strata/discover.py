"""Find models Strata might run, beyond the shipped catalog.

``search`` lists GGUF repositories on Hugging Face (only when the user asks; ``OFFLINE=true``
blocks it). ``inspect`` asks Strata itself whether a source is something it can run, from the
file headers only (no model download), so a future Strata-compatible model needs no new code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ..utils import offline_mode
from . import catalog, cli


def search(query: str, limit: int = 10) -> Dict[str, Any]:
    if offline_mode():
        return {"success": False, "error": "offline mode (OFFLINE=true): Hugging Face search skipped."}
    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": f"huggingface_hub unavailable: {exc}"}
    known = {str(e.get("hf_repo", "")).lower(): e for e in catalog.entries()}
    items: List[Dict[str, Any]] = []
    try:
        for model in HfApi().list_models(search=query, filter="gguf", sort="downloads", limit=limit):
            repo = getattr(model, "id", None)
            if not repo:
                continue
            match = known.get(repo.lower())
            items.append({
                "id": repo, "downloads": getattr(model, "downloads", None), "likes": getattr(model, "likes", None),
                "last_modified": str(getattr(model, "lastModified", "") or "") or None,
                "in_catalog": match["id"] if match else None, "inspect_source": f"hf:{repo}",
            })
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": str(exc)}
    return {"success": True, "query": query, "results": items,
            "note": "Presence here does not mean Strata can run it. Use Inspect (reads headers only) before downloading."}


def inspect(source: str) -> Dict[str, Any]:
    """``strata install --inspect SOURCE``: what a GGUF is and whether Strata runs it (no download)."""
    if not source or source.startswith("-"):
        return {"success": False, "error": "source must be a path, URL, hf:owner/repo or ms:owner/repo."}
    if offline_mode() and not Path(source).exists():
        return {"success": False, "error": "OFFLINE=true: inspecting a remote model needs the internet, so it is switched off."}
    code, out, err = cli.run(["install", "--inspect", source], timeout=240)
    text = (out or err).strip()
    return {"success": code == 0, "source": source, "report": text[-4000:], "exit_code": code}

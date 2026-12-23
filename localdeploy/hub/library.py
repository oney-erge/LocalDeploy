"""One list of every model file on this machine, from every store, with what uses it.

Stores: Ollama, Strata, the Hugging Face cache, GGUF folders (LocalDeploy's own downloads plus
``hub.model_dirs``), and Afterimage's stores and HF cache inside WSL. Identical files in different
stores are matched by a quick content key (size plus hashes of the first and last MiB) and
flagged as duplicates. Deleting shows what it frees first, refuses models that are running or
used by a deployment, and asks for confirmation before touching another program's files.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, gguf, paths, scheduler
from .engines import EngineError, get as get_engine, registry

_MODEL_EXT = (".gguf", ".safetensors")
_CACHE: Dict[str, Any] = {"at": 0.0, "items": None}
CACHE_SECONDS = 60
# Older than CACHE_SECONDS but younger than this: answer with it and rescan behind it. A scan reads WSL and the Strata
# CLI and can take ten seconds; Discover's recommendations should not wait for it.
STALE_SECONDS = 600
_RESCANNING = threading.Lock()


def quick_key(path: Path) -> Optional[str]:
    try:
        size = path.stat().st_size
        digest = hashlib.sha256(str(size).encode())
        with open(path, "rb") as handle:
            digest.update(handle.read(1 << 20))
            if size > 2 << 20:
                handle.seek(-(1 << 20), os.SEEK_END)
                digest.update(handle.read(1 << 20))
        return digest.hexdigest()[:24]
    except OSError:
        return None


def _real_size(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            full = os.path.join(dirpath, name)
            try:
                if not os.path.islink(full):
                    total += os.lstat(full).st_size
            except OSError:
                continue
    return total


def _brief(info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not info:
        return None
    out = {k: info.get(k) for k in ("arch", "quant", "params_b", "context_length", "experts", "experts_used", "mtp_layers", "layers", "pooling")}
    out["expert_gb"] = round((info.get("expert_bytes") or 0) / 1e9, 2)
    return out


def hf_cache_items() -> List[Dict[str, Any]]:
    root = paths.hf_cache_dir()
    if not root.exists():
        return []
    items = []
    for repo_dir in sorted(root.glob("models--*")):
        repo = repo_dir.name[len("models--"):].replace("--", "/")
        files = sorted(p for p in repo_dir.glob("snapshots/*/**/*") if p.suffix.lower() in _MODEL_EXT)
        ggufs = [p for p in files if p.suffix.lower() == ".gguf" and "mmproj" not in p.name.lower()]
        info = gguf.read_cached(ggufs[0].resolve()) if ggufs else None
        size = _real_size(repo_dir)
        items.append({
            "id": f"hf:{repo}", "store": "huggingface-cache", "name": repo, "path": str(repo_dir),
            "format": "gguf" if ggufs else "safetensors" if files else "other", "size_bytes": size, "frees_bytes": size,
            "files": [str(p) for p in files][:50], "info": _brief(info), "owner": "huggingface-cache",
            "modified": repo_dir.stat().st_mtime, "runs_on": ["llamacpp"] if ggufs else ["vllm", "afterimage"],
            "hint": "Used by ComfyUI" if "comfy" in repo.lower() else None,
        })
    return items


def _gguf_item(path: Path) -> Dict[str, Any]:
    parts = gguf.split_parts(path)
    present = [p for p in parts if p.exists()]
    info = gguf.read_cached(path) if len(present) == len(parts) else None
    mmproj = [p for p in path.parent.glob("*.gguf") if "mmproj" in p.name.lower()]
    own = paths.models_dir().resolve()
    is_own = path.resolve().is_relative_to(own)
    rel = path.resolve().relative_to(own).as_posix() if is_own else None
    size = sum(p.stat().st_size for p in present)
    return {
        "id": f"file:{path}", "store": "localdeploy" if is_own else "gguf-folder", "name": rel or path.name,
        "path": str(path), "files": [str(p) for p in present], "format": "gguf", "size_bytes": size, "frees_bytes": size,
        "complete": len(present) == len(parts), "info": _brief(info), "vision": bool(mmproj),
        "owner": "localdeploy" if is_own else "you", "modified": path.stat().st_mtime, "runs_on": ["llamacpp"],
        "model_ref": f"hf:{rel}" if is_own else str(path),
    }


def gguf_dir_items() -> List[Dict[str, Any]]:
    items = []
    seen: set = set()
    for folder in config.model_dirs():
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*.gguf")):
            if "mmproj" in path.name.lower() or path.name.endswith(".part"):
                continue
            if gguf.split_parts(path)[0] != path or str(path) in seen:
                continue
            seen.add(str(path))
            items.append(_gguf_item(path))
    return items


def _client_texts() -> Dict[str, str]:
    """Client configs that name models, so the library can say which client uses what."""
    from . import clients

    out = {}
    for name, path in clients.config_files().items():
        try:
            out[name] = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return out


def _attach_usage(items: List[Dict[str, Any]]) -> None:
    deps = config.deployments(include_disabled_profiles=False)
    running = {r["dep_id"]: r for r in scheduler.residents(deps)}
    running_models = {(r["engine"], str(r.get("model"))) for r in running.values()}
    texts = _client_texts()
    for item in items:
        used: List[str] = []
        loaded = False
        for dep in deps.values():
            if _references(dep, item):
                used.append(f"deployment {dep['id']}" if dep.get("source") == "hub" else f"profile {dep['id']}")
                loaded = loaded or dep["id"] in running
        if item["store"] == "ollama" and ("ollama", item["name"]) in running_models:
            loaded = True
        if item["store"] == "strata" and any(r["engine"] == "strata" for r in running.values()):
            loaded = True
        for client, text in texts.items():
            if item["store"] in ("ollama", "strata") and re.search(rf"(?<![\w.:/-]){re.escape(item['name'])}(?![\w.:-])", text):
                used.append(f"{client} config")
        item["used_by"] = used
        item["loaded"] = loaded
        item["unused"] = not used and not loaded


def _path_key(path: Any) -> str:
    """One spelling of a file's path: on Windows either slash and any case name the same file."""
    return os.path.normcase(str(path or ""))


def item_for(dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The model on this machine that a deployment runs, also when its file is outside the folders listed here."""
    found = next((item for item in items(usage=False) if not item.get("error") and _references(dep, item)), None)
    model = Path(str(dep.get("model") or ""))
    if found is None and model.suffix.lower() == ".gguf" and model.is_file():
        found = _gguf_item(model)
    return found


def _references(dep: Dict[str, Any], item: Dict[str, Any]) -> bool:
    model = str(dep.get("model") or "")
    store = item["store"]
    if store == "ollama":
        return (dep["engine"] == "ollama" and model == item["name"]) or model == f"ollama:{item['name']}"
    if store == "strata":
        return dep["engine"] == "strata"
    if store in ("localdeploy", "gguf-folder"):
        return model == item.get("model_ref") or _path_key(model) in {_path_key(p) for p in [item.get("path"), *(item.get("files") or [])]}
    if store == "huggingface-cache":
        return model.startswith(item["path"]) or model == item["name"]
    if store in ("wsl-hf-cache", "afterimage"):
        return dep["engine"] in ("afterimage", "vllm") and model == item["name"]
    return False


def items(refresh: bool = False, usage: bool = True) -> List[Dict[str, Any]]:
    """Every model on this machine. ``usage`` False skips asking each engine what it has loaded (Strata's CLI takes
    seconds per call): for callers that only need what is on disk, such as the recommendations."""
    cached, age = _CACHE["items"], time.time() - _CACHE["at"]
    if not refresh and cached is not None and age < STALE_SECONDS:
        if age >= CACHE_SECONDS and _RESCANNING.acquire(blocking=False):
            threading.Thread(target=_rescan_in_background, name="localdeploy-library-scan", daemon=True).start()
        # What uses each model and what is loaded change with every start and stop: never answer those from the cache.
        if usage:
            _attach_usage(cached)
        return cached
    return _scan()


def forget() -> None:
    """Scan again on the next request."""
    _CACHE["items"] = None


def _rescan_in_background() -> None:
    try:
        _scan()
    except Exception:  # noqa: BLE001 - the next request scans again
        pass
    finally:
        _RESCANNING.release()


def _scan() -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for engine in registry().values():
        try:
            found.extend(engine.library_items())
        except Exception as exc:  # noqa: BLE001 - one broken store must not hide the others
            found.append({"id": f"error:{engine.name}", "store": engine.name, "name": f"Could not read {engine.title}: {exc}",
                          "size_bytes": 0, "frees_bytes": 0, "error": True})
    found.extend(hf_cache_items())
    found.extend(gguf_dir_items())
    _mark_duplicates(found)
    _attach_usage(found)
    _CACHE.update({"at": time.time(), "items": found})
    return found


def _mark_duplicates(found: List[Dict[str, Any]]) -> None:
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for item in found:
        main = item.get("path")
        if not main or item["store"] in ("wsl-hf-cache", "afterimage"):
            continue
        candidate = Path(main)
        if candidate.is_dir():
            files = [Path(f) for f in item.get("files") or [] if f.endswith(".gguf")]
            candidate = files[0] if files else candidate
        key = quick_key(candidate.resolve()) if candidate.is_file() else None
        item["content_key"] = key
        if key:
            by_key.setdefault(key, []).append(item)
    for group in by_key.values():
        stores = {i["store"] for i in group}
        if len(group) > 1:
            for item in group:
                item["same_file_as"] = [o["id"] for o in group if o is not item]
                if len(stores) > 1:
                    item["duplicate_across_stores"] = True


def summary(found: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    found = found if found is not None else items()
    by_store: Dict[str, Dict[str, Any]] = {}
    for item in found:
        if item.get("error"):
            continue
        entry = by_store.setdefault(item["store"], {"count": 0, "bytes": 0})
        entry["count"] += 1
        # Ollama tags that share a blob count once.
        entry["bytes"] += item.get("frees_bytes", 0) if item["store"] == "ollama" else item.get("size_bytes", 0)
    for store, entry in by_store.items():
        if store == "ollama":
            entry["bytes"] = _ollama_disk_bytes()
    disks = {}
    for root in {paths.ollama_models_dir(), paths.hf_cache_dir(), paths.models_dir()}:
        try:
            anchor = Path(root).resolve().anchor
            disks[anchor] = round(shutil.disk_usage(anchor).free / 1e9, 1)
        except OSError:
            continue
    return {"stores": by_store, "total_bytes": sum(e["bytes"] for e in by_store.values()), "disk_free_gb": disks,
            "unused": [i["id"] for i in found if i.get("unused") and not i.get("error")]}


def _ollama_disk_bytes() -> int:
    from .engines.ollama import read_manifests

    unique: Dict[str, int] = {}
    for entry in read_manifests().values():
        for layer in entry["layers"]:
            unique[layer["digest"]] = int(layer.get("size") or 0)
    return sum(unique.values())


def get_item(item_id: str) -> Dict[str, Any]:
    for item in items():
        if item["id"] == item_id:
            return item
    for item in items(refresh=True):
        if item["id"] == item_id:
            return item
    raise EngineError(f"No model '{item_id}' in the library.")


def delete_preview(item_id: str) -> Dict[str, Any]:
    item = get_item(item_id)
    blocked = None
    if item.get("loaded"):
        blocked = "It is loaded right now. Stop it first."
    elif any(u.startswith(("deployment", "profile")) for u in item.get("used_by") or []):
        blocked = "Used by: " + ", ".join(u for u in item["used_by"] if u.startswith(("deployment", "profile"))) + ". Remove those first (or delete with force)."
    owner = item.get("owner")
    needs_confirm = owner not in ("localdeploy",)
    warning = None
    if owner == "huggingface-cache":
        warning = "This is the shared Hugging Face cache; other programs (Python scripts, ComfyUI) may use it."
        if item.get("hint"):
            warning += f" {item['hint']}."
    elif owner in ("ollama", "strata", "afterimage"):
        warning = f"This removes the model from {owner.title()}."
    elif owner == "you":
        warning = "This file is in one of your own model folders."
    frees = item.get("frees_bytes", 0)
    if item["store"] == "ollama" and item.get("shares_files_with"):
        warning = (warning or "") + f" It shares its weights with {', '.join(item['shares_files_with'])}, so deleting it frees only {frees / 1e9:.1f} GB."
    return {"item": item, "frees_bytes": frees, "blocked": blocked, "needs_confirm": needs_confirm, "warning": warning}


def delete(item_id: str, confirm: bool = False, force: bool = False) -> Dict[str, Any]:
    preview = delete_preview(item_id)
    item = preview["item"]
    if item.get("loaded"):
        raise EngineError(preview["blocked"])
    if preview["blocked"] and not force:
        raise EngineError(preview["blocked"])
    if preview["needs_confirm"] and not confirm:
        raise EngineError("Confirmation required: " + (preview["warning"] or "this model belongs to another program."))
    store = item["store"]
    if store == "ollama":
        result = get_engine("ollama").delete_item(item)
    elif store == "strata":
        result = get_engine("strata").delete_item(item)
    elif store in ("afterimage", "wsl-hf-cache"):
        result = get_engine("afterimage").delete_item(item)
    elif store == "huggingface-cache":
        target = Path(item["path"])
        if target.parent.resolve() != paths.hf_cache_dir().resolve() or not target.name.startswith("models--"):
            raise EngineError(f"Refusing to delete an unexpected path: {target}")
        shutil.rmtree(target)
        result = {"deleted": str(target)}
    elif store in ("localdeploy", "gguf-folder"):
        removed = []
        for f in item.get("files") or [item["path"]]:
            Path(f).unlink(missing_ok=True)
            removed.append(f)
        result = {"deleted": removed}
    else:
        raise EngineError(f"Cannot delete from store '{store}'.")
    forget()
    from . import state

    state.event("deleted", f"deleted {item['id']} ({item.get('frees_bytes', 0) / 1e9:.1f} GB)")
    return {"success": True, "frees_bytes": preview["frees_bytes"], **result}

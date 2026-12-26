"""Find models online (Hugging Face GGUF repos) with a fit badge per quant, and download them.

Search and file listings use Hugging Face's public API. A precise fit check reads only the
GGUF header of the chosen file over HTTP range requests. Downloads resume and are verified
against the SHA-256 that Hugging Face publishes for each file. Nothing here runs when OFFLINE=true.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


from .. import internet
from ..utils import offline_mode
from . import download, estimator, gguf, paths

HF = "https://huggingface.co"


def _check_online() -> None:
    if offline_mode():
        raise RuntimeError("OFFLINE=true: online model search is switched off.")


def search(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    _check_online()
    resp = internet.get(f"{HF}/api/models", params={"search": query, "filter": "gguf", "sort": "downloads", "direction": -1,
                                                     "limit": limit}, timeout=20)
    resp.raise_for_status()
    return [{"repo": m["id"], "downloads": m.get("downloads"), "likes": m.get("likes"), "updated": m.get("lastModified")}
            for m in resp.json()]


def size_fit(size_bytes: int, machine: Optional[Dict[str, Any]] = None) -> str:
    """A quick guess from the file size alone, before any header is read: fits (all on the GPU), hybrid (part of it in
    RAM), cpu (no GPU, but it fits in RAM) or too big. Check fit reads the header for the exact figure."""
    machine = machine or estimator.budget()
    vram = (machine.get("vram_total_mb") or 0) - machine["vram_reserve_mb"]
    ram = (machine.get("ram_total_mb") or 0) - machine["ram_reserve_mb"]
    size_mb = size_bytes / 1048576
    if machine.get("unified_memory"):  # Apple Silicon: the GPU uses the RAM
        return "fits" if size_mb * 1.1 + 1024 <= ram else "too big"
    if vram > 0:
        if size_mb * 1.1 + 1024 <= vram:
            return "fits"
        return "hybrid" if size_mb <= vram + ram else "too big"
    return "cpu" if size_mb * 1.2 <= ram else "too big"


def repo_files(repo: str) -> Dict[str, Any]:
    """GGUF files of a repo grouped into quants (split parts together), each with a size-based fit badge."""
    _check_online()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Repo must look like owner/name.")
    resp = internet.get(f"{HF}/api/models/{repo}/tree/main", params={"recursive": "true"}, timeout=30)
    resp.raise_for_status()
    files = [f for f in resp.json() if f.get("type") == "file" and f["path"].lower().endswith(".gguf") and "imatrix" not in f["path"].lower()]
    groups: Dict[str, Dict[str, Any]] = {}
    projectors = []
    for f in files:
        entry = {"path": f["path"], "size": int((f.get("lfs") or {}).get("size") or f.get("size") or 0),
                 "sha256": (f.get("lfs") or {}).get("oid")}
        if "mmproj" in f["path"].lower():
            projectors.append(entry)
            continue
        if f["path"].rsplit("/", 1)[-1].lower().startswith("mtp-"):
            continue  # a speculative-decoding head (unsloth's mtp-*.gguf), not a model anyone should Get & run
        key = gguf.SPLIT_RE.sub("", f["path"])
        group = groups.setdefault(key, {"name": key.rsplit("/", 1)[-1].replace(".gguf", ""), "files": [], "size": 0,
                                        "quant": gguf.quant_from_name(f["path"])})
        group["files"].append(entry)
        group["size"] += entry["size"]
    machine = estimator.budget()
    out = []
    for group in sorted(groups.values(), key=lambda g: g["size"]):
        group.update({"files": sorted(group["files"], key=lambda e: e["path"]), "fit": size_fit(group["size"], machine),
                      "local": all((paths.models_dir() / repo / e["path"]).exists() for e in group["files"])})
        out.append(group)
    return {"repo": repo, "quants": out, "projectors": projectors}


def inspect(repo: str, path: str, context: Optional[int] = None) -> Dict[str, Any]:
    """Exact fit check from the remote file's header (only the header is read)."""
    _check_online()
    info = gguf.read_remote(f"{HF}/{repo}/resolve/main/{path}")
    if info.get("split_count", 1) > 1:
        listing = repo_files(repo)
        total = next((g["size"] for g in listing["quants"] if any(e["path"] == path for e in g["files"])), None)
        if total and info.get("tensor_bytes"):
            scale = total / max(1, info.get("file_bytes") or total)
            for key in ("tensor_bytes", "expert_bytes", "dense_bytes"):
                info[key] = int(info[key] * scale)
            # A single shard cannot tell us which layers the other shards contain.
            info["layer_bytes"] = info["expert_layer_bytes"] = []
    fit = estimator.estimate_remote(info, context)
    return {"model": {k: info.get(k) for k in ("arch", "quant", "params_b", "context_length", "layers", "experts", "experts_used", "mtp_layers")},
            "estimate": fit}


def download_quant(job: Any, repo: str, files: List[Dict[str, Any]], projector: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Download one quant (all split parts, plus an optional vision projector) into LocalDeploy's model folder."""
    _check_online()
    wanted = list(files) + ([projector] if projector else [])
    done = []
    for i, entry in enumerate(wanted, 1):
        if not entry.get("sha256"):
            raise RuntimeError(f"{entry['path']} has no published SHA-256; refusing an unverified download.")
        dest = paths.models_dir() / repo / entry["path"]
        job.update(phase=f"file {i}/{len(wanted)}")
        job.log(f"downloading {entry['path']} ({entry.get('size', 0) / 1e9:.2f} GB)")
        download.fetch(f"{HF}/{repo}/resolve/main/{entry['path']}", dest, entry["sha256"], job=job, label=entry["path"])
        done.append(str(dest))
    from . import library

    library._CACHE["items"] = None
    main = paths.models_dir() / repo / files[0]["path"]
    return {"files": done, "model_ref": f"hf:{repo}/{files[0]['path']}", "path": str(main)}

"""The Ollama library (ollama.com). There is no official search API, so the public search and tag pages are parsed
and cached; a snapshot bundled with LocalDeploy (``ollama_snapshot.json``) answers when the site cannot be reached.
Ollama's registry serves exact model files, so a tag's GGUF header can be read before pulling it."""
from __future__ import annotations

import html
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from ... import internet
from . import CatalogError, cached, card, use_cases_for

SITE = "https://ollama.com"
REGISTRY = "https://registry.ollama.ai/v2"
SNAPSHOT = Path(__file__).with_name("ollama_snapshot.json")
_HEADERS = {"User-Agent": "LocalDeploy (local model manager)"}


def _get(url: str) -> str:
    resp = internet.get(url, timeout=20, headers=_HEADERS)
    resp.raise_for_status()
    return resp.text


def _size_to_params(label: str) -> Optional[float]:
    match = re.match(r"(?i)^(?:e)?(\d+(?:\.\d+)?)([mbt])$", label.strip())
    if not match:
        return None
    value = float(match.group(1))
    return {"m": value / 1000, "b": value, "t": value * 1000}[match.group(2).lower()]


def parse_search(page: str) -> List[Dict[str, Any]]:
    out = []
    for block in re.split(r'<a href="/library/', page)[1:]:
        name = block.split('"', 1)[0]
        if not re.fullmatch(r"[\w.\-]+", name):
            continue
        body = block.split("</a>", 1)[0]
        caps = re.findall(r'bg-indigo-50[^>]*>([^<]+)<', body)
        sizes = re.findall(r'bg-\[#ddf4ff\][^>]*>([^<]+)<', body)
        desc = re.search(r"<p[^>]*>(.*?)</p>", body, re.S)
        pulls = re.search(r'title="([\d,]+) downloads"', body)
        updated = re.search(r'title="Updated ([^"]+)"', body)
        params = [p for p in (_size_to_params(s) for s in sizes) if p]
        out.append({"name": name, "description": html.unescape(re.sub(r"\s+", " ", desc.group(1)).strip()) if desc else "",
                    "capabilities": [c.strip() for c in caps], "sizes": [s.strip() for s in sizes],
                    "params_b": max(params) if params else None,
                    "params_min_b": min(params) if len(params) > 1 else None,  # qwen3.5 comes in 0.8B to 122B
                    "downloads": int(pulls.group(1).replace(",", "")) if pulls else 0,
                    "updated": updated.group(1) if updated else None})
    return out


# Tags built for Ollama's MLX runtime (Apple Silicon). Elsewhere Ollama refuses them: "this model requires MLX support,
# but the MLX runtime is not available" (measured on Windows for qwen3.5's -mlx, -mlx-bf16, -nvfp4 and -mxfp8 tags).
_MLX_PARTS = {"mlx", "nvfp4", "mxfp8", "mxfp4"}


def needs_mlx(tag: str) -> bool:
    return bool(_MLX_PARTS & set(tag.split(":", 1)[-1].lower().split("-")))


def mlx_available() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def parse_tags(page: str, name: str) -> List[Dict[str, Any]]:
    tags: Dict[str, Dict[str, Any]] = {}
    for match in re.finditer(rf'href="/library/{re.escape(name)}:([\w.\-]+)"[^>]*>(.*?)</a>', page, re.S):
        tag, body = match.group(1), re.sub(r"<[^>]+>", " ", match.group(2))
        size = re.search(r"([\d.]+)\s*(GB|MB|TB)", body)
        ctx = re.search(r"([\d.]+)\s*([KM])\s*context", body)
        if tag in tags and not size:
            continue
        entry: Dict[str, Any] = {"tag": f"{name}:{tag}"}
        if size:
            entry["size_bytes"] = int(float(size.group(1)) * {"MB": 1e6, "GB": 1e9, "TB": 1e12}[size.group(2)])
        if ctx:
            entry["context"] = int(float(ctx.group(1)) * (1024 if ctx.group(2) == "K" else 1024 * 1024))
        entry["inputs"] = [w.lower() for w in re.findall(r"(Text|Image|Audio)\b", body)]
        tags[tag] = {**tags.get(tag, {}), **entry}
    return list(tags.values())


def _to_card(item: Dict[str, Any]) -> Dict[str, Any]:
    return card("ollama", item["name"], item["name"], description=item.get("description", ""),
                params_b=item.get("params_b"), params_min_b=item.get("params_min_b"), capabilities=item.get("capabilities") or [],
                # its smallest size decides "fast": a family with a 0.8B member is a fast helper, whatever its largest
                use_cases=use_cases_for(item.get("capabilities") or [], item["name"] + " " + item.get("description", ""),
                                        item.get("params_min_b") or item.get("params_b")),
                downloads=item.get("downloads") or 0, updated=item.get("updated"), formats=["ollama", "gguf"],
                engines=["ollama", "llamacpp"], url=f"{SITE}/library/{item['name']}",
                variants=[{"ref": f"{item['name']}:{s}", "engine": "ollama", "label": s} for s in item.get("sizes") or []])


def _snapshot() -> List[Dict[str, Any]]:
    try:
        return json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def search(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    url = f"{SITE}/search?q={requests.utils.quote(query)}" if query else f"{SITE}/search?o=popular"
    try:
        items = cached(f"ollama-search:{query}", 3600, lambda: parse_search(_get(url)))
    except CatalogError:
        q = query.lower()
        items = [i for i in _snapshot() if not q or q in i["name"].lower() or q in i.get("description", "").lower()]
    return [_to_card(i) for i in items[:limit]]


def detail(name: str, found: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A model's tags as variants. ``found``: its search card when the caller has it (saves fetching the search page)."""
    name = name.split(":", 1)[0]
    if found is None or found.get("key") != name:
        found = next((c for c in search(name, limit=50) if c["key"] == name), None)
    base = found or card("ollama", name, name, formats=["ollama", "gguf"], engines=["ollama", "llamacpp"], url=f"{SITE}/library/{name}")
    tags = cached(f"ollama-tags:{name}", 6 * 3600, lambda: parse_tags(_get(f"{SITE}/library/{name}/tags"), name))
    from ..browse import size_fit
    from .. import estimator

    machine = estimator.budget()
    variants = []
    runnable = mlx_available()
    for tag in tags:
        if needs_mlx(tag["tag"]) and not runnable:
            continue  # Ollama cannot run it on this machine: offering Get & run would only fail
        quant = re.search(r"(q\d_[a-z0-9_]+|fp16|bf16|q\d)", tag["tag"].split(":", 1)[1])
        variants.append({"ref": tag["tag"], "engine": "ollama", "quant": quant.group(1).upper() if quant else "default",
                         "size_bytes": tag.get("size_bytes"), "context": tag.get("context"),
                         "vision": "image" in (tag.get("inputs") or []),
                         # the same quick guess from the size that Hugging Face listings get
                         "fit": size_fit(int(tag["size_bytes"]), machine) if tag.get("size_bytes") else None})
    base["variants"] = variants
    if variants and not base.get("context"):
        base["context"] = max(v.get("context") or 0 for v in variants) or None
    return base


def blob_url(tag: str) -> Optional[str]:
    """URL of a tag's model file in Ollama's registry, so its GGUF header can be read before pulling."""
    name, _, version = tag.partition(":")
    repo = name if "/" in name else f"library/{name}"
    resp = internet.get(f"{REGISTRY}/{repo}/manifests/{version or 'latest'}", timeout=20,
                        headers={**_HEADERS, "Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    if not resp.ok:
        return None
    layer = next((ln for ln in resp.json().get("layers") or [] if ln.get("mediaType", "").endswith("image.model")), None)
    return f"{REGISTRY}/{repo}/blobs/{layer['digest']}" if layer else None


def snapshot_now(limit: int = 80) -> List[Dict[str, Any]]:
    """Refresh the bundled fallback (scripts/refresh_catalogs.py)."""
    items = parse_search(_get(f"{SITE}/search?o=popular"))[:limit]
    SNAPSHOT.write_text(json.dumps(items, indent=1), encoding="utf-8")
    return items

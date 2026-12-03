"""Use-case presets and the setup wizard.

The wizard looks at the models already on this machine and the hardware, then proposes names
(local/coder, local/fast, local/vision, local/embed, local/rerank, local/exact), the deployments
behind them, groups that fit together, and small downloads for what is missing. Nothing is
written until the proposal is applied.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import config, estimator, library

PRESETS: Dict[str, Dict[str, Any]] = {
    "coding-agent": {"title": "Coding agent", "names": ["local/coder", "local/fast", "local/embed", "local/rerank"],
                      "explain": "A strong tool-calling model with a long context, a fast helper for small tasks, and embeddings + rerank for code search."},
    "chat": {"title": "Chat", "names": ["local/chat"], "explain": "A balanced general model that loads fast."},
    "vision": {"title": "Vision", "names": ["local/vision"], "explain": "A model that reads images and screenshots."},
    "long-docs": {"title": "Long documents", "names": ["local/long"], "explain": "The model with the longest context that fits (128K+)."},
    "exact": {"title": "Exact (BF16)", "names": ["local/exact"], "explain": "Original BF16 weights through Afterimage: slow, but no quantization loss."},
    "background": {"title": "Background jobs", "names": ["local/background"], "explain": "A small model kept loaded for batch work."},
}

# Small, well-known files offered when the machine has no embedding or rerank model yet.
SUGGESTED_DOWNLOADS = {
    "embed": {"repo": "Qwen/Qwen3-Embedding-0.6B-GGUF", "quant": "Q8_0", "kind": "embed", "name": "local/embed"},
    "rerank": {"repo": "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF", "quant": "Q8_0", "kind": "rerank", "name": "local/rerank"},
}


def _kind_of(item: Dict[str, Any]) -> str:
    text = f"{item.get('name', '')} {(item.get('info') or {}).get('arch', '')}".lower()
    if "rerank" in text:
        return "rerank"
    if "embed" in text or (item.get("info") or {}).get("pooling") not in (None, 0):
        return "embed"
    return "chat"


def _ref(item: Dict[str, Any], engine: str) -> str:
    if item["store"] == "ollama":
        return item["name"] if engine == "ollama" else f"ollama:{item['name']}"
    return item.get("model_ref") or item.get("path") or item["name"]


def propose() -> Dict[str, Any]:
    items = [i for i in library.items(refresh=True) if not i.get("error")]
    machine = estimator.budget()
    vram = (machine.get("vram_total_mb") or 0) - machine["vram_reserve_mb"]
    chat = []
    for item in items:
        info = item.get("info") or {}
        if item["store"] in ("ollama", "localdeploy", "gguf-folder") and info.get("params_b") and _kind_of(item) == "chat":
            chat.append(item)
    chat.sort(key=lambda i: (i.get("info") or {}).get("params_b") or 0)
    deployments: Dict[str, Dict[str, Any]] = _Reuse(config.hub_section().get("deployments") or {})
    names: Dict[str, str] = {}
    groups: Dict[str, Dict[str, Any]] = {}
    downloads: List[Dict[str, Any]] = []
    notes: List[str] = []

    strata = [i for i in items if i["store"] == "strata"]
    strata_profiles = [d for d in config.deployments().values() if d["engine"] == "strata"]
    if strata and strata_profiles:
        names["local/coder"] = strata_profiles[0]["id"]
        groups["big"] = {"members": [strata_profiles[0]["id"]], "mode": "exclusive"}
        notes.append(f"local/coder → Strata ({strata[0]['name']}): the strongest model here; it takes the whole GPU and most RAM, so it runs alone.")

    # A shared-coder model that leaves room for a fast model, embeddings and rerank (about 70% of VRAM).
    fitting = [i for i in chat if (i.get("info") or {}).get("params_b", 0) * 0.62 * 1024 < vram * 0.7]
    if fitting:
        big = _strongest(fitting)
        dep_id = "coder-" + _slug(big["name"])
        deployments[dep_id] = {"engine": "llamacpp", "model": _ref(big, "llamacpp"), "kind": "chat", "context": 65536,
                               "title": f"{big['name']} on llama.cpp", "ttl_minutes": 60}
        names["local/coder-shared" if "local/coder" in names else "local/coder"] = dep_id
        mtp = (big.get("info") or {}).get("mtp_layers")
        notes.append(f"{dep_id}: {big['name']} on llama.cpp (runs Ollama's file in place){' with MTP speculative decoding' if mtp else ''}, 64K context.")
    small = [i for i in chat if 4 <= ((i.get("info") or {}).get("params_b") or 0) <= 12]
    fast_item = None
    if small:
        general = [i for i in small if not _vision_specialist(i)] or small
        fast_item = _strongest(general)
        deployments["fast-" + _slug(fast_item["name"])] = {"engine": "ollama", "model": fast_item["name"], "kind": "chat",
                                                           "title": fast_item["name"], "ttl_minutes": 30}
        names["local/fast"] = "fast-" + _slug(fast_item["name"])
        names.setdefault("local/chat", names["local/fast"])
    vision = [i for i in chat if i.get("vision") and i is not fast_item and ((i.get("info") or {}).get("params_b") or 0) <= 12]
    if vision:
        v = _strongest([i for i in vision if _vision_specialist(i)] or vision)
        deployments["vision-" + _slug(v["name"])] = {"engine": "ollama", "model": v["name"], "kind": "chat", "title": v["name"], "ttl_minutes": 15}
        names["local/vision"] = "vision-" + _slug(v["name"])
    for kind in ("embed", "rerank"):
        have = [i for i in items if _kind_of(i) == kind and i["store"] in ("localdeploy", "gguf-folder", "ollama")]
        if have:
            item = have[0]
            engine = "ollama" if item["store"] == "ollama" and kind == "embed" else "llamacpp"
            dep_id = f"{kind}-{_slug(item['name'])}"
            deployments[dep_id] = {"engine": engine, "model": _ref(item, engine), "kind": kind, "title": item["name"], "ttl_minutes": 30}
            names[f"local/{kind}"] = dep_id
        else:
            downloads.append(SUGGESTED_DOWNLOADS[kind])
    wsl_bf16 = [i for i in items if i["store"] == "wsl-hf-cache" and i.get("llm") and i.get("chat") and 1e8 < i.get("size_bytes", 0) < 20e9]
    if wsl_bf16:
        exact = min(wsl_bf16, key=lambda i: i["size_bytes"])
        deployments["exact-" + _slug(exact["name"])] = {"engine": "afterimage", "model": exact["name"], "kind": "chat",
                                                         "title": f"{exact['name']} BF16 (Afterimage)", "ttl_minutes": 10, "context": 4096}
        names["local/exact"] = "exact-" + _slug(exact["name"])
    names = {n: deployments.resolve(d) if isinstance(deployments, _Reuse) else d for n, d in names.items()}
    coding = [names[n] for n in ("local/coder-shared", "local/fast", "local/embed", "local/rerank") if n in names]
    if "local/coder-shared" not in names and "local/coder" in names and names["local/coder"] in deployments:
        coding.insert(0, names["local/coder"])
    if coding:
        groups["coding"] = {"members": coding, "mode": "shared"}
        note = _fit_group(coding, deployments, machine, extra_mb=_SMALL_MODEL_MB * len(downloads))
        if note:
            notes.append(note)
    return {"deployments": deployments, "names": names, "groups": groups, "downloads": downloads, "notes": notes,
            "presets": PRESETS}


class _Reuse(dict):
    """Proposed deployments; a proposal for a model that an existing deployment already runs on the same engine
    takes that deployment's id instead of creating a duplicate."""

    def __init__(self, existing: Dict[str, Dict[str, Any]]):
        super().__init__()
        self.existing = existing
        self.aliases: Dict[str, str] = {}

    def __setitem__(self, key: str, value: Dict[str, Any]) -> None:
        for dep_id, dep in self.existing.items():
            if dep.get("engine") == value.get("engine") and dep.get("model") == value.get("model") and dep.get("kind", "chat") == value.get("kind", "chat"):
                self.aliases[key] = dep_id
                super().__setitem__(dep_id, {**value, **{k: v for k, v in dep.items() if k in ("context", "settings", "tuned", "ttl_minutes", "pin")}})
                return
        super().__setitem__(key, value)

    def resolve(self, key: str) -> str:
        return self.aliases.get(key, key)


GROUP_CONTEXTS = (65536, 49152, 32768)
# Downloads the wizard proposes (embeddings, rerank) take about this much once running.
_SMALL_MODEL_MB = 1400


def _fit_group(members: List[str], deployments: Dict[str, Dict[str, Any]], machine: Dict[str, Any], extra_mb: int = 0) -> str:
    """Lower the largest chat member's context until the whole group fits in VRAM next to what else uses the GPU."""
    from . import scheduler

    existing = config.deployments(include_disabled_profiles=True)
    known_vram = sum(int(r.get("vram_mb") or 0) for r in scheduler.residents())
    foreign = max(1024, int(machine.get("vram_used_mb") or 0) - known_vram)
    budget = int(machine.get("vram_total_mb") or 0) - machine["vram_reserve_mb"] - foreign
    if budget <= 0:
        return ""
    chat_members = [m for m in members if m in deployments and deployments[m].get("kind", "chat") == "chat"]
    biggest = chat_members[0] if chat_members else None

    def total() -> int:
        out = extra_mb  # proposed downloads join the group once they are on disk
        for member in members:
            dep = {"id": member, **(deployments.get(member) or existing.get(member) or {})}
            if dep.get("engine"):
                out += int(estimator.estimate(dep, machine=machine).get("vram_mb") or 0)
        return out

    def fits(on_cpu: List[str]) -> Optional[str]:
        for context in GROUP_CONTEXTS:
            if biggest:
                deployments[biggest]["context"] = context
            need = total()
            if need <= budget:
                moved = f"; {', '.join(on_cpu)} run on the CPU" if on_cpu else ""
                return (f"The coding group needs about {need / 1024:.1f} GB of VRAM with {biggest} at {context // 1024}K context{moved}; "
                        f"{budget / 1024:.1f} GB is available next to other programs.")
        return None

    note = fits([])
    if note:
        return note
    # Small embedding/rerank models run well on the CPU; moving them frees VRAM for the chat models.
    small = [m for m in members if (deployments.get(m) or existing.get(m) or {}).get("kind") in ("embed", "rerank")]
    for member in small:
        dep = deployments.get(member) or dict(existing.get(member) or {})
        dep["settings"] = {**(dep.get("settings") or {}), "gpu_layers": 0}
        deployments[member] = {k: v for k, v in dep.items() if k not in ("id", "source", "estimate", "running")}
    note = fits(small)
    return note or f"The coding group needs more VRAM than is free ({budget / 1024:.1f} GB); members will take turns."


def _strongest(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Most parameters wins; models within 10% of each other count as the same size and the newer one wins."""
    top = max((i.get("info") or {}).get("params_b") or 0 for i in items)
    near = [i for i in items if ((i.get("info") or {}).get("params_b") or 0) >= top * 0.9]
    return max(near, key=lambda i: (i.get("modified") or 0, (i.get("info") or {}).get("params_b") or 0))


def _vision_specialist(item: Dict[str, Any]) -> bool:
    return "vl" in str((item.get("info") or {}).get("arch") or "").lower()


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def apply(proposal: Dict[str, Any], job: Any = None) -> Dict[str, Any]:
    """Download what is missing, then write the deployments, names and groups."""
    from . import browse

    deployments = dict(proposal.get("deployments") or {})
    names = dict(proposal.get("names") or {})
    groups = dict(proposal.get("groups") or {})
    for item in proposal.get("downloads") or []:
        listing = browse.repo_files(item["repo"])
        quant = next((q for q in listing["quants"] if (q.get("quant") or "").upper() == item["quant"].upper()), listing["quants"][0])
        if job:
            job.log(f"downloading {item['repo']} {quant['name']}")
        got = browse.download_quant(job, item["repo"], quant["files"]) if job else None
        if not got:
            continue
        dep_id = f"{item['kind']}-{_slug(item['repo'].split('/')[-1])}"
        deployments[dep_id] = {"engine": "llamacpp", "model": got["model_ref"], "kind": item["kind"], "title": item["repo"], "ttl_minutes": 30}
        names[item["name"]] = dep_id
        if "coding" in groups:
            groups["coding"]["members"].append(dep_id)

    def mutate(hub: Dict[str, Any], _cfg: Dict[str, Any]) -> None:
        hub.setdefault("deployments", {}).update(deployments)
        hub.setdefault("names", {}).update(names)
        hub.setdefault("groups", {}).update(groups)

    config.save_hub(mutate)
    return {"deployments": sorted(deployments), "names": names, "groups": sorted(groups)}


__all__ = ["PRESETS", "propose", "apply"]

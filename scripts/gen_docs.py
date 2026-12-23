"""Generate the docs that come from code, so they cannot drift:

- docs/API.md from the gateway's routes (method, path, first line of the handler's docstring);
- docs/RECOMMENDED_MODELS.md from the curated model list (localdeploy/hub/catalog/curated.json).

    python scripts/gen_docs.py          # write both
    python scripts/gen_docs.py --check  # exit 1 when either is out of date (CI)
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CONFIG_PATH", str(ROOT / "config.example.json"))

GROUPS: List[Tuple[str, str, str]] = [
    ("/v1/", "OpenAI and Anthropic compatible", "Point clients here. Names (`local/coder`) and profile names both work as `model`."),
    ("/api/", "Ollama compatible", "For apps that only speak Ollama: use `http://127.0.0.1:8000` as the Ollama host."),
    ("/hub/", "Hub: models, names, groups, library, discover", "Everything the web UI's pages use."),
    ("/strata/", "Strata", "Strata catalog, downloads, deploys and speed tests (see [STRATA.md](STRATA.md))."),
    ("/system/", "System", "Hardware, fit checks, status, Ollama install."),
    ("/models/", "Model lifecycle (profiles)", "Pull, serve, stop, switch and free memory for profiles."),
    ("/registry/", "Registry", "Installed Ollama models and update checks."),
    ("/benchmark", "Benchmark", "Question sets, runs and report cards."),
    ("/", "Other", ""),
]


def api_markdown() -> str:
    import api_server
    from localdeploy import retired

    rows: Dict[str, List[str]] = {prefix: [] for prefix, _, _ in GROUPS}
    seen = set()
    from localdeploy.utils import iter_routes

    for path, route in iter_routes(api_server.app.routes):
        methods = sorted(m for m in getattr(route, "methods", None) or [] if m not in ("HEAD", "OPTIONS"))
        if not methods or path.startswith(("/ui", "/docs", "/openapi", "/redoc")) or (path, tuple(methods)) in seen:
            continue
        seen.add((path, tuple(methods)))
        doc = inspect.getdoc(getattr(route, "endpoint", None)) or ""
        summary = doc.split("\n\n", 1)[0].replace("\n", " ").replace("|", "\\|")
        instead = next((retired.ROUTES[key] for m in methods if (key := f"{m} {path}") in retired.ROUTES), None)
        if instead:
            summary = f"**Removed in {retired.GONE_IN}.** Use `{instead}`."
        prefix = next(p for p, _, _ in GROUPS if path.startswith(p) or p == "/")
        rows[prefix].append(f"| `{' '.join(methods)}` | `{path}` | {summary} |")
    out = ["# API reference", "",
           "Generated from the gateway's routes by `python scripts/gen_docs.py`; do not edit by hand.",
           "Interactive docs with request schemas: `http://127.0.0.1:8000/docs`. Request options and limits: [API_OPTIONS.md](API_OPTIONS.md).",
           ""]
    for prefix, title, intro in GROUPS:
        if not rows[prefix]:
            continue
        out += [f"## {title}", ""] + ([intro, ""] if intro else []) + ["| Method | Path | What it does |", "| --- | --- | --- |"]
        out += sorted(rows[prefix], key=lambda r: r.split("`")[3]) + [""]
    return "\n".join(out)


USE_CASE_TITLES = {"coding": "Coding agent", "chat": "Chat", "vision": "Vision", "long": "Long documents", "fast": "Fast helper",
                   "embed": "Embeddings", "rerank": "Rerank", "decision": "Decision models"}


def models_markdown() -> str:
    data = json.loads((ROOT / "localdeploy" / "hub" / "catalog" / "curated.json").read_text(encoding="utf-8"))
    models = data["models"]
    out = ["# Recommended models", "",
           f"LocalDeploy's curated list (reviewed {data['reviewed']}), generated from `localdeploy/hub/catalog/curated.json` by "
           "`python scripts/gen_docs.py`. The recommender (`localdeploy recommend <use case>`, or Discover in the UI) ranks these together "
           "with the models on your disk and popular models from the Ollama library, and checks each one against your GPU and RAM "
           "before suggesting it.", ""]
    for use_case, title in USE_CASE_TITLES.items():
        picks = sorted((m for m in models if use_case in m["use_cases"]), key=lambda m: m["use_cases"][use_case])
        if not picks:
            continue
        out += [f"## {title}", "", "| # | Model | Size | Needs | Get it | Measured with LocalDeploy |", "| --- | --- | --- | --- | --- | --- |"]
        for m in picks:
            needs = m.get("needs") or {}
            need = ", ".join(x for x in (f"{needs['min_vram_gb']} GB VRAM" if needs.get("min_vram_gb") else "",
                                         f"{needs['min_ram_gb']} GB RAM" if needs.get("min_ram_gb") else "") if x) or "any GPU or CPU"
            refs = "<br>".join(f"`{v['ref']}` ({v['engine']}, {v['size_gb']} GB)" for v in m["variants"])
            measured = "; ".join(f"{k}: {v}" for k, v in (m.get("measured") or {}).items()) or ""
            size = f"{m['params_b']}B" + (f" ({m['active_params_b']}B active)" if m.get("active_params_b") else "")
            out.append(f"| {m['use_cases'][use_case]} | {m['name']} | {size} | {need} | {refs} | {measured} |")
        out.append("")
    out += ["Get any of them with `localdeploy get <ref> --engine <engine> --use-case <use case>`, or with **Get & run** in Discover.", ""]
    return "\n".join(out)


def main() -> int:
    targets = {ROOT / "docs" / "API.md": api_markdown(), ROOT / "docs" / "RECOMMENDED_MODELS.md": models_markdown()}
    stale = []
    for path, text in targets.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(text, encoding="utf-8", newline="\n")
    if "--check" in sys.argv and stale:
        print("Out of date (run python scripts/gen_docs.py): " + ", ".join(stale))
        return 1
    print("wrote " + ", ".join(stale) if stale else "docs up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

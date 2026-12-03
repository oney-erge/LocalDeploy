"""Fail when a doc names something that does not exist: an API route, a repository file, or a Python module.

    python scripts/check_docs.py

Checked: README.md and docs/*.md (ROADMAP.md is a plan, so it may name things that do not exist yet).
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CONFIG_PATH", str(ROOT / "config.example.json"))

ROUTE_RE = re.compile(r"`(?:(?:GET|POST|DELETE|PUT|PATCH|HEAD)(?:/(?:GET|POST|DELETE))* )?(/(?:v1|api|hub|strata|system|models|registry|benchmark|profiles|health|chat|vision|estimate|rerank)[^`\s]*)`")
FILE_RE = re.compile(r"(?:`|\]\()((?:\.\./)?(?:localdeploy|scripts|docs|tests|web|integrations)/[\w./-]+\.(?:json|py|md|ps1|sh|js|css|html))(?![\w.])")
MODULE_RE = re.compile(r"python(?:\.exe)? -m ([\w.]+)")
SKIP = {"ROADMAP.md"}


def _route_patterns() -> List[re.Pattern]:
    import api_server
    from localdeploy.utils import iter_routes

    out = []
    for path, _route in iter_routes(api_server.app.routes):
        if path:
            out.append(re.compile("^" + re.sub(r"\{[^}]+\}", r"[^/]+", path).replace("[^/]+:path", ".+") + "$"))
    return out


def check() -> List[str]:
    routes = _route_patterns()
    problems = []
    docs = [ROOT / "README.md"] + sorted(p for p in (ROOT / "docs").glob("*.md") if p.name not in SKIP)
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for match in ROUTE_RE.finditer(text):
            raw = match.group(1).split("?")[0].rstrip(".,)")
            brace = re.search(r"\{([^}]*,[^}]*)\}", raw)  # /models/{serve,stop} names several routes
            candidates = [raw.replace(brace.group(0), part) for part in brace.group(1).split(",")] if brace else [raw]
            for path in candidates:
                prefix = path.endswith("/*") or path.count("/") == 1 and not path.endswith("/")
                path = re.sub(r"\{[^}]+\}|<[^>]+>", "x", path[:-2] if path.endswith("/*") else path)
                found = any(r.pattern[1:].startswith(path) for r in routes) if prefix else any(r.match(path) for r in routes)
                if not found:
                    problems.append(f"{doc.name}: route {match.group(1)} does not exist")
        for match in FILE_RE.finditer(text):
            rel = match.group(1)
            base = doc.parent if rel.startswith("../") or doc.parent.name == "docs" and not rel.startswith(("localdeploy", "scripts", "tests", "web", "integrations", "docs")) else ROOT
            if not ((base / rel).exists() or (ROOT / rel.lstrip("./")).exists()):
                problems.append(f"{doc.name}: file {rel} does not exist")
        for match in MODULE_RE.finditer(text):
            module = match.group(1)
            if module in ("pytest", "pip", "venv", "playwright", "http.server") or module.startswith(("pip", "playwright")):
                continue
            if importlib.util.find_spec(module.split(".")[0]) is None or (module.startswith("localdeploy") and importlib.util.find_spec(module) is None):
                problems.append(f"{doc.name}: module {module} does not exist")
    return problems


def main() -> int:
    problems = check()
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)" if problems else "docs are consistent with the code")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

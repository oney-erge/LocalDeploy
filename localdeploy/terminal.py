"""LocalDeploy from the terminal: ``localdeploy <command>``, a client of the running gateway.

    localdeploy status                      what is running, and the memory budget
    localdeploy names                       client-facing names and their deployments
    localdeploy recommend [use-case]        best models for this machine (coding, chat, vision, long, fast, embed, rerank)
    localdeploy pick <use-case>             download, deploy, name and check the best one in one go
    localdeploy search <words> [--source S] search Hugging Face, the Ollama library, LM Studio, Strata, llmfit and the curated list
    localdeploy get <ref> [--engine E]      get & run one model (an Ollama tag, hf:<repo>/<file>, strata:<id>, or an HF repo)
    localdeploy run <name> [prompt]         start a name, or ask it something (streamed)
    localdeploy stop <name>                 stop the deployment behind a name
    localdeploy check <name>                one-minute speed and quality check
    localdeploy library [--unused]          every model on disk
    localdeploy downloads                   the download queue
    localdeploy doctor [--fix ID|all]       configuration problems and fixes

``localdeploy`` with no command starts the gateway itself (cli.py). From a source checkout, run
``python -m localdeploy <command>``, scripts/ld.ps1 or scripts/ld. The gateway must be running.
LOCALDEPLOY_URL overrides the address; API_TOKEN (or the one in .env) is sent when set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

BASE = os.getenv("LOCALDEPLOY_URL", "http://127.0.0.1:8000").rstrip("/")


def _token() -> str:
    if os.getenv("API_TOKEN"):
        return os.environ["API_TOKEN"]
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("API_TOKEN="):
                return line.split("=", 1)[1].strip()
    return ""


def _headers() -> Dict[str, str]:
    token = _token()
    return {"X-API-Token": token} if token else {}


def call(method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 600) -> Dict[str, Any]:
    try:
        resp = requests.request(method, BASE + path, json=body, headers=_headers(), timeout=timeout)
    except requests.ConnectionError:
        sys.exit(f"LocalDeploy is not running at {BASE}. Start it with scripts/start.ps1 (or scripts/start.sh).")
    try:
        data = resp.json()
    except ValueError:
        sys.exit(f"HTTP {resp.status_code}: {resp.text[:300]}")
    if isinstance(data, dict) and data.get("success") is False:
        sys.exit(f"Error: {data.get('error')}")
    return data


def follow(job: Dict[str, Any]) -> Dict[str, Any]:
    """Show a job's progress until it ends."""
    shown = 0
    while True:
        current = call("GET", f"/hub/jobs/{job['id']}")["job"]
        for line in (current.get("log") or [])[shown:]:
            print(f"  {line}")
        shown = len(current.get("log") or [])
        if current["percent"] is not None and current["state"] == "running":
            speed = (current.get("metrics") or {}).get("speed_mb_s")
            print(f"\r  {current['phase'] or ''} {current['percent']:.0f}%{f' {speed} MB/s' if speed else ''}   ", end="", flush=True)
        if current["state"] not in ("queued", "running"):
            print()
            if current["state"] != "done":
                sys.exit(f"{current['label']}: {current['state']} - {current.get('error')}")
            return current.get("result") or {}
        time.sleep(2)


def _dep_for(name: str) -> str:
    names = call("GET", "/hub/deployments")["names"]
    return names.get(name, name)


def cmd_status(_a: argparse.Namespace) -> None:
    data = call("GET", "/hub/running")
    b = data["budget"]
    print(f"VRAM {b['vram_used_mb'] / 1024:.1f}/{b['vram_total_mb'] / 1024:.1f} GB · RAM free {b['ram_available_mb'] / 1024:.1f} GB")
    for r in data["running"]:
        vram = f"{r['vram_mb'] / 1024:.1f} GB" if r.get("vram_mb") else "?"
        print(f"  {r['dep_id']:<44} {r['engine']:<10} VRAM {vram:<8} {'pinned' if r['pinned'] else ''}")
    if not data["running"]:
        print("  nothing loaded")


def cmd_names(_a: argparse.Namespace) -> None:
    data = call("GET", "/hub/deployments")
    deps = {d["id"]: d for d in data["deployments"]}
    for name, dep_id in sorted(data["names"].items()):
        dep = deps.get(dep_id, {})
        state = "running" if dep.get("running") else ""
        print(f"  {name:<24} → {dep_id:<44} {dep.get('engine', '?'):<10} {state}")


def cmd_recommend(a: argparse.Namespace) -> None:
    data = call("GET", f"/hub/recommend?use_case={a.use_case}&prefer={a.prefer}&limit={a.limit}", timeout=900)
    print(f"{data['description']} - {data['hardware'].get('gpu')}, {data['hardware']['vram_mb'] // 1024} GB VRAM, {data['hardware']['ram_mb'] // 1024} GB RAM")
    for p in data["picks"]:
        print(f"  {p['rank']}. {p['variant']['ref']}  [{p['engine']}]")
        print(f"     {p['reason']}")
    better = data.get("better_if_freed")
    if better and not any(p["variant"]["ref"] == better["variant"]["ref"] and not p["fits_now"] for p in data["picks"]):
        print(f"  Better with more memory free: {better['reason']}")
    if data["picks"] and not data["picks"][0]["fits_now"]:
        print("\nClose what you can and ask again: nothing that is fast enough fits next to the programs open now.")
    elif data["picks"]:
        print(f"\nGet the first one:  ld get {data['picks'][0]['variant']['ref']} --engine {data['picks'][0]['engine']} --use-case {a.use_case}")


def cmd_pick(a: argparse.Namespace) -> None:
    out = call("POST", "/hub/pick-best", {"use_case": a.use_case, "prefer": a.prefer, "client_default": a.client})
    result = follow(out["job"])
    print(f"Ready: {', '.join(result.get('names') or [])} → {result.get('deployment')}")
    _print_check(result.get("quickcheck") or {})


def _print_check(check: Dict[str, Any]) -> None:
    if not check:
        return
    parts = [f"{k} {check[k]}" for k in ("decode_tps", "prefill_tps", "quality", "items_per_s") if check.get(k) is not None]
    print("Quick check: " + ", ".join(parts))


def cmd_search(a: argparse.Namespace) -> None:
    query = " ".join(a.words)
    params = f"q={requests.utils.quote(query)}&limit={a.limit}" + (f"&source={a.source}" if a.source else "") + (f"&use_case={a.use_case}" if a.use_case else "")
    data = call("GET", f"/hub/discover?{params}", timeout=300)
    for c in data["results"]:
        size = f"{c['params_b']}B" if c.get("params_b") else ""
        print(f"  {c['source']:<12} {c['key']:<48} {size:<8} {','.join(c.get('capabilities') or [])}")
    for source, error in (data.get("errors") or {}).items():
        print(f"  ({source} unavailable: {error})")


def cmd_get(a: argparse.Namespace) -> None:
    out = call("POST", "/hub/get-and-run", {"ref": a.ref, "engine": a.engine, "use_case": a.use_case, "name": a.name,
                                             "context": a.context, "check": not a.no_check})
    result = follow(out["job"])
    print(f"Ready: {', '.join(result.get('names') or [])} → {result.get('deployment')}")
    _print_check(result.get("quickcheck") or {})


def cmd_run(a: argparse.Namespace) -> None:
    if not a.prompt:
        dep = _dep_for(a.name)
        follow(call("POST", f"/hub/deployments/{dep}/start")["job"])
        print(f"{a.name} is running.")
        return
    body = {"model": a.name, "stream": True, "messages": [{"role": "user", "content": " ".join(a.prompt)}]}
    with requests.post(f"{BASE}/v1/chat/completions", json=body, headers=_headers(), stream=True, timeout=(10, 7200)) as resp:
        if not resp.ok:
            sys.exit(f"HTTP {resp.status_code}: {resp.text[:300]}")
        for line in resp.iter_lines():
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                delta = json.loads(line[5:])["choices"][0].get("delta") or {}
            except (ValueError, IndexError, KeyError):
                continue
            print(delta.get("content") or "", end="", flush=True)
    print()


def cmd_stop(a: argparse.Namespace) -> None:
    print(call("POST", f"/hub/deployments/{_dep_for(a.name)}/stop").get("stopped"), "stopped")


def cmd_check(a: argparse.Namespace) -> None:
    _print_check(follow(call("POST", f"/hub/quickcheck/{_dep_for(a.name)}")["job"]))


def cmd_library(a: argparse.Namespace) -> None:
    data = call("GET", "/hub/library", timeout=300)
    for item in sorted(data["items"], key=lambda i: -(i.get("size_bytes") or 0)):
        if a.unused and not item.get("unused"):
            continue
        used = ", ".join(item.get("used_by") or []) or "unused"
        print(f"  {item['store']:<18} {item['name'][:46]:<46} {item.get('size_bytes', 0) / 1e9:7.1f} GB  {used[:50]}")
    print(f"Total {data['summary']['total_bytes'] / 1e9:.0f} GB")


def cmd_downloads(_a: argparse.Namespace) -> None:
    for d in call("GET", "/hub/downloads")["downloads"]:
        pct = (d.get("progress") or {}).get("percent")
        print(f"  {d['id']}  {d['status']:<9} {d['kind']:<8} {d['ref']}  {f'{pct:.0f}%' if pct is not None else ''}")


def cmd_doctor(a: argparse.Namespace) -> None:
    data = call("GET", "/hub/doctor")
    issues = data["issues"]
    for issue in issues:
        fix = f"  (fix: ld doctor --fix {issue['fix']['id']})" if issue.get("fix") else ""
        print(f"  [{issue['severity']}] {issue['title']}{fix}")
    if not issues:
        print("  No issues found.")
    targets = [i["fix"]["id"] for i in issues if i.get("fix")] if a.fix == "all" else ([a.fix] if a.fix else [])
    for fix in targets:
        print(f"applying {fix}:", json.dumps(call("POST", "/hub/doctor/fix", {"fix": fix}).get("result"))[:300])


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(prog="localdeploy", description="LocalDeploy from the terminal (the gateway must be running).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", aliases=["ps"]).set_defaults(fn=cmd_status)
    sub.add_parser("names").set_defaults(fn=cmd_names)
    p = sub.add_parser("recommend")
    p.add_argument("use_case", nargs="?", default="coding")
    p.add_argument("--prefer", default="balanced", choices=["balanced", "quality", "speed"])
    p.add_argument("--limit", type=int, default=3)
    p.set_defaults(fn=cmd_recommend)
    p = sub.add_parser("pick")
    p.add_argument("use_case")
    p.add_argument("--prefer", default="balanced", choices=["balanced", "quality", "speed"])
    p.add_argument("--client", help="also make the name this client's default (kilo, opencode, ...)")
    p.set_defaults(fn=cmd_pick)
    p = sub.add_parser("search")
    p.add_argument("words", nargs="*")
    p.add_argument("--source")
    p.add_argument("--use-case")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_search)
    p = sub.add_parser("get")
    p.add_argument("ref")
    p.add_argument("--engine", default="ollama")
    p.add_argument("--use-case", default="chat")
    p.add_argument("--name")
    p.add_argument("--context", type=int)
    p.add_argument("--no-check", action="store_true")
    p.set_defaults(fn=cmd_get)
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("prompt", nargs="*")
    p.set_defaults(fn=cmd_run)
    for name, fn in (("stop", cmd_stop), ("check", cmd_check)):
        p = sub.add_parser(name)
        p.add_argument("name")
        p.set_defaults(fn=fn)
    p = sub.add_parser("library")
    p.add_argument("--unused", action="store_true")
    p.set_defaults(fn=cmd_library)
    sub.add_parser("downloads").set_defaults(fn=cmd_downloads)
    p = sub.add_parser("doctor")
    p.add_argument("--fix")
    p.set_defaults(fn=cmd_doctor)
    args = parser.parse_args(argv)
    args.fn(args)


COMMANDS = {"status", "ps", "names", "recommend", "pick", "search", "get", "run", "stop", "check", "library",
            "downloads", "doctor"}

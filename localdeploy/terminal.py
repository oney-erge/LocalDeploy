"""LocalDeploy from the terminal: ``localdeploy <command>``, a client of the running gateway.

    localdeploy status                      what is running, and the memory budget
    localdeploy names                       client-facing names and their deployments
    localdeploy recommend [use-case]        best models for this machine (coding, chat, vision, long, fast, embed, rerank, decision)
    localdeploy pick <use-case>             download, deploy, name and check the best one in one go
    localdeploy search <words> [--source S] search Hugging Face, the Ollama library, LM Studio, Strata, llmfit and the curated list
    localdeploy get <ref> [--engine E]      get & run one model (an Ollama tag, hf:<repo>/<file>, strata:<id>, or an HF repo)
    localdeploy run <name> [prompt]         start a name, or ask it something (streamed)
    localdeploy stop <name>                 stop the deployment behind a name
    localdeploy check <name>                one-minute speed and quality check
    localdeploy connect <app> [--model N]   use your models in claude, codex, opencode, kilo or continue
    localdeploy library [--unused]          every model on disk
    localdeploy downloads                   the download queue
    localdeploy doctor [--fix ID|all]       configuration problems and fixes

Every command takes ``--json``: the gateway's answer on stdout for a script or an agent, progress on stderr. A failure
is one line on stderr and exit code 1. ``localdeploy`` with no command starts the gateway itself (cli.py). The gateway
must be running; its address and token are looked up (discovery.py), and LOCALDEPLOY_URL and API_TOKEN override them.

A command is a function that returns the answer and one that prints it, so --json needs no code of its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Dict, NamedTuple, NoReturn, Optional

import requests

from . import discovery
from .machine import loopback


class Command(NamedTuple):
    help: str
    fetch: Callable[[argparse.Namespace], Any]
    show: Callable[[Any, argparse.Namespace], None]
    arguments: tuple = ()  # (flags, options) for argparse
    passes_on: bool = False  # what follows a "--" belongs to another program (a.rest)


def fail(message: str) -> NoReturn:
    sys.exit(f"Error: {message}")


def _reason(resp: requests.Response) -> str:
    """The gateway's own words, whichever of its answer shapes they come in."""
    try:
        data = resp.json()
    except ValueError:
        return resp.text.strip()[:300]
    found = (data.get("error") or data.get("detail")) if isinstance(data, dict) else data
    return str(found.get("message") or found) if isinstance(found, dict) else str(found)


def _gateway() -> discovery.Connection:
    """The gateway to call. An address nothing wrote down is a guess, and the program there may be another one, or one
    that never answers: ask it who it is before trusting it."""
    where = discovery.connect()
    if where.found:
        return where
    start = "Start it with `localdeploy` in another terminal (or run.bat / run.sh in a source checkout)."
    try:
        known = loopback.get(f"{where.url}/health", timeout=3).json().get("server") == "ok"
    except requests.ConnectionError:
        fail(f"LocalDeploy is not running at {where.url}. {start}")
    except (requests.RequestException, ValueError, AttributeError):
        known = False
    if not known:
        fail(f"LocalDeploy is not running: another program answers at {where.url}. {start}")
    return where


def send(method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: Any = 600, **options: Any) -> requests.Response:
    where = _gateway()
    try:
        resp = requests.request(method, where.url + path, json=body, timeout=timeout,
                                headers={"X-API-Token": where.token} if where.token else {}, **options)
    except requests.ConnectionError:
        fail(f"LocalDeploy at {where.url} stopped answering.")
    except requests.Timeout:
        fail(f"LocalDeploy at {where.url} did not answer in time.")
    if resp.status_code in (401, 403):
        fail(f"LocalDeploy at {where.url} asks for its API token. Set API_TOKEN to the token it was started with.")
    if resp.status_code == 404 and _reason(resp) == "Not Found":
        fail(f"LocalDeploy at {where.url} does not know this command. It is probably another version: update it, or stop it and "
             "start this one.")
    if not resp.ok:
        fail(f"{_reason(resp)} (HTTP {resp.status_code})")
    return resp


def call(method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 600) -> Dict[str, Any]:
    resp = send(method, path, body, timeout)
    data = resp.json()
    if data.get("success") is False:
        fail(_reason(resp))
    return data


def follow(job: Dict[str, Any]) -> Dict[str, Any]:
    """Show a job's progress on stderr until it ends, and return its result."""
    import time

    def tell(text: str, **options: Any) -> None:
        print(text, file=sys.stderr, flush=True, **options)

    shown = 0
    while True:
        current = call("GET", f"/hub/jobs/{job['id']}")["job"]
        for line in (current.get("log") or [])[shown:]:
            tell(f"  {line}")
        shown = len(current.get("log") or [])
        running = current["state"] in ("queued", "running")
        if running and current["percent"] is not None and sys.stderr.isatty():
            speed = (current.get("metrics") or {}).get("speed_mb_s")
            tell(f"\r  {current['phase'] or ''} {current['percent']:.0f}%{f' {speed} MB/s' if speed else ''}   ", end="")
        if not running:
            if sys.stderr.isatty():
                tell("")
            if current["state"] != "done":
                fail(f"{current['label']}: {current['state']}. {current.get('error') or ''}".strip())
            return current.get("result") or {}
        time.sleep(1.0)


def _gb(mb: Any) -> str:
    return f"{mb / 1024:.1f} GB" if mb is not None else "?"


def _deployment(name: str) -> str:
    data = call("GET", "/hub/deployments")
    known = data["names"].get(name) or (name if any(d["id"] == name for d in data["deployments"]) else None)
    if not known:
        fail(f"No name or deployment '{name}'. Names: {', '.join(sorted(data['names'])) or 'none yet'}")
    return known


# --- what each command prints ------------------------------------------------------------------------

def show_status(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    budget = data["budget"]
    # A machine without a separate GPU memory (no GPU, or Apple's unified memory) has no VRAM figure to show.
    vram = f"VRAM {_gb(budget.get('vram_used_mb'))} of {_gb(budget['vram_total_mb'])} used; " if budget.get("vram_total_mb") else ""
    print(f"{vram}RAM {_gb(budget.get('ram_available_mb'))} free")
    for r in data["running"]:
        print(f"  {r['dep_id']:<44} {r['engine']:<10} VRAM {_gb(r['vram_mb']):<8} {'pinned' if r['pinned'] else ''}".rstrip())
    if not data["running"]:
        print("  nothing loaded")


def show_names(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    deps = {d["id"]: d for d in data["deployments"]}
    for name, dep_id in sorted(data["names"].items()):
        dep = deps.get(dep_id, {})
        print(f"  {name:<24} -> {dep_id:<44} {dep.get('engine', '?'):<10} {'running' if dep.get('running') else ''}".rstrip())
    if not data["names"]:
        print("  no names yet: localdeploy pick chat")


def show_recommend(data: Dict[str, Any], a: argparse.Namespace) -> None:
    hw = data["hardware"]
    gpu = f"{hw['gpu']}, {hw['vram_mb'] // 1024} GB VRAM" if hw.get("gpu") else "no GPU"
    print(f"{data['description']} - {gpu}, {hw['ram_mb'] // 1024} GB RAM")
    picks, better = data["picks"], data.get("better_if_freed")
    for p in picks:
        print(f"  {p['rank']}. {p['variant']['ref']}  [{p['engine']}]")
        print(f"     {p['reason']}")
    if better and not any(p["variant"]["ref"] == better["variant"]["ref"] and not p["fits_now"] for p in picks):
        print(f"  Better with more memory free: {better['reason']}")
    if not picks:
        print("  No model fits this machine for this use case.")
    elif not picks[0]["fits_now"]:
        print("\nClose what you can and ask again: nothing that is fast enough fits next to the programs open now.")
    else:
        print(f"\nGet the first one:  localdeploy get {picks[0]['variant']['ref']} --engine {picks[0]['engine']} --use-case {a.use_case}")


def show_check(check: Dict[str, Any], _a: argparse.Namespace) -> None:
    parts = [f"{k} {check[k]}" for k in ("decode_tps", "prefill_tps", "quality", "items_per_s") if check.get(k) is not None]
    if parts:
        print("Quick check: " + ", ".join(parts))


def show_ready(result: Dict[str, Any], a: argparse.Namespace) -> None:
    print(f"Ready: {', '.join(result.get('names') or [])} -> {result.get('deployment')}")
    show_check(result.get("quickcheck") or {}, a)


def show_search(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    for c in data["results"]:
        size = f"{c['params_b']}B" if c.get("params_b") else ""
        print(f"  {c['source']:<12} {c['key']:<48} {size:<8} {','.join(c.get('capabilities') or [])}".rstrip())
    for source, error in (data.get("errors") or {}).items():
        print(f"  ({source} unavailable: {error})")


def show_library(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    for item in data["items"]:
        used = ", ".join(item.get("used_by") or []) or "unused"
        print(f"  {item['store']:<18} {item['name'][:46]:<46} {(item.get('size_bytes') or 0) / 1e9:7.1f} GB  {used[:50]}")
    print(f"Total {data['summary']['total_bytes'] / 1e9:.0f} GB")


def show_downloads(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    for d in data["downloads"]:
        pct = (d.get("progress") or {}).get("percent")
        print(f"  {d['id']}  {d['status']:<9} {d['kind']:<8} {d['ref']}  {f'{pct:.0f}%' if pct is not None else ''}".rstrip())
    if not data["downloads"]:
        print("  no downloads")


def show_doctor(data: Dict[str, Any], _a: argparse.Namespace) -> None:
    for issue in data["issues"]:
        fix = f"  (fix: localdeploy doctor --fix {issue['fix']['id']})" if issue.get("fix") else ""
        print(f"  [{issue['severity']}] {issue['title']}{fix}")
    if not data["issues"]:
        print("  No issues found.")
    for fix, result in (data.get("applied") or {}).items():
        print(f"Applied {fix}: {json.dumps(result)[:300]}")


# --- what each command asks for -------------------------------------------------------------------

def fetch_library(a: argparse.Namespace) -> Dict[str, Any]:
    data = call("GET", "/hub/library", timeout=300)
    items = [i for i in data["items"] if i.get("unused") or not a.unused]
    return {**data, "items": sorted(items, key=lambda i: -(i.get("size_bytes") or 0))}


def fetch_search(a: argparse.Namespace) -> Dict[str, Any]:
    wanted = {"q": " ".join(a.words), "limit": a.limit, "source": a.source, "use_case": a.use_case}
    return call("GET", "/hub/discover?" + requests.compat.urlencode({k: v for k, v in wanted.items() if v is not None}), timeout=300)


def fetch_doctor(a: argparse.Namespace) -> Dict[str, Any]:
    data = call("GET", "/hub/doctor")
    fixes = [i["fix"]["id"] for i in data["issues"] if i.get("fix")] if a.fix == "all" else [a.fix] if a.fix else []
    return {**data, "applied": {fix: call("POST", "/hub/doctor/fix", {"fix": fix}).get("result") for fix in fixes}}


def fetch_get(a: argparse.Namespace) -> Dict[str, Any]:
    return follow(call("POST", "/hub/get-and-run", {
        "ref": a.ref, "engine": a.engine, "use_case": a.use_case, "name": a.name, "context": a.context, "check": not a.no_check})["job"])


def fetch_run(a: argparse.Namespace) -> Dict[str, Any]:
    if not a.prompt:
        dep = _deployment(a.name)
        follow(call("POST", f"/hub/deployments/{dep}/start")["job"])
        return {"name": a.name, "deployment": dep, "running": True}
    body = {"model": a.name, "messages": [{"role": "user", "content": " ".join(a.prompt)}]}
    if a.json:
        return call("POST", "/v1/chat/completions", body, timeout=7200)
    # An answer is printed as it is written, so this is the one command that prints while it fetches.
    with send("POST", "/v1/chat/completions", {**body, "stream": True}, timeout=(10, 7200), stream=True) as resp:
        for line in resp.iter_lines():
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                part = json.loads(line[5:])
            except ValueError:
                continue
            if part.get("error"):
                fail(str(part["error"].get("message") if isinstance(part["error"], dict) else part["error"]))
            delta = ((part.get("choices") or [{}])[0].get("delta") or {}).get("content")
            print(delta or "", end="", flush=True)
    print()
    return {}


_APP_IDS = {"claude": "claude-code"}  # the other names are the ids of the Clients page


def fetch_connect(a: argparse.Namespace) -> Dict[str, Any]:
    return call("POST", f"/hub/clients/{_APP_IDS.get(a.app, a.app)}/configure", {"default": a.model})


def show_connect(result: Dict[str, Any], a: argparse.Namespace) -> None:
    from .hub import sessions

    app_id = _APP_IDS.get(a.app, a.app)
    if app_id not in sessions.APPS:
        print(f"{a.app} has {len(result.get('models') or [])} LocalDeploy model(s){': ' + str(result['default']) if result.get('default') else ''}.")
        print(f"Written to {result.get('path')}" + (f" (backup: {result['backup']})" if result.get("backup") else "") + ". Restart it to see them.")
        return
    where, title = _gateway(), sessions.APPS[app_id].title
    print(f"Starting {title} with {result['model']} ({int(result['context']):,} tokens of context), for this session only.", file=sys.stderr)
    if result.get("note"):
        print(f"Note: {result['note']}", file=sys.stderr)
    try:
        command, env = sessions.start(app_id, where.url, result, where.token, a.rest)
    except FileNotFoundError as exc:
        fail(f"{exc} Once it is, run this again.")
    import subprocess

    try:
        sys.exit(subprocess.run(command, env=env).returncode)
    except KeyboardInterrupt:  # Ctrl+C belongs to the app; it has ended by now
        sys.exit(130)


def _option(*flags: str, **settings: Any) -> tuple:
    return flags, settings


_PREFER = _option("--prefer", default="balanced", choices=["balanced", "quality", "speed"])
_NAME = _option("name")

_COMMANDS: Dict[str, Command] = {
    "status": Command("what is running, and the memory budget", lambda a: call("GET", "/hub/running"), show_status),
    "names": Command("client-facing names and their deployments", lambda a: call("GET", "/hub/deployments"), show_names),
    "recommend": Command(
        "the best models for this machine", lambda a: call("GET", f"/hub/recommend?use_case={a.use_case}&prefer={a.prefer}&limit={a.limit}", timeout=900),
        show_recommend, (_option("use_case", nargs="?", default="coding"), _PREFER, _option("--limit", type=int, default=3))),
    "pick": Command(
        "download, deploy, name and check the best one",
        lambda a: follow(call("POST", "/hub/pick-best", {"use_case": a.use_case, "prefer": a.prefer, "client_default": a.client})["job"]),
        show_ready, (_option("use_case"), _PREFER, _option("--client", help="also make the name this client's default (kilo, opencode, ...)"))),
    "search": Command("search every catalog", fetch_search, show_search, (
        _option("words", nargs="*"), _option("--source"), _option("--use-case"), _option("--limit", type=int, default=20))),
    "get": Command("download, deploy and start one model", fetch_get, show_ready, (
        _option("ref"), _option("--engine", default="ollama"), _option("--use-case", default="chat"), _option("--name"),
        _option("--context", type=int), _option("--no-check", action="store_true"))),
    "run": Command("start a name, or ask it something", fetch_run,
                   lambda data, a: print(f"{a.name} is running.") if data.get("running") else None,
                   (_NAME, _option("prompt", nargs="*"))),
    "stop": Command("stop the deployment behind a name", lambda a: call("POST", f"/hub/deployments/{_deployment(a.name)}/stop"),
                    lambda data, a: print(data.get("stopped"), "stopped"), (_NAME,)),
    "check": Command("one-minute speed and quality check", lambda a: follow(call("POST", f"/hub/quickcheck/{_deployment(a.name)}")["job"]),
                     show_check, (_NAME,)),
    "connect": Command(
        "use your models in a coding agent: starts Claude Code or Codex with them, or adds them to OpenCode, Kilo Code or Continue",
        fetch_connect, show_connect,
        (_option("app", choices=["claude", "codex", "opencode", "kilo", "continue"]),
         _option("--model", metavar="NAME", help="the name to use, such as local/coder")), passes_on=True),
    "library": Command("every model on disk", fetch_library, show_library, (_option("--unused", action="store_true"),)),
    "downloads": Command("the download queue", lambda a: call("GET", "/hub/downloads"), show_downloads),
    "doctor": Command("configuration problems and fixes", fetch_doctor, show_doctor, (_option("--fix", help="a fix's id, or all"),)),
}
_ALIASES = {"ps": "status"}
COMMANDS = {*_COMMANDS, *_ALIASES}


def main(argv: Optional[list] = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        # A pipe on Windows has the old code page, which ended a command with UnicodeEncodeError at the first model name
        # or answer outside it. Other programs read UTF-8; a terminal keeps its own encoding.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace", **({} if stream.isatty() else {"encoding": "utf-8"}))
    parser = argparse.ArgumentParser(prog="localdeploy", description="LocalDeploy from the terminal (the gateway must be running).")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, command in _COMMANDS.items():
        p = sub.add_parser(name, help=command.help, description=command.help, aliases=[k for k, v in _ALIASES.items() if v == name])
        for flags, settings in command.arguments:
            p.add_argument(*flags, **settings)
        p.add_argument("--json", action="store_true", help="print the gateway's answer as JSON")
        if command.passes_on:
            p.epilog = f'What follows a "--" goes to the app: localdeploy {name} claude -- -p "Reply with OK"'
    argv = sys.argv[1:] if argv is None else list(argv)
    rest: list = []
    if "--" in argv and argv[0] in _COMMANDS and _COMMANDS[argv[0]].passes_on:
        argv, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = parser.parse_args(argv)
    a.rest = rest
    command = _COMMANDS[_ALIASES.get(a.command, a.command)]
    data = command.fetch(a)
    if a.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        command.show(data, a)

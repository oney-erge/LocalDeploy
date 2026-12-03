"""End-to-end checks for a deployed Strata model, the way a coding agent (Kilo Code) uses it.

    python scripts/strata_e2e.py                       # direct Strata API, all checks
    python scripts/strata_e2e.py --only stream,tools   # a subset
    python scripts/strata_e2e.py --gateway             # also through LocalDeploy (port 8000, profile name)

Checks (each records pass/fail, timings and the evidence it judged on):
  models      /v1/models lists the loaded model and its context
  chat        non-streamed answer, reasoning kept separate (reasoning_content)
  stream      streamed reasoning + answer, finish_reason, usage, time to first token, decode tok/s
  tools       a tool call that names an offered tool with valid JSON arguments (streamed and not)
  repo_edit   an agent loop that reads, edits and tests a small buggy repository until the tests pass
  anthropic   /v1/messages with a tool (Claude-style clients)
  gateway     the same stream + tool call through LocalDeploy's /v1 (profile name as model)
  long        long-context speed + needle retrieval (localdeploy.strata.bench), then a soak of repeated turns
Writes reports/strata-e2e-<time>.json. Exit code 0 only if every selected check passed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

from localdeploy.backends.strata import iter_sse  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List the files in the repository.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Replace the whole content of a file in the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                                                     "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the repository's tests and return their output.",
                                      "parameters": {"type": "object", "properties": {}, "required": []}}},
]

BUGGY_REPO = {
    "inventory.py": (
        "def total_value(items):\n"
        "    \"\"\"Sum of price * quantity over all items.\"\"\"\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item['price'] + item['quantity']\n"
        "    return total\n\n\n"
        "def restock(items, name, amount):\n"
        "    \"\"\"Add `amount` to the quantity of the item called `name`; return the new quantity.\"\"\"\n"
        "    for item in items:\n"
        "        if item['name'] == name:\n"
        "            item['quantity'] = amount\n"
        "            return item['quantity']\n"
        "    raise KeyError(name)\n"
    ),
    "test_inventory.py": (
        "from inventory import restock, total_value\n\n"
        "ITEMS = [{'name': 'bolt', 'price': 2, 'quantity': 10}, {'name': 'nut', 'price': 1, 'quantity': 5}]\n\n"
        "def test_total_value():\n"
        "    assert total_value([dict(i) for i in ITEMS]) == 25\n\n"
        "def test_restock_adds():\n"
        "    items = [dict(i) for i in ITEMS]\n"
        "    assert restock(items, 'nut', 3) == 8\n\n"
        "if __name__ == '__main__':\n"
        "    test_total_value(); test_restock_adds(); print('ALL TESTS PASSED')\n"
    ),
}


class Client:
    def __init__(self, base: str, model: Optional[str], key: str = "", timeout: int = 3600) -> None:
        self.base = base.rstrip("/")
        self.key = key
        self.timeout = timeout
        self.model = model or self.get("/models")["data"][0]["id"]

    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def get(self, path: str) -> Dict[str, Any]:
        response = requests.get(self.base + path, headers=self.headers(), timeout=30)
        response.raise_for_status()
        return response.json()

    def chat(self, messages: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
        body = {"model": self.model, "messages": messages, **extra}
        response = requests.post(self.base + "/chat/completions", json=body, headers=self.headers(), timeout=(10, self.timeout))
        if not response.ok:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        return response.json()

    def stream(self, messages: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
        """Stream one turn and reassemble it (content, reasoning, tool calls) with timing."""
        body = {"model": self.model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **extra}
        started = time.perf_counter()
        first = None
        content, reasoning, calls, usage, finish, chunks = [], [], {}, {}, None, 0
        with requests.post(self.base + "/chat/completions", json=body, headers=self.headers(), stream=True, timeout=(10, self.timeout)) as response:
            if not response.ok:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            for event in iter_sse(response):
                if event.get("error"):
                    raise RuntimeError(f"stream error: {event['error']}")
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content") or delta.get("content") or delta.get("tool_calls"):
                        first = first or time.perf_counter()
                        chunks += 1
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if delta.get("content"):
                        content.append(delta["content"])
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(call.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        slot["id"] = call.get("id") or slot["id"]
                        function = call.get("function") or {}
                        slot["name"] += function.get("name") or ""
                        slot["arguments"] += function.get("arguments") or ""
                    finish = choice.get("finish_reason") or finish
        ended = time.perf_counter()
        first = first or ended
        completion = usage.get("completion_tokens")
        return {
            "content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": [calls[i] for i in sorted(calls)],
            "finish_reason": finish, "usage": usage, "chunks": chunks, "ttft_s": round(first - started, 2), "total_s": round(ended - started, 2),
            "decode_tok_s": round((completion - 1) / max(ended - first, 1e-6), 1) if completion and completion > 1 else None,
        }


def run_repo_tests(repo: Path) -> subprocess.CompletedProcess:
    """Run the throwaway repository's tests. -E -s (no env vars, no user site) but not -I: since Python 3.11
    -I also drops the script's folder from sys.path, so `from inventory import ...` could never work."""
    return subprocess.run([sys.executable, "-E", "-s", "test_inventory.py"], cwd=repo, capture_output=True, text=True, timeout=60)


def valid_tool_call(name: str, arguments: str) -> bool:
    """A protocol-level check: the call names an offered tool and its arguments are a JSON object with the
    tool's required fields. Which tool the model picks first is its own planning choice, not a protocol fault."""
    spec = next((t["function"] for t in TOOLS if t["function"]["name"] == name), None)
    if spec is None:
        return False
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return False
    return isinstance(args, dict) and all(key in args for key in spec["parameters"].get("required", []))


def run_tool(repo: Path, name: str, args: Dict[str, Any]) -> str:
    """Execute one tool call inside the throwaway repository (never outside it)."""
    def inside(rel: str) -> Path:
        path = (repo / rel).resolve()
        if repo.resolve() not in path.parents and path != repo.resolve():
            raise ValueError(f"path escapes the repository: {rel}")
        return path

    if name == "list_files":
        return "\n".join(sorted(p.name for p in repo.iterdir() if p.is_file()))
    if name == "read_file":
        return inside(args["path"]).read_text(encoding="utf-8")
    if name == "write_file":
        inside(args["path"]).write_text(args["content"], encoding="utf-8")
        return f"wrote {args['path']} ({len(args['content'])} chars)"
    if name == "run_tests":
        done = run_repo_tests(repo)
        return (done.stdout + done.stderr)[-3000:] or f"exit code {done.returncode}"
    return f"unknown tool {name}"


# ------------------------------------------------------------------ checks ---

def check_models(c: Client, _a: argparse.Namespace) -> Dict[str, Any]:
    data = c.get("/models")["data"]
    first = data[0]
    context = first.get("context_length") or first.get("max_model_len") or (first.get("meta") or {}).get("n_ctx")
    return {"ok": bool(first.get("id")), "model": first.get("id"), "context": context}


def check_chat(c: Client, _a: argparse.Namespace) -> Dict[str, Any]:
    started = time.perf_counter()
    data = c.chat([{"role": "user", "content": "What is 17 * 23? Reply with just the number."}], max_tokens=4096)
    message = data["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    return {"ok": "391" in content, "answer": content[:80], "reasoning_chars": len(message.get("reasoning_content") or ""),
            "seconds": round(time.perf_counter() - started, 1), "usage": data.get("usage")}


def check_stream(c: Client, _a: argparse.Namespace) -> Dict[str, Any]:
    result = c.stream([{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, with a docstring."}],
                      max_tokens=2048)
    ok = bool(result["content"]) and result["finish_reason"] in {"stop", "length"} and "def " in result["content"]
    return {"ok": ok, "reasoning_streamed": bool(result["reasoning"]), **{k: result[k] for k in ("finish_reason", "ttft_s", "total_s", "decode_tok_s", "chunks", "usage")}}


def check_tools(c: Client, _a: argparse.Namespace) -> Dict[str, Any]:
    prompt = [{"role": "system", "content": "You are a coding agent. Use the tools; do not guess file contents."},
              {"role": "user", "content": "Read the file inventory.py."}]
    plain = c.chat(prompt, tools=TOOLS, max_tokens=4096)
    choice = plain["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    plain_ok = (bool(calls) and choice.get("finish_reason") == "tool_calls"
                and all(valid_tool_call(call["function"]["name"], call["function"]["arguments"]) for call in calls))
    streamed = c.stream(prompt, tools=TOOLS, max_tokens=4096)
    s_calls = streamed["tool_calls"]
    stream_ok = (bool(s_calls) and streamed["finish_reason"] == "tool_calls"
                 and all(call["id"] and valid_tool_call(call["name"], call["arguments"]) for call in s_calls))
    return {"ok": plain_ok and stream_ok, "non_stream_call": calls[0]["function"] if calls else None,
            "stream_call": s_calls[0] if s_calls else None, "stream_finish": streamed["finish_reason"],
            "picked_read_file": [bool(calls) and calls[0]["function"]["name"] == "read_file",
                                 bool(s_calls) and s_calls[0]["name"] == "read_file"]}


def check_repo_edit(c: Client, a: argparse.Namespace) -> Dict[str, Any]:
    repo = Path(tempfile.mkdtemp(prefix="strata-e2e-repo-"))
    for name, text in BUGGY_REPO.items():
        (repo / name).write_text(text, encoding="utf-8")
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent working in a small Python repository. Use the tools to inspect files, "
                                      "fix bugs with write_file (always write the complete file), and run_tests to verify. "
                                      "Stop when the tests pass and say DONE."},
        {"role": "user", "content": "The tests in this repository fail. Find and fix the bugs in inventory.py (do not change the tests)."},
    ]
    steps, trace, passed = 0, [], False
    started = time.perf_counter()
    while steps < a.max_steps:
        steps += 1
        turn = c.stream(messages, tools=TOOLS, max_tokens=16384)
        calls = turn["tool_calls"]
        assistant: Dict[str, Any] = {"role": "assistant", "content": turn["content"] or None}
        if calls:
            assistant["tool_calls"] = [{"id": call["id"] or f"call_{steps}_{i}", "type": "function",
                                        "function": {"name": call["name"], "arguments": call["arguments"]}} for i, call in enumerate(calls)]
        messages.append(assistant)
        if not calls:
            trace.append({"step": steps, "text": (turn["content"] or "")[:120]})
            break
        for call in assistant["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                output = run_tool(repo, name, args)
            except Exception as exc:  # noqa: BLE001 - the model sees the error, as in a real agent
                args, output = {}, f"error: {exc}"
            if name == "run_tests" and "ALL TESTS PASSED" in output:
                passed = True
            trace.append({"step": steps, "tool": name, "args": {k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v) for k, v in args.items()},
                          "result": output[:120], "decode_tok_s": turn["decode_tok_s"]})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
    final = run_repo_tests(repo)
    tests_pass = "ALL TESTS PASSED" in final.stdout
    tests_untouched = (repo / "test_inventory.py").read_text(encoding="utf-8") == BUGGY_REPO["test_inventory.py"]
    return {"ok": tests_pass and tests_untouched, "steps": steps, "model_ran_tests_green": passed, "tests_pass": tests_pass,
            "tests_untouched": tests_untouched, "seconds": round(time.perf_counter() - started, 1), "repo": str(repo), "trace": trace}


def check_anthropic(c: Client, _a: argparse.Namespace) -> Dict[str, Any]:
    root = c.base[:-3] if c.base.endswith("/v1") else c.base
    body = {"model": c.model, "max_tokens": 4096,
            "tools": [{"name": "read_file", "description": "Read a file.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}],
            "messages": [{"role": "user", "content": "Use the read_file tool to open README.md."}]}
    headers = {"anthropic-version": "2023-06-01", **({"x-api-key": c.key} if c.key else {})}
    response = requests.post(root + "/v1/messages", json=body, headers=headers, timeout=(10, c.timeout))
    data = response.json()
    uses = [b for b in data.get("content", []) if b.get("type") == "tool_use"]
    return {"ok": response.ok and bool(uses) and uses[0]["input"].get("path") == "README.md", "stop_reason": data.get("stop_reason"),
            "tool_use": uses[0] if uses else None, "status": response.status_code}


def check_gateway(_c: Client, a: argparse.Namespace) -> Dict[str, Any]:
    token = next((ln.strip().split("=", 1)[1] for ln in open(APP_DIR / ".env", encoding="utf-8") if ln.startswith("API_TOKEN=")), "")
    g = Client(a.gateway_url, a.profile, token)
    streamed = g.stream([{"role": "user", "content": "Say hello in five words."}], max_tokens=2048)
    tool = g.stream([{"role": "user", "content": "Read the file inventory.py."}], tools=TOOLS, max_tokens=4096)
    return {"ok": bool(streamed["content"]) and bool(tool["tool_calls"])
                  and all(valid_tool_call(call["name"], call["arguments"]) for call in tool["tool_calls"]),
            "stream_answer": streamed["content"][:80], "tool_call": tool["tool_calls"][:1], "ttft_s": streamed["ttft_s"]}


def check_long(c: Client, a: argparse.Namespace) -> Dict[str, Any]:
    from localdeploy.control import strata as routes
    from localdeploy.strata import bench, monitor

    name, profile, error = routes._pick(a.profile)
    if error:
        return {"ok": False, "error": error}
    contexts = [int(x) for x in a.contexts.split(",")]
    report = bench.run_speed(None, name, profile, contexts=contexts, max_tokens=256, needle=True)
    s = report["summary"]
    soak = []
    ram0 = monitor.ram_live().get("used_gb")
    for i in range(a.soak):
        turn = c.stream([{"role": "user", "content": f"Soak turn {i}: list five prime numbers above {100 * (i + 1)}."}], max_tokens=1024)
        gpu = monitor.gpu_live() or {}
        soak.append({"turn": i, "ok": bool(turn["content"]), "decode_tok_s": turn["decode_tok_s"], "vram_used_mb": gpu.get("vram_used_mb"),
                     "ram_used_gb": monitor.ram_live().get("used_gb")})
    ram1 = monitor.ram_live().get("used_gb")
    ok = s["needle_retrieved"] == s["needle_total"] and all(t["ok"] for t in soak)
    return {"ok": ok, "summary": s, "report": report["report_path"], "soak": soak, "ram_drift_gb": round((ram1 or 0) - (ram0 or 0), 2)}


CHECKS: Dict[str, Callable[[Client, argparse.Namespace], Dict[str, Any]]] = {
    "models": check_models, "chat": check_chat, "stream": check_stream, "tools": check_tools,
    "repo_edit": check_repo_edit, "anthropic": check_anthropic, "gateway": check_gateway, "long": check_long,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=os.getenv("STRATA_E2E_BASE", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default=None, help="model id (default: the one Strata serves)")
    parser.add_argument("--profile", default=None, help="LocalDeploy Strata profile (default: the first enabled one)")
    parser.add_argument("--gateway", action="store_true", help="include the LocalDeploy gateway check")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--only", default="", help="comma separated subset of: " + ",".join(CHECKS))
    parser.add_argument("--max-steps", type=int, default=14)
    parser.add_argument("--contexts", default="2048,32768,65536,120000")
    parser.add_argument("--soak", type=int, default=6)
    a = parser.parse_args()
    from dotenv import load_dotenv

    load_dotenv(APP_DIR / ".env")
    if a.profile is None:
        from localdeploy.control import strata as routes

        a.profile = routes._pick(None)[0]
    client = Client(a.base, a.model, os.getenv("STRATA_API_KEY", ""))
    selected = [n for n in (a.only.split(",") if a.only else CHECKS) if n and (n != "gateway" or a.gateway or a.only)]
    results: Dict[str, Any] = {}
    for name in selected:
        print(f"== {name} …", flush=True)
        started = time.perf_counter()
        try:
            results[name] = CHECKS[name](client, a)
        except Exception as exc:  # noqa: BLE001 - one failing check must not hide the others
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        results[name]["check_seconds"] = round(time.perf_counter() - started, 1)
        shown = {k: v for k, v in results[name].items() if k not in {"trace", "soak"}}
        print(f"   {'PASS' if results[name]['ok'] else 'FAIL'} {json.dumps(shown, default=str)[:600]}", flush=True)
    out = APP_DIR / "reports" / f"strata-e2e-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"base": a.base, "model": client.model, "profile": a.profile, "results": results}, indent=2, default=str), encoding="utf-8")
    passed = sum(1 for r in results.values() if r["ok"])
    print(f"\n{passed}/{len(results)} checks passed. Report: {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

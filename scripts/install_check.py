#!/usr/bin/env python3
"""End-to-end check of a fresh install, against a running gateway.

Installs llama.cpp through the API (the build this machine gets: CUDA, Vulkan, Metal or CPU), then Get & run
downloads a 135M-parameter GGUF, deploys it as ``local/tiny``, starts it and runs the quick check, and finally
asks it a question through the OpenAI and the Ollama-compatible APIs. Exits 1 on any failure or warning.

Downloads about 25-450 MB (the llama.cpp build) plus 92 MB (the model). CI runs it on a clean ubuntu:24.04
container and on macOS; locally:

    python scripts/install_check.py [--base-url http://127.0.0.1:8000] [--ref hf:<repo>/<file>.gguf]

Uses only the standard library, so any Python 3.8+ can run it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_REF = "hf:bartowski/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q4_0.gguf"


class Gateway:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        token = os.getenv("API_TOKEN")
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 120) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return {"success": False, "error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}"}

    def job(self, path: str, body: dict, timeout: float) -> dict:
        started = self.call("POST", path, body)
        if not started.get("success"):
            raise SystemExit(f"FAIL {path}: {started.get('error')}")
        job_id = started["job"]["id"]
        deadline = time.time() + timeout
        while True:
            job = self.call("GET", f"/hub/jobs/{job_id}")["job"]
            if job["state"] not in ("queued", "running"):
                break
            if time.time() > deadline:
                raise SystemExit(f"FAIL {path}: still {job['state']} after {timeout:.0f} s")
            time.sleep(2)
        for line in job["log"][-30:]:
            print("   |", line[:240])
        if job["state"] != "done":
            raise SystemExit(f"FAIL {path}: {job['state']}: {job['error']}")
        return job["result"] or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ref", default=DEFAULT_REF, help="model to Get & run")
    parser.add_argument("--name", default="local/tiny")
    parser.add_argument("--backend", choices=["cuda", "vulkan", "cpu"],
                        help="install this llama.cpp build instead of the one this machine would get")
    args = parser.parse_args()
    gw = Gateway(args.base_url)

    health = gw.call("GET", "/health")
    print("gateway:", "ok" if health.get("server") == "ok" else health)

    print("1. install llama.cpp")
    options = {"backend": args.backend} if args.backend else {}
    installed = gw.job("/hub/engines/llamacpp/install", {"options": options}, timeout=900)
    print(f"   {installed.get('version')} ({installed.get('build')}) at {installed.get('path')}")
    if installed.get("warning"):
        raise SystemExit(f"FAIL install: {installed['warning']}")
    if args.backend and args.backend not in str(installed.get("build") or "").lower():
        raise SystemExit(f"FAIL install: asked for the {args.backend} build, got {installed.get('build')}")

    print(f"2. get and run {args.ref} as {args.name}")
    run = gw.job("/hub/get-and-run", {"ref": args.ref, "engine": "llamacpp", "use_case": "chat", "name": args.name,
                                      "check": True}, timeout=900)
    check = run.get("quickcheck") or {}
    print(f"   deployment {run.get('deployment')}, names {run.get('names')}, decode {check.get('decode_tps')} tok/s")
    if args.backend == "vulkan":
        # The build can fall back to the CPU quietly; its log names the Vulkan device it actually uses.
        lines = gw.call("GET", f"/hub/deployments/{run.get('deployment')}/logs?tail=2000").get("lines") or []
        devices = [line for line in lines if "vulkan" in line.lower() and ("found" in line.lower() or "vulkan0" in line.lower())]
        for line in devices[:4]:
            print("   |", line[:200])
        if not devices:
            raise SystemExit("FAIL the Vulkan build did not report a Vulkan device in its log")

    print("3. chat through the OpenAI API")
    answer = gw.call("POST", "/v1/chat/completions", {
        "model": args.name, "max_tokens": 24, "messages": [{"role": "user", "content": "Say hello in three words."}]})
    text = ((answer.get("choices") or [{}])[0].get("message") or {}).get("content")
    print("  ", repr(text) if text else answer)
    if not text:
        raise SystemExit("FAIL OpenAI chat returned no text")

    print("4. chat through the Ollama-compatible API")
    answer = gw.call("POST", "/api/chat", {"model": args.name, "stream": False, "options": {"num_predict": 16},
                                           "messages": [{"role": "user", "content": "Hi"}]})
    text = (answer.get("message") or {}).get("content")
    print("  ", repr(text) if text else answer)
    if not text:
        raise SystemExit("FAIL Ollama chat returned no text")

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

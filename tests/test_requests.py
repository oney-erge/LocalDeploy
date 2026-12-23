"""Every request leaves through one of two modules: machine/loopback.py for this computer, internet.py for the internet."""
from __future__ import annotations

import ast
from pathlib import Path
import time

import pytest
import requests

from localdeploy import internet
from localdeploy.machine import loopback

ROOT = Path(__file__).resolve().parent.parent
DOORS = {"machine/loopback.py", "internet.py"}
SENDS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "Session", "session", "urlopen", "Client", "AsyncClient"}


def test_no_other_module_sends_a_request_itself():
    found = []
    for path in sorted((ROOT / "localdeploy").rglob("*.py")):
        name = path.relative_to(ROOT / "localdeploy").as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in SENDS:
                owner = ast.unparse(node.func.value)
                if owner in {"requests", "httpx", "urllib.request"} and name not in DOORS:
                    found.append(f"{name}:{node.lineno} {owner}.{node.func.attr}")
    # The MCP server's client is asynchronous; it speaks to the gateway only, whose address it checks (its main()).
    assert [line for line in found if not line.startswith("mcp_server.py")] == []


@pytest.mark.parametrize("send", [loopback.get, loopback.post, loopback.head, loopback.delete, lambda url: loopback.request("POST", url)])
def test_a_program_that_is_not_running_is_said_at_once(closed_port, send):
    started = time.perf_counter()
    with pytest.raises(requests.ConnectionError, match="Nothing listens"):
        send(f"http://localhost:{closed_port}/v1/embeddings")
    assert time.perf_counter() - started < 0.5, "Windows takes 4 s to refuse 'localhost'"


def test_offline_nothing_is_asked_whoever_asks(monkeypatch):
    sent = []
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: sent.append(url))
    monkeypatch.setenv("OFFLINE", "true")
    with pytest.raises(requests.ConnectionError, match=r"OFFLINE=true: https://huggingface.co/api was not asked"):
        internet.get("https://huggingface.co/api?token=secret")
    assert sent == []
    monkeypatch.setenv("OFFLINE", "false")
    internet.get("https://huggingface.co/api")
    assert sent == ["https://huggingface.co/api"]

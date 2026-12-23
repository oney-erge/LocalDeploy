"""Exercise the optional stdio server against an isolated gateway."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

TOOLS = {"status", "list_models", "running_models", "hardware", "library", "search_models", "recommend_models", "check_fit",
         "decide", "find_better_model", "job_status"}
CHANGES = {"get_and_run", "start_model", "stop_model"}
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@contextmanager
def _gateway(routes):
    """A fake gateway answering GETs from ``routes`` (path -> JSON body); requests are recorded."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self._answer(json.loads(self.rfile.read(length) or b"null"))

        def do_GET(self):
            self._answer(None)

        def _answer(self, sent):
            url = urlparse(self.path)
            seen.append({"method": self.command, "path": url.path, "query": parse_qs(url.query), "body": sent,
                         "token": self.headers.get("X-API-Token")})
            body = routes.get(url.path)
            data = json.dumps(body if body is not None else {"detail": "Not Found"}).encode()
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@contextmanager
def _mcp(url, token="", allow_changes=False):
    """The MCP server over stdio, initialized; yields a call(method, params) function."""
    env = dict(os.environ, LOCALDEPLOY_URL=url, API_TOKEN=token, LOCALDEPLOY_MCP_ALLOW_CHANGES="1" if allow_changes else "0")
    process = subprocess.Popen([sys.executable, "-m", "localdeploy.mcp_server"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
    ids = iter(range(1, 1000))

    def call(method, params):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": next(ids), "method": method, "params": params}) + "\n")
        process.stdin.flush()
        response = json.loads(process.stdout.readline())
        assert "error" not in response
        return response["result"]

    try:
        call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}})
        process.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        process.stdin.flush()
        yield call
    finally:
        process.terminate()
        process.wait(timeout=10)


def _text(result):
    return " ".join(part.get("text", "") for part in result.get("content", []))


def test_mcp_server_lists_its_tools_and_models():
    pytest.importorskip("mcp")
    with _gateway({"/v1/models": {"data": [{"id": "local/chat"}]}}) as (url, seen), _mcp(url, "test-token") as call:
        tools = {tool["name"]: tool.get("annotations") or {} for tool in call("tools/list", {})["tools"]}
        assert set(tools) == TOOLS | CHANGES
        # A client that asks before every tool can let these pass.
        assert {name for name, hints in tools.items() if hints.get("readOnlyHint")} == TOOLS
        result = call("tools/call", {"name": "list_models", "arguments": {}})
        assert "local/chat" in json.dumps(result) and not result.get("isError")
    assert seen[0]["token"] == "test-token"


def test_mcp_search_passes_its_arguments_and_bounds_the_limit():
    pytest.importorskip("mcp")
    with _gateway({"/hub/discover": {"success": True, "results": [{"name": "Qwen3 8B"}]}}) as (url, seen), _mcp(url) as call:
        result = call("tools/call", {"name": "search_models", "arguments": {"query": "qwen3", "source": "ollama", "limit": 500}})
        assert "Qwen3 8B" in json.dumps(result) and not result.get("isError")
    assert seen[0]["query"] == {"q": ["qwen3"], "source": ["ollama"], "limit": ["30"]}


def test_mcp_tools_report_a_refused_operation_as_an_error():
    pytest.importorskip("mcp")
    refused = {"success": False, "error": "Unknown use case 'cooking'. Choose one of: coding, chat."}
    with _gateway({"/hub/recommend": refused}) as (url, _seen), _mcp(url) as call:
        result = call("tools/call", {"name": "recommend_models", "arguments": {"use_case": "cooking"}})
    assert result.get("isError") and "Unknown use case 'cooking'" in _text(result)


def test_mcp_tools_say_when_localdeploy_is_not_running():
    pytest.importorskip("mcp")
    with socket.socket() as probe:  # a free port: nothing listens on it once the probe is closed
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with _mcp(f"http://127.0.0.1:{port}") as call:
        result = call("tools/call", {"name": "status", "arguments": {}})
    assert result.get("isError") and "LocalDeploy is not running" in _text(result)


def test_mcp_server_refuses_a_gateway_that_is_not_local():
    pytest.importorskip("mcp")
    env = dict(os.environ, LOCALDEPLOY_URL="http://example.com:8000")
    result = subprocess.run([sys.executable, "-m", "localdeploy.mcp_server"], env=env, capture_output=True, text=True,
                            timeout=30, stdin=subprocess.DEVNULL)
    assert result.returncode != 0 and "loopback" in result.stderr


def _asked(state, result=None):
    return {"success": True, "answer_at": "http://127.0.0.1:8000/ui/",
            "request": {"id": "ask-1", "title": "Stop local/chat", "state": state, "result": result}}


def test_mcp_changes_wait_for_the_users_answer():
    pytest.importorskip("mcp")
    routes = {"/hub/agents/requests": _asked("waiting"), "/hub/agents/requests/ask-1": _asked("allowed", {"success": True, "stopped": "dep-1"})}
    stop = {"name": "stop_model", "arguments": {"name": "local/chat", "reason": "You asked me to free memory."}}
    with _gateway(routes) as (url, seen):
        with _mcp(url) as call:
            result = call("tools/call", stop)
            assert not result.get("isError") and "dep-1" in _text(result)
            routes["/hub/agents/requests/ask-1"] = _asked("declined")
            refused = call("tools/call", stop)
            assert refused.get("isError") and "The user said no: Stop local/chat" in _text(refused)
            routes["/hub/agents/requests"] = _asked("allowed", {"success": False, "error": "local/chat is answering a request."})
            failed = call("tools/call", stop)
            assert failed.get("isError") and "is answering a request" in _text(failed)
            routes["/hub/agents/requests/ask-1"] = _asked("waiting")
            later = call("tools/call", {"name": "job_status", "arguments": {"job_id": "ask-1"}})
            assert "waiting for the user" in _text(later) and "http://127.0.0.1:8000/ui/" in _text(later)
            routes["/hub/agents/requests/ask-1"] = _asked("allowed")  # the user said yes and the model is still stopping
            later = _text(call("tools/call", {"name": "job_status", "arguments": {"job_id": "ask-1"}}))
            assert "being done now" in later and "waiting for the user" not in later
        with _mcp(url, allow_changes=True) as call:
            call("tools/call", stop)
    asked = [entry["body"] for entry in seen if entry["method"] == "POST"]
    assert asked[0] == {"change": "stop_model", "params": {"name": "local/chat"}, "reason": "You asked me to free memory.", "trusted": False}
    assert asked[-1]["trusted"] is True, "the stdio server's own environment allows changes"


def test_mcp_short_forms_keep_what_an_agent_needs():
    from localdeploy.mcp_server import _compact_library, _compact_models

    models = _compact_models({"data": [{"id": "local/coder", "object": "model", "created": 0, "localdeploy": {
        "deployment": "d", "engine": "ollama", "kind": "chat", "model": "qwen3:8b", "loaded": False, "context": 16384}}]})
    assert models == {"models": [{"name": "local/coder", "kind": "chat", "engine": "ollama", "model": "qwen3:8b",
                                  "loaded": False, "context": 16384}]}
    library = _compact_library({"items": [{"name": "qwen3:8b", "store": "ollama", "format": "ollama", "size_bytes": 5_200_000_000,
                                           "path": "C:/blobs/sha256-x", "digest": "sha256:x", "info": {"quant": "Q4_K_M", "params_b": 8.2},
                                           "runs_on": ["ollama"], "used_by": ["deployment d"]},
                                          {"name": "Could not read vLLM", "error": True}],
                                "summary": {"total_bytes": 5_200_000_000}})
    assert library == {"items": [{"name": "qwen3:8b", "store": "ollama", "format": "ollama", "size_gb": 5.2, "quant": "Q4_K_M",
                                  "params_b": 8.2, "runs_on": ["ollama"], "used_by": ["deployment d"]}],
                       "summary": {"total_bytes": 5_200_000_000}}


def _rpc(client, method, params, headers=None):
    return client.post("/mcp", headers={**MCP_HEADERS, **(headers or {})},
                       json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


def test_gateway_serves_the_tools_at_mcp_for_this_machine_only():
    pytest.importorskip("mcp")
    from fastapi.testclient import TestClient

    import api_server

    with TestClient(api_server.app, base_url="http://127.0.0.1:8000") as client:
        init = _rpc(client, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        assert init.status_code == 200 and init.json()["result"]["serverInfo"]["name"] == "LocalDeploy"
        assert {tool["name"] for tool in _rpc(client, "tools/list", {}).json()["result"]["tools"]} == TOOLS | CHANGES
        result = _rpc(client, "tools/call", {"name": "list_models", "arguments": {}}).json()["result"]
        assert not result.get("isError") and '"models"' in _text(result)
        assert _rpc(client, "tools/list", {}, {"Host": "attacker.example"}).status_code == 421  # DNS rebinding
        assert _rpc(client, "tools/list", {}, {"Origin": "http://attacker.example"}).status_code == 403
        assert client.get("/hub/clients").json()["mcp"] is True


def test_gateway_mcp_endpoint_follows_the_api_token(monkeypatch):
    pytest.importorskip("mcp")
    from fastapi.testclient import TestClient

    import api_server

    monkeypatch.setenv("API_TOKEN", "secret")
    with TestClient(api_server.app, base_url="http://127.0.0.1:8000") as client:
        assert _rpc(client, "tools/list", {}).status_code == 401
        allowed = _rpc(client, "tools/call", {"name": "hardware", "arguments": {}}, {"X-API-Token": "secret"})
        assert allowed.status_code == 200 and not allowed.json()["result"].get("isError")

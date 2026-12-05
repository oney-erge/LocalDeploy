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

TOOLS = {"status", "list_models", "running_models", "hardware", "library", "search_models", "recommend_models", "check_fit"}


@contextmanager
def _gateway(routes):
    """A fake gateway answering GETs from ``routes`` (path -> JSON body); requests are recorded."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            seen.append({"path": url.path, "query": parse_qs(url.query), "token": self.headers.get("X-API-Token")})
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
def _mcp(url, token=""):
    """The MCP server over stdio, initialized; yields a call(method, params) function."""
    env = dict(os.environ, LOCALDEPLOY_URL=url, API_TOKEN=token)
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


def test_mcp_server_lists_its_read_only_tools_and_models():
    pytest.importorskip("mcp")
    with _gateway({"/v1/models": {"data": [{"id": "local/chat"}]}}) as (url, seen), _mcp(url, "test-token") as call:
        assert {tool["name"] for tool in call("tools/list", {})["tools"]} == TOOLS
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

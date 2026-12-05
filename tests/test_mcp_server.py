"""Exercise the optional stdio server against an isolated gateway."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


def test_mcp_server_lists_models(monkeypatch):
    pytest.importorskip("mcp")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models"
            assert self.headers.get("X-API-Token") == "test-token"
            data = json.dumps({"data": [{"id": "local/chat"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    gateway = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    env = dict(os.environ, LOCALDEPLOY_URL=f"http://127.0.0.1:{gateway.server_port}", API_TOKEN="test-token")
    process = subprocess.Popen([sys.executable, "-m", "localdeploy.mcp_server"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
    try:
        def send(method, params, request_id):
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
            process.stdin.flush()
            response = json.loads(process.stdout.readline())
            assert "error" not in response
            return response["result"]

        send("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}, 1)
        process.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        process.stdin.flush()
        tools = send("tools/list", {}, 2)
        assert {tool["name"] for tool in tools["tools"]} == {"list_models", "running_models", "hardware"}
        result = send("tools/call", {"name": "list_models", "arguments": {}}, 3)
        assert "local/chat" in json.dumps(result) and not result.get("isError")
    finally:
        process.terminate()
        process.wait(timeout=10)
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=10)

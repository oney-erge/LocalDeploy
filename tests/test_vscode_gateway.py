"""Checks for the lightweight VS Code gateway health monitor."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_vscode_gateway_health_only_accepts_healthy_local_servers():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for VS Code gateway tests")
    module = Path(__file__).resolve().parents[1] / "integrations" / "vscode-gateway" / "extension.js"
    script = r"""
const Module = require('module');
const original = Module._load;
Module._load = function(name, ...rest) { return name === 'vscode' ? {} : original.call(this, name, ...rest); };
const { healthCheck } = require(process.argv[1]);
const http = require('http');
const server = http.createServer((req, res) => {
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(req.url === '/healthy'
    ? {server: 'ok', ollama: {reachable: true}}
    : {server: 'ok', ollama: {reachable: false}}));
});
server.listen(0, '127.0.0.1', async () => {
  const base = `http://127.0.0.1:${server.address().port}`;
  const checks = [await healthCheck(base + '/healthy'), await healthCheck(base + '/unhealthy'),
                  await healthCheck('http://example.com/health'), await healthCheck('invalid')];
  server.close(() => process.exit(JSON.stringify(checks) === '[true,false,false,false]' ? 0 : 1));
});
"""
    subprocess.run([node, "-e", script, str(module)], check=True, timeout=10)

"""Read-only MCP tools for inspecting a running local gateway over stdio."""
from __future__ import annotations

import os
from typing import Any

import requests

from .utils import is_loopback_url


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("Install MCP support with: pip install 'localdeploy[mcp]'") from exc

    server = FastMCP("LocalDeploy")
    base = os.getenv("LOCALDEPLOY_URL", "http://127.0.0.1:8000").rstrip("/")
    if not is_loopback_url(base):
        raise SystemExit("LOCALDEPLOY_URL must point to a loopback address.")

    def get(path: str) -> Any:
        token = os.getenv("API_TOKEN", "")
        response = requests.get(base + path, headers={"X-API-Token": token} if token else {}, timeout=20, allow_redirects=False)
        response.raise_for_status()
        return response.json()

    @server.tool()
    def list_models() -> dict:
        """List model names available through the local gateway."""
        return get("/v1/models")

    @server.tool()
    def running_models() -> dict:
        """Show running models and the current memory budget."""
        return get("/hub/running")

    @server.tool()
    def hardware() -> dict:
        """Show hardware detected by the local gateway."""
        return get("/system/hardware")

    server.run(transport="stdio")


if __name__ == "__main__":
    main()

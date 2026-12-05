"""Read-only MCP tools for inspecting a running local gateway over stdio.

The tools only read: they never start, stop or delete a model, download files or change settings. Searches and
fit checks are answered by the gateway, which reaches model catalogs only when it is online (OFFLINE=true keeps it
local)."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests

from .utils import is_loopback_url

# Reads of local state answer at once; searches and fit checks may ask remote catalogs through the gateway.
_QUICK = 20
_REMOTE = 90


def _gateway() -> str:
    base = os.getenv("LOCALDEPLOY_URL", "http://127.0.0.1:8000").rstrip("/")
    if not is_loopback_url(base):
        raise SystemExit("LOCALDEPLOY_URL must point to a loopback address.")
    return base


def _get(base: str, path: str, params: Optional[Dict[str, Any]] = None, timeout: int = _QUICK) -> Dict[str, Any]:
    """GET a gateway endpoint and return its JSON object; every failure becomes a message an agent can act on."""
    token = os.getenv("API_TOKEN", "").strip()
    query = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        response = requests.get(base + path, params=query, headers={"X-API-Token": token} if token else {},
                                timeout=timeout, allow_redirects=False)
    except requests.ConnectionError as exc:
        raise RuntimeError(f"LocalDeploy is not running at {base}. Start it (`localdeploy`, or run.bat / run.sh), "
                           "then try again.") from exc
    except requests.Timeout as exc:
        raise RuntimeError(f"LocalDeploy at {base} did not answer within {timeout} seconds.") from exc
    if response.status_code in (401, 403):
        raise RuntimeError("LocalDeploy refused the request. Set API_TOKEN in this MCP server's environment to the "
                           "gateway's token.")
    try:
        data = response.json()
    except ValueError:
        data = None
    if response.status_code >= 400:
        detail = data.get("detail") or data.get("error") if isinstance(data, dict) else None
        if isinstance(detail, dict):
            detail = detail.get("message") or detail
        raise RuntimeError(f"LocalDeploy answered {response.status_code}{f': {detail}' if detail else ''}.")
    if not isinstance(data, dict):
        raise RuntimeError(f"LocalDeploy returned an unexpected answer for {path}.")
    if data.get("success") is False:  # the control API reports refused operations in the body
        raise RuntimeError(str(data.get("error") or "LocalDeploy could not complete the request."))
    return data


def _limit(value: int, top: int) -> int:
    return max(1, min(int(value), top))


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("Install MCP support with: pip install 'localdeploy[mcp]'") from exc

    base = _gateway()
    server = FastMCP("LocalDeploy", instructions=(
        "Read-only view of the LocalDeploy gateway on this machine: the model names it serves, what is running, the "
        "hardware, the local library, and which models fit. Use search_models or recommend_models to find a model, "
        "check_fit to size one file, and list_models for the names an OpenAI- or Anthropic-compatible client can call. "
        "These tools never download, start or stop anything; tell the user to do that in LocalDeploy."))

    @server.tool()
    def status() -> dict:
        """Check that the gateway is up, and which engines (Ollama, llama.cpp) it can reach."""
        return _get(base, "/health")

    @server.tool()
    def list_models() -> dict:
        """List the model names the gateway serves, such as local/coder. Clients call these names."""
        return _get(base, "/v1/models")

    @server.tool()
    def running_models() -> dict:
        """Show the models running now, the memory they hold, and the GPU and RAM budget left."""
        return _get(base, "/hub/running")

    @server.tool()
    def hardware() -> dict:
        """Show the hardware the gateway detected: GPUs and their memory, RAM, CPU and disk."""
        return _get(base, "/system/hardware")

    @server.tool()
    def library() -> dict:
        """List the models already on this machine (every engine) with their size on disk."""
        return _get(base, "/hub/library")

    @server.tool()
    def search_models(query: str, source: Optional[str] = None, use_case: Optional[str] = None, limit: int = 10) -> dict:
        """Search for models across Hugging Face, the Ollama library, ModelScope, LM Studio's picks, Strata, llmfit
        and LocalDeploy's curated list.

        Args:
            query: Model name or family, for example "qwen3 coder" or "gemma 27b".
            source: Limit to one source: huggingface, ollama, modelscope, lmstudio, curated, strata or llmfit.
            use_case: Optional filter: coding, chat, vision, long, embed, rerank or fast.
            limit: How many results (1-30).
        """
        return _get(base, "/hub/discover", {"q": query, "source": source, "use_case": use_case,
                                            "limit": _limit(limit, 30)}, timeout=_REMOTE)

    @server.tool()
    def recommend_models(use_case: str = "coding", prefer: str = "balanced", limit: int = 3) -> dict:
        """Recommend models that fit this machine's GPU and RAM for a use case, ranked by expected quality and speed.

        Args:
            use_case: coding, chat, vision, long (128K+ context), embed, rerank or fast (small helper models).
            prefer: balanced, quality or speed.
            limit: How many recommendations (1-10).
        """
        return _get(base, "/hub/recommend", {"use_case": use_case, "prefer": prefer, "limit": _limit(limit, 10)},
                    timeout=_REMOTE)

    @server.tool()
    def check_fit(ref: str, use_case: str = "chat", context: Optional[int] = None) -> dict:
        """Estimate whether one GGUF model file fits this machine before downloading it. Reads only the file's header.

        Args:
            ref: The file, as search_models or the library names it, for example
                "hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf".
            use_case: Sets the default context length: coding, chat, vision, long, embed, rerank or fast.
            context: Context length in tokens, overriding the use case default.
        """
        return _get(base, "/hub/discover-estimate", {"ref": ref, "use_case": use_case, "context": context},
                    timeout=_REMOTE)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()

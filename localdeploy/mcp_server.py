"""MCP tools for a LocalDeploy gateway, reached two ways:

* ``/mcp`` on the gateway itself (streamable HTTP), added by :func:`mount`: a client adds one URL, such as
  ``http://127.0.0.1:8000/mcp``, and installs nothing.
* ``localdeploy-mcp``: a stdio server for clients that launch a command; it finds the running gateway (discovery.py)
  and reads it over loopback.

The tools only read unless ``LOCALDEPLOY_MCP_ALLOW_CHANGES=1`` is set (for ``/mcp`` in the gateway's environment,
for the stdio server in its own). Then four more can download, start and stop models: an agent cannot do that
by default, because downloads are large and stopping a model affects every client using it. Searches and fit
checks are answered by the gateway, which reaches model catalogs only when it is online (``OFFLINE=true`` keeps it
local)."""
from __future__ import annotations

import functools
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional

from . import discovery
from .utils import env_bool, is_loopback_url

# Reads of local state answer at once; searches and fit checks may ask remote catalogs through the gateway.
_QUICK = 20
_REMOTE = 90


class Gateway:
    """Calls a LocalDeploy gateway over loopback HTTP, or in-process through its ASGI app (for ``/mcp``)."""

    def __init__(self, base_url: Optional[str] = None, transport: Any = None, label: Optional[str] = None):
        self.base_url = base_url  # None: looked up for every call, because the gateway may start or move after this server
        self.transport = transport
        self.label = label or base_url

    async def request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None,
                      body: Optional[Dict[str, Any]] = None, timeout: int = _QUICK) -> Dict[str, Any]:
        """Call the gateway and return its JSON object; every failure becomes a message an agent can act on."""
        import httpx

        where = discovery.connect() if self.base_url is None else None
        base_url = where.url if where else self.base_url
        label = self.label or base_url
        token = where.token if where else os.getenv("API_TOKEN", "").strip()
        query = {key: value for key, value in (params or {}).items() if value is not None}
        try:
            async with httpx.AsyncClient(base_url=base_url, transport=self.transport, timeout=timeout,
                                         follow_redirects=False) as client:
                response = await client.request(method, path, params=query, json=body,
                                                headers={"X-API-Token": token} if token else {})
        except httpx.ConnectError as exc:
            raise RuntimeError(f"LocalDeploy is not running at {label}. Start it (`localdeploy`, or run.bat / "
                               "run.sh), then try again.") from exc
        except httpx.TimeoutException as exc:
            raise RuntimeError(f"LocalDeploy at {label} did not answer within {timeout} seconds.") from exc
        if response.status_code in (401, 403):
            raise RuntimeError("LocalDeploy refused the request. Set API_TOKEN in this MCP server's environment to "
                               "the gateway's token.")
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


def _compact_models(data: Dict[str, Any]) -> Dict[str, Any]:
    models: List[Dict[str, Any]] = []
    for entry in data.get("data") or []:
        if not isinstance(entry, dict):
            continue
        info = entry.get("localdeploy") if isinstance(entry.get("localdeploy"), dict) else {}
        row = {"name": entry.get("id"), "kind": info.get("kind"), "engine": info.get("engine"), "model": info.get("model"),
               "loaded": info.get("loaded"), "context": info.get("context")}
        models.append({key: value for key, value in row.items() if value is not None})
    return {"models": models}


def _compact_library(data: Dict[str, Any]) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for item in data.get("items") or []:
        if not isinstance(item, dict) or item.get("error"):
            continue
        info = item.get("info") if isinstance(item.get("info"), dict) else {}
        row = {"name": item.get("name"), "store": item.get("store"), "format": item.get("format"),
               "size_gb": round(int(item.get("size_bytes") or 0) / 1e9, 2), "quant": info.get("quant"),
               "params_b": info.get("params_b"), "vision": item.get("vision") or None, "runs_on": item.get("runs_on") or None,
               "used_by": item.get("used_by") or None}
        items.append({key: value for key, value in row.items() if value is not None})
    return {"items": items, "summary": data.get("summary")}


async def _deployment_for(gateway: Gateway, name: str) -> str:
    """The deployment behind a name such as local/coder; a deployment id is taken as it is."""
    for entry in (await gateway.request("GET", "/v1/models")).get("data") or []:
        info = entry.get("localdeploy") if isinstance(entry, dict) and isinstance(entry.get("localdeploy"), dict) else {}
        if entry.get("id") == name and info.get("deployment"):
            return str(info["deployment"])
    return name


def _lowlevel(server: Any) -> Any:
    """The protocol-level server under the high-level one (mcp 2 renamed the attribute)."""
    return getattr(server, "_lowlevel_server", None) or server._mcp_server  # noqa: SLF001


def build_server(gateway: Gateway, allow_changes: Optional[bool] = None) -> Any:
    """The MCP server with LocalDeploy's tools, reading through ``gateway``. mcp 2 renamed FastMCP to MCPServer and
    takes the version as an argument; mcp 1 is still accepted."""
    try:
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Server

    if allow_changes is None:
        allow_changes = env_bool("LOCALDEPLOY_MCP_ALLOW_CHANGES", False)
    changes = ("get_and_run downloads and starts a model, start_model and stop_model run or stop one, and job_status "
               "follows their progress; ask the user before a large download or before stopping a model others may use."
               if allow_changes else "These tools never download, start or stop anything; tell the user to do that in LocalDeploy.")
    from . import __version__

    # The SDK configures the root logger (a handler at INFO) when the server is created; inside the gateway that would
    # reroute and reformat every library's logs. Keep the process's logging as it was.
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    server = Server("LocalDeploy", instructions=(
        "LocalDeploy on this machine: the model names it serves, what is running, the hardware, the local library, and "
        "which models fit. Use search_models or recommend_models to find a model, check_fit to size one file, and "
        "list_models for the names an OpenAI- or Anthropic-compatible client can call. " + changes))
    root.handlers[:] = handlers
    root.setLevel(level)
    _lowlevel(server).version = __version__  # clients show the server's version, not the SDK's
    try:
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        from mcp.server.fastmcp.exceptions import ToolError

    def tool() -> Callable:
        """``server.tool()`` for a tool whose failures reach the agent as a readable error ("LocalDeploy is not running
        at ..."). mcp 2 answers only a ToolError that way: any other exception became an internal error, and a stdio
        client got no answer at all."""
        register = server.tool()

        def wrap(func: Callable) -> Callable:
            @functools.wraps(func)
            async def run(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await func(*args, **kwargs)
                except ToolError:
                    raise
                except Exception as exc:  # noqa: BLE001 - every failure is a message the agent can act on
                    raise ToolError(str(exc) or exc.__class__.__name__) from exc
            return register(run)
        return wrap

    @tool()
    async def status() -> dict:
        """Check that the gateway is up, and which engines (Ollama, llama.cpp) it can reach."""
        return await gateway.request("GET", "/health")

    @tool()
    async def list_models(detail: bool = False) -> dict:
        """List the model names the gateway serves, such as local/coder. Clients call these names.

        Args:
            detail: Return every field the gateway reports instead of name, kind, engine, model, loaded and context.
        """
        data = await gateway.request("GET", "/v1/models")
        return data if detail else _compact_models(data)

    @tool()
    async def running_models() -> dict:
        """Show the models running now, the memory they hold, and the GPU and RAM budget left."""
        return await gateway.request("GET", "/hub/running")

    @tool()
    async def hardware() -> dict:
        """Show the hardware the gateway detected: GPUs and their memory, RAM, CPU and disk."""
        return await gateway.request("GET", "/system/hardware")

    @tool()
    async def library(detail: bool = False) -> dict:
        """List the models already on this machine (every engine): size, quantization, and what uses each one.

        Args:
            detail: Return every field (file paths, digests, architecture details) instead of the short form.
        """
        data = await gateway.request("GET", "/hub/library")
        return data if detail else _compact_library(data)

    @tool()
    async def search_models(query: str, source: Optional[str] = None, use_case: Optional[str] = None, limit: int = 10) -> dict:
        """Search for models across Hugging Face, the Ollama library, ModelScope, LM Studio's picks, Strata, llmfit
        and LocalDeploy's curated list.

        Args:
            query: Model name or family, for example "qwen3 coder" or "gemma 27b".
            source: Limit to one source: huggingface, ollama, modelscope, lmstudio, curated, strata or llmfit.
            use_case: Optional filter: coding, chat, vision, long, embed, rerank, fast or decision.
            limit: How many results (1-30).
        """
        return await gateway.request("GET", "/hub/discover", {"q": query, "source": source, "use_case": use_case,
                                                              "limit": _limit(limit, 30)}, timeout=_REMOTE)

    @tool()
    async def recommend_models(use_case: str = "coding", prefer: str = "balanced", limit: int = 3) -> dict:
        """Recommend models that fit this machine's GPU and RAM for a use case, ranked by expected quality and speed.
        A pick with fits_now false fits only after other programs give memory back: its freeing field names them, so
        tell the user what to close. better_if_freed is a stronger model that is out of reach for the same reason.

        Args:
            use_case: coding, chat, vision, long (128K+ context), embed, rerank, fast (small helper models) or
                decision (models that answer typed questions, for routing).
            prefer: balanced, quality or speed.
            limit: How many recommendations (1-10).
        """
        return await gateway.request("GET", "/hub/recommend", {"use_case": use_case, "prefer": prefer,
                                                               "limit": _limit(limit, 10)}, timeout=_REMOTE)

    @tool()
    async def find_better_model(name: str, use_case: Optional[str] = None) -> dict:
        """Say whether another model would probably serve a name (such as local/coder) better on this machine: the model
        it uses now, ranked with the models that fit. A candidate with ahead true ranks higher. This is an estimate, not
        a test: suggest that the user compares them on their own questions (LocalDeploy's page "Is there something
        better?", or `localdeploy better <name> --try <ref>`). It changes nothing.

        Args:
            name: A client-facing name or a deployment id, as list_models shows them.
            use_case: coding, chat, vision, long or fast; by default the one the name is for.
        """
        return await gateway.request("GET", "/hub/better", {"name": name, "use_case": use_case}, timeout=_REMOTE)

    @tool()
    async def decide(state: str, question: str, options: Optional[Dict[str, str]] = None, model: Optional[str] = None) -> dict:
        """Ask a decision model a typed question about a text: it answers with a probability for every option, in about
        a second on a CPU, without generating text. Use it to classify or route a message.

        Args:
            state: The text to decide about, for example a user's message.
            question: The question, for example "What does the user want?".
            options: Option name to description, for example {"code": "programming help", "chat": "small talk"}.
                Leave it out for a yes/no question.
            model: A decision model name such as local/router. Defaults to the gateway's decision model.
        """
        q: Dict[str, Any] = ({"type": "choice", "instructions": question, "criteria": options} if options
                             else {"type": "noul", "instructions": question})
        body: Dict[str, Any] = {"state": state, "questions": {"answer": q}}
        if model:
            body["model"] = model
        return await gateway.request("POST", "/v1/systemone", body=body)

    @tool()
    async def check_fit(ref: str, use_case: str = "chat", context: Optional[int] = None) -> dict:
        """Estimate whether one GGUF model file fits this machine before downloading it. Reads only the file's header.

        Args:
            ref: The file, as search_models or the library names it, for example
                "hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf".
            use_case: Sets the default context length: coding, chat, vision, long, embed, rerank or fast.
            context: Context length in tokens, overriding the use case default.
        """
        return await gateway.request("GET", "/hub/discover-estimate", {"ref": ref, "use_case": use_case,
                                                                       "context": context}, timeout=_REMOTE)

    if not allow_changes:
        return server

    @tool()
    async def get_and_run(ref: str, engine: str, use_case: str = "chat", name: Optional[str] = None,
                          device: Optional[str] = None, quantize: Optional[str] = None) -> dict:
        """Download a model (if it is not on this machine yet), deploy it on an engine, start it, and give it a name.
        Downloads can be many gigabytes: confirm with the user first. Returns a job; follow it with job_status.

        Args:
            ref: The model, as search_models, recommend_models or the library names it.
            engine: llamacpp, ollama, vllm or strata.
            use_case: coding, chat, vision, long, embed, rerank or fast; sets the context and the default name.
            name: The name clients will call, for example local/coder. Defaults from the use case.
            device: For decision models: auto, cpu or gpu (recommend_models gives one).
            quantize: Make this quantization once from a BF16 file, as recommend_models suggests (for example Q4_K_M).
        """
        return await gateway.request("POST", "/hub/get-and-run", body={"ref": ref, "engine": engine, "use_case": use_case,
                                                                       "name": name, "device": device, "quantize": quantize})

    @tool()
    async def start_model(name: str) -> dict:
        """Start a deployed model now (it would otherwise start on its first request). Returns a job.

        Args:
            name: A model name such as local/coder, or a deployment id.
        """
        deployment = await _deployment_for(gateway, name)
        return await gateway.request("POST", f"/hub/deployments/{deployment}/start")

    @tool()
    async def stop_model(name: str) -> dict:
        """Stop a running model and free its memory. Every client using it loses it until it starts again: confirm
        with the user first.

        Args:
            name: A model name such as local/coder, or a deployment id.
        """
        deployment = await _deployment_for(gateway, name)
        return await gateway.request("POST", f"/hub/deployments/{deployment}/stop")

    @tool()
    async def job_status(job_id: str) -> dict:
        """Show the progress and the last log lines of a job started by get_and_run or start_model.

        Args:
            job_id: The id in the job those tools returned.
        """
        return await gateway.request("GET", f"/hub/jobs/{job_id}")

    return server


class _Endpoint:
    """MCP tools for agents (streamable HTTP): models, what fits this machine, what runs. See docs/CLIENTS.md."""

    def __init__(self) -> None:
        self.manager: Any = None

    async def __call__(self, scope: Dict[str, Any], receive: Callable, send: Callable) -> None:
        if self.manager is None:
            body = b'{"error":{"message":"The MCP endpoint is starting or stopping.","type":"localdeploy_error"}}'
            await send({"type": "http.response.start", "status": 503, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.manager.handle_request(scope, receive, send)


def mount(app: Any) -> bool:
    """Serve the tools at ``/mcp`` on the gateway. Returns False when the MCP package is missing.

    The gateway's own API_TOKEN check covers the route like every other. The tools read through the app in-process,
    so they see exactly what the HTTP API returns. Requests must name this machine (a loopback host) or the address
    the gateway is bound to, and a browser page may call it only from the gateway's own origin. The MCP package is
    loaded when the gateway starts, not when it is imported, so importing the gateway stays as quick as before."""
    import importlib.util

    if importlib.util.find_spec("mcp") is None:
        return False
    hosts = ["127.0.0.1", "localhost", "[::1]"]
    bound = os.getenv("API_HOST", "127.0.0.1").strip()
    if bound and bound not in ("0.0.0.0", "::") and bound not in hosts:
        hosts.append(f"[{bound}]" if ":" in bound else bound)
    endpoint = _Endpoint()
    built: Dict[str, Any] = {}
    previous = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(asgi_app: Any):
        import httpx
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
        from mcp.server.transport_security import TransportSecuritySettings

        if "server" not in built:
            built["server"] = build_server(Gateway("http://localdeploy.internal", transport=httpx.ASGITransport(app=app),
                                                   label="this gateway"))
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                             allowed_hosts=[f"{host}:*" for host in hosts] + hosts,
                                             allowed_origins=[f"http://{host}:*" for host in hosts])
        # A session manager runs once, so each start of the app (and each test client) gets a new one.
        manager = StreamableHTTPSessionManager(app=_lowlevel(built["server"]), stateless=True,
                                               json_response=True, security_settings=security)
        async with manager.run():
            endpoint.manager = manager
            try:
                async with previous(asgi_app) as state:
                    yield state
            finally:
                endpoint.manager = None

    app.router.lifespan_context = lifespan
    app.add_route("/mcp", endpoint, methods=["GET", "POST", "DELETE"], include_in_schema=False)
    return True


def main() -> None:
    try:
        import mcp  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install MCP support with: pip install localdeploy") from exc
    if os.getenv("LOCALDEPLOY_URL") and not is_loopback_url(os.environ["LOCALDEPLOY_URL"]):
        raise SystemExit("LOCALDEPLOY_URL must point to a loopback address.")
    build_server(Gateway()).run(transport="stdio")


if __name__ == "__main__":
    main()

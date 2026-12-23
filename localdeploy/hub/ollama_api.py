"""An Ollama-compatible API on the gateway, so apps that only speak Ollama can use every engine.

Point such an app at ``http://127.0.0.1:8000`` instead of Ollama's port. It sees LocalDeploy's names (plus the
models installed in Ollama) as models. A request for a name served by Ollama is passed to Ollama unchanged; a
request for a name on another engine (llama.cpp, Strata, vLLM, Afterimage) is translated to the OpenAI API and the
answer translated back, including streaming (NDJSON), tool calls, images and thinking.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response

from ..streaming import ClosingStreamingResponse
from . import config, scheduler, state
from .engines import EngineError, get as get_engine
from .proxy import one_system_message

router = APIRouter(prefix="/api", tags=["ollama-compatible"])
root_router = APIRouter(tags=["ollama-compatible"])


@root_router.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def heartbeat(request: Request) -> Response:
    """Ollama clients check the server with HEAD / before anything else. A browser asks for a page (Accept: text/html)
    and is sent to the web UI instead: someone who types the gateway's address wants LocalDeploy, not the heartbeat."""
    if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
        return RedirectResponse("/ui/", status_code=307)
    return Response(content="Ollama is running (LocalDeploy)", media_type="text/plain")


class _OllamaClient:
    """Imported on first use: the control package imports this module while it is being set up."""

    def __getattr__(self, name: str) -> Any:
        from ..control import _ollama as module

        return getattr(module, name)


_ollama = _OllamaClient()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _target(model: Optional[str]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """(deployment id, deployment) for a hub name, or (None, None) for anything else."""
    dep_id = config.resolve(model) if isinstance(model, str) else None
    if not dep_id:
        return None, None
    return dep_id, config.get_deployment(dep_id)


async def _routed_target(model: Optional[str], body: Dict[str, Any],
                         generate: bool = False) -> Tuple[Optional[str], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Like _target, but a router (local/auto) first chooses the name from the request, and may turn thinking on or off
    for it. Routing asks a decision model, which blocks, so it runs off the event loop."""
    from . import routing

    if not routing.is_router(model):
        return (*_target(model), body)
    from starlette.concurrency import run_in_threadpool

    view = body
    if generate:  # /api/generate has a prompt, not messages: the router reads it as a one-message conversation
        view = {"system": body.get("system"), "messages": [{"role": "user", "content": body.get("prompt") or "",
                                                              "images": body.get("images")}]}
    routed = await run_in_threadpool(routing.route, str(model), "ollama", view)
    if "think" in routed["body"] and "think" not in body:
        body = {**body, "think": routed["body"]["think"]}
    return routed["dep_id"], config.get_deployment(routed["dep_id"]), body


def _ollama_passthrough(path: str, body: Dict[str, Any], stream: bool) -> Response:
    upstream = requests.post(f"{_ollama.base_url()}{path}", json=body, stream=stream, timeout=(5, 7200))
    if stream and upstream.ok:
        def chunks() -> Iterator[bytes]:
            try:
                for chunk in upstream.iter_content(chunk_size=None):
                    if chunk:
                        yield chunk
            finally:
                upstream.close()

        return ClosingStreamingResponse(chunks(), status_code=upstream.status_code, media_type="application/x-ndjson")
    content = upstream.content
    upstream.close()
    return Response(content=content, status_code=upstream.status_code, media_type="application/json")


# --- translation ----------------------------------------------------------------------------------------

def to_openai_messages(messages: List[Dict[str, Any]], system: Optional[str] = None) -> List[Dict[str, Any]]:
    """Ollama chat messages → OpenAI messages. Ollama has no tool-call ids, so ids are assigned in order."""
    out: List[Dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    pending: List[str] = []
    counter = 0
    for msg in messages:
        role = msg.get("role", "user")
        content: Any = msg.get("content") or ""
        if msg.get("images"):
            parts: List[Dict[str, Any]] = [{"type": "text", "text": content}] if content else []
            for image in msg["images"]:
                url = image if str(image).startswith("data:") else f"data:image/png;base64,{image}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            content = parts
        entry: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for call in msg["tool_calls"]:
                counter += 1
                call_id = f"call_{counter}"
                pending.append(call_id)
                fn = call.get("function") or {}
                args = fn.get("arguments")
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": fn.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
            entry["tool_calls"] = calls
        if role == "tool":
            entry["tool_call_id"] = msg.get("tool_call_id") or (pending.pop(0) if pending else f"call_{counter}")
        out.append(entry)
    return one_system_message(out)


def to_openai_body(req: Dict[str, Any], upstream_model: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    options = req.get("options") or {}
    body: Dict[str, Any] = {"model": upstream_model, "messages": messages, "stream": bool(req.get("stream", True))}
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("seed", "seed"),
                     ("stop", "stop"), ("num_predict", "max_tokens"), ("repeat_penalty", "repeat_penalty")):
        if options.get(src) is not None:
            body[dst] = options[src]
    if req.get("tools"):
        body["tools"] = req["tools"]
    fmt = req.get("format")
    if fmt == "json":
        body["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    if req.get("think") is False:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["reasoning_effort"] = "none"
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    return body


def _tool_calls_to_ollama(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for call in calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        try:
            parsed = json.loads(args) if isinstance(args, str) else (args or {})
        except ValueError:
            parsed = {"_raw": args}
        out.append({"function": {"name": fn.get("name"), "arguments": parsed}})
    return out


def _done_fields(name: str, started: float, usage: Dict[str, Any], finish: Optional[str]) -> Dict[str, Any]:
    return {"model": name, "created_at": _now(), "done": True, "done_reason": "length" if finish == "length" else "stop",
            "total_duration": int((time.time() - started) * 1e9), "prompt_eval_count": usage.get("prompt_tokens") or 0,
            "eval_count": usage.get("completion_tokens") or 0}


def _openai_call(dep_id: str, dep: Dict[str, Any], body: Dict[str, Any]) -> requests.Response:
    engine = get_engine(dep["engine"])
    run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
    state.touch(dep_id)
    return requests.post(f"{engine.base_url(dep, run).rstrip('/')}/v1/chat/completions", json=body,
                         headers=engine.request_headers(dep), stream=bool(body.get("stream")), timeout=(5, 7200))


def _answer(name: str, resp: requests.Response, stream: bool, started: float, key: str) -> Response:
    """Turn an OpenAI chat answer into Ollama's chat (``key='message'``) or generate (``key='response'``) shape."""
    if not resp.ok:
        text = resp.text[:2000]
        resp.close()
        return _error(resp.status_code, text)
    if not stream:
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        out = _done_fields(name, started, data.get("usage") or {}, choice.get("finish_reason"))
        if key == "message":
            message: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content") or msg.get("reasoning"):
                message["thinking"] = msg.get("reasoning_content") or msg.get("reasoning")
            if msg.get("tool_calls"):
                message["tool_calls"] = _tool_calls_to_ollama(msg["tool_calls"])
            out["message"] = message
        else:
            out["response"] = msg.get("content") or ""
            if msg.get("reasoning_content"):
                out["thinking"] = msg["reasoning_content"]
        return JSONResponse(out)

    def lines() -> Iterator[bytes]:
        usage: Dict[str, Any] = {}
        finish: Optional[str] = None
        calls: Dict[int, Dict[str, Any]] = {}
        try:
            for raw in resp.iter_lines():
                if not raw or not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(int(call.get("index", 0)), {"function": {"name": "", "arguments": ""}})
                        fn = call.get("function") or {}
                        slot["function"]["name"] += fn.get("name") or ""
                        slot["function"]["arguments"] += fn.get("arguments") or ""
                    text = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if text or thinking:
                        piece: Dict[str, Any] = {"model": name, "created_at": _now(), "done": False}
                        if key == "message":
                            piece["message"] = {"role": "assistant", "content": text}
                            if thinking:
                                piece["message"]["thinking"] = thinking
                        else:
                            piece["response"] = text
                            if thinking:
                                piece["thinking"] = thinking
                        yield (json.dumps(piece) + "\n").encode()
            final = _done_fields(name, started, usage, finish)
            if key == "message":
                final["message"] = {"role": "assistant", "content": ""}
                if calls:
                    final["message"]["tool_calls"] = _tool_calls_to_ollama([calls[i] for i in sorted(calls)])
            else:
                final["response"] = ""
            yield (json.dumps(final) + "\n").encode()
        finally:
            resp.close()

    return ClosingStreamingResponse(lines(), media_type="application/x-ndjson")


# --- routes ------------------------------------------------------------------------------------------------

@router.get("/version")
def version() -> Dict[str, Any]:
    try:
        real = requests.get(f"{_ollama.base_url()}/api/version", timeout=3).json().get("version")
    except requests.RequestException:
        real = None
    return {"version": real or "0.40.0", "localdeploy": True}


@router.get("/tags")
def tags() -> Dict[str, Any]:
    from .clients import _capabilities

    models: List[Dict[str, Any]] = []
    deps = config.deployments(include_disabled_profiles=True)
    for name, dep_id in sorted(config.names().items()):
        dep = deps.get(dep_id)
        if not dep or "/" not in name:
            continue
        try:
            caps = _capabilities(dep)
        except Exception:  # noqa: BLE001
            caps = {"context": dep.get("context") or 0}
        try:
            size = int((get_engine(dep["engine"]).model_info(dep) or {}).get("file_bytes") or 0)
        except Exception:  # noqa: BLE001
            size = 0
        models.append({"name": name, "model": name, "modified_at": _now(), "size": size, "digest": dep_id,
                       "details": {"format": dep["engine"], "family": dep["engine"], "parameter_size": "", "quantization_level": "",
                                   "context_length": caps.get("context")}})
    from .routing import routers

    for name in sorted(routers()):  # local/auto: Ollama-only apps pick it like any model
        models.append({"name": name, "model": name, "modified_at": _now(), "size": 0, "digest": f"router:{name}",
                       "details": {"format": "router", "family": "router", "parameter_size": "", "quantization_level": ""}})
    installed, _err = _ollama.list_installed()
    for item in installed:
        models.append({"name": item["name"], "model": item["name"], "modified_at": item.get("modified_at"),
                       "size": item.get("size"), "digest": item.get("digest"), "details": item.get("details") or {}})
    return {"models": models}


@router.get("/ps")
def ps() -> Dict[str, Any]:
    names_by_dep: Dict[str, str] = {}
    for name, dep_id in config.names().items():
        if "/" in name:
            names_by_dep.setdefault(dep_id, name)
    out = []
    for r in scheduler.residents(max_age=5):
        name = names_by_dep.get(r["dep_id"], r["dep_id"])
        vram = int(r.get("vram_mb") or 0) * 1048576
        ttl = r.get("ttl_minutes") or 0
        expires = (datetime.fromtimestamp(float(r.get("last_used") or time.time()) + ttl * 60, timezone.utc) if ttl
                   else datetime(2318, 1, 1, tzinfo=timezone.utc))  # Ollama's own "forever"
        out.append({"name": name, "model": name, "size": vram + int(r.get("ram_mb") or 0) * 1048576, "size_vram": vram,
                    "digest": r["dep_id"], "details": {"format": r["engine"]},
                    "expires_at": expires.isoformat().replace("+00:00", "Z")})
    return {"models": out}


@router.post("/show")
async def show(request: Request) -> Response:
    body = await request.json()
    model = body.get("model") or body.get("name")
    dep_id, dep = _target(model)
    if not dep:
        return _ollama_passthrough("/api/show", body, stream=False)
    engine = get_engine(dep["engine"])
    info = engine.model_info(dep) or {}
    from .clients import _capabilities

    caps = _capabilities(dep)
    capabilities = ["completion"] + (["tools"] if dep.get("kind", "chat") == "chat" else []) + (["vision"] if caps.get("vision") else [])
    if dep.get("kind") == "embed":
        capabilities = ["embedding"]
    return JSONResponse({"details": {"format": dep["engine"], "family": info.get("arch"), "parameter_size": f"{info.get('params_b') or 0}B",
                                     "quantization_level": info.get("quant") or ""},
                         "model_info": {"general.architecture": info.get("arch"), f"{info.get('arch')}.context_length": caps.get("context")},
                         "capabilities": capabilities, "modified_at": _now(), "localdeploy": {"deployment": dep_id, "engine": dep["engine"]}})


@router.post("/chat")
async def chat(request: Request) -> Response:
    from .routing import Blocked, RoutingError

    body = await request.json()
    try:
        dep_id, dep, body = await _routed_target(body.get("model"), body)
    except Blocked as exc:
        return _error(400, str(exc))
    except RoutingError as exc:
        return _error(503, str(exc))
    stream = bool(body.get("stream", True))
    if not dep:
        return _ollama_passthrough("/api/chat", body, stream)
    if dep["engine"] == "ollama":
        run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
        return _ollama_passthrough("/api/chat", {**body, "model": get_engine("ollama").upstream_model(dep, run)}, stream)
    started = time.time()
    engine = get_engine(dep["engine"])
    try:
        run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
    except EngineError as exc:
        return _error(503, str(exc))
    payload = to_openai_body(body, engine.upstream_model(dep, run), to_openai_messages(body.get("messages") or []))
    from starlette.concurrency import run_in_threadpool

    resp = await run_in_threadpool(_openai_call, dep_id, dep, payload)
    return _answer(body["model"], resp, stream, started, "message")


@router.post("/generate")
async def generate(request: Request) -> Response:
    from .routing import Blocked, RoutingError

    body = await request.json()
    try:
        dep_id, dep, body = await _routed_target(body.get("model"), body, generate=True)
    except Blocked as exc:
        return _error(400, str(exc))
    except RoutingError as exc:
        return _error(503, str(exc))
    stream = bool(body.get("stream", True))
    if not dep:
        return _ollama_passthrough("/api/generate", body, stream)
    if dep["engine"] == "ollama":
        run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
        return _ollama_passthrough("/api/generate", {**body, "model": get_engine("ollama").upstream_model(dep, run)}, stream)
    if not body.get("prompt"):
        # An empty prompt is how Ollama clients load a model.
        scheduler.ensure_ready(dep_id, reason="Ollama-compatible load")
        return JSONResponse({"model": body["model"], "created_at": _now(), "response": "", "done": True, "done_reason": "load"})
    started = time.time()
    engine = get_engine(dep["engine"])
    run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
    message = {"role": "user", "content": body["prompt"], "images": body.get("images")}
    payload = to_openai_body(body, engine.upstream_model(dep, run), to_openai_messages([message], body.get("system")))
    from starlette.concurrency import run_in_threadpool

    resp = await run_in_threadpool(_openai_call, dep_id, dep, payload)
    return _answer(body["model"], resp, stream, started, "response")


@router.post("/embed")
async def embed(request: Request) -> Response:
    body = await request.json()
    dep_id, dep = _target(body.get("model"))
    if not dep:
        return _ollama_passthrough("/api/embed", body, stream=False)
    if dep["engine"] == "ollama":
        run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
        return _ollama_passthrough("/api/embed", {**body, "model": get_engine("ollama").upstream_model(dep, run)}, stream=False)
    texts = body.get("input")
    texts = [texts] if isinstance(texts, str) else list(texts or [])
    engine = get_engine(dep["engine"])

    def call() -> requests.Response:
        run = scheduler.ensure_ready(dep_id, reason="Ollama-compatible request")
        return requests.post(f"{engine.base_url(dep, run).rstrip('/')}/v1/embeddings",
                             json={"model": engine.upstream_model(dep, run), "input": texts}, timeout=(5, 600))

    from starlette.concurrency import run_in_threadpool

    resp = await run_in_threadpool(call)
    if not resp.ok:
        return _error(resp.status_code, resp.text[:1000])
    data = resp.json()
    return JSONResponse({"model": body["model"], "embeddings": [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])],
                         "prompt_eval_count": (data.get("usage") or {}).get("prompt_tokens", 0)})


@router.post("/embeddings")
async def embeddings_legacy(request: Request) -> Response:
    body = await request.json()
    dep_id, dep = _target(body.get("model"))
    if not dep or dep["engine"] == "ollama":
        target = dict(body, model=dep["model"]) if dep else body
        return _ollama_passthrough("/api/embeddings", target, stream=False)
    request._json = {"model": body["model"], "input": body.get("prompt") or ""}  # noqa: SLF001 - reuse /api/embed
    resp = await embed(request)
    data = json.loads(resp.body)
    return JSONResponse({"embedding": (data.get("embeddings") or [[]])[0]}, status_code=resp.status_code)

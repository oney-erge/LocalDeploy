"""Serves hub names over the OpenAI and Anthropic APIs by forwarding requests to the engine that runs the model.

Every engine speaks the OpenAI protocol, so one pass-through covers chat (streaming, tools,
reasoning), embeddings and rerank. The deployment is loaded on the first request for its name.
LocalDeploy's guardrails still apply: prompt-size limit, output clamp, API token, loopback only.
"""
from __future__ import annotations

import itertools
import json
import re
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import requests
from fastapi.responses import JSONResponse, Response

from ..machine import loopback
from ..streaming import ClosingStreamingResponse
from ..utils import env_int, is_loopback_url, prompt_guard_chars, require_gpu_only
from . import config, scheduler, state
from .engines import EngineError, get as get_engine


def _text_size(value: Any) -> int:
    """Characters in a request body that count toward the prompt limit (images are limited separately)."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        # "type" can also be a JSON-schema value (a dict or list) inside tool definitions.
        if isinstance(value.get("type"), str) and value["type"] in {"image_url", "image", "input_image"}:
            return 0
        return sum(_text_size(v) for v in value.values())
    if isinstance(value, list):
        return sum(_text_size(v) for v in value)
    return 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n\n".join(p["text"] for p in content or [] if isinstance(p, dict) and isinstance(p.get("text"), str))


def _joined(first: Any, second: Any) -> Any:
    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n\n{second}"
    return [part for content in (first, second) for part in
            ([{"type": "text", "text": content}] if isinstance(content, str) else content or [])]


def split_system(messages: List[Any]) -> Tuple[str, List[Any]]:
    """(the system text the conversation opens with, the messages after it), in a form every chat template takes.

    Agents send several system messages: Codex a "developer" one after its instructions, Claude Code one after the
    user's first message. Many templates (Qwen3.5) refuse any that is not the very first, and some refuse two user
    turns in a row. So the opening ones become one text, and a later one joins the user's turn at its place. It is not
    moved to the start, because that would change the beginning of the prompt and with it what the engine has cached."""
    def is_system(message: Any) -> bool:
        return isinstance(message, dict) and message.get("role") in ("system", "developer")

    opening = list(itertools.takewhile(is_system, messages))
    out: List[Any] = []
    holds_system = False  # the last turn holds system text, so a user message that follows belongs to it
    for message in messages[len(opening):]:
        later = is_system(message)
        if later:
            message = {"role": "user", "content": f"<system>\n{_text_of(message.get('content'))}\n</system>"}
        same_turn = bool(out) and all(isinstance(m, dict) and m.get("role") == "user" for m in (out[-1], message))
        if same_turn and (later or holds_system):
            out[-1] = {**out[-1], "content": _joined(out[-1].get("content"), message.get("content"))}
            holds_system = True
        else:
            out.append(message)
            holds_system = later
    return "\n\n".join(filter(None, (_text_of(m.get("content")) for m in opening))), out


def one_system_message(messages: List[Any]) -> List[Any]:
    """``split_system`` as a list of chat messages."""
    system, rest = split_system(messages)
    return [{"role": "system", "content": system}, *rest] if system else rest


_TAIL = 8192  # the end of an answer, where engines put usage and timings


def _relay(upstream: requests.Response, stream: bool, extra_headers: Optional[Dict[str, str]] = None,
           done: Optional[Callable[[bool], None]] = None, tail_to: Optional[Callable[[bytes], None]] = None) -> Response:
    """Pass an engine's answer through unchanged: server-sent events as they arrive, or the body as it is.

    ``done(uncertain)`` is called once the answer has been passed on (for a stream, when it ends); ``uncertain``
    says the engine's connection was lost first, so it may still be generating. ``tail_to`` gets the answer's last
    bytes just before."""
    finish = done or (lambda _uncertain: None)
    keep = tail_to or (lambda _tail: None)
    headers = dict(extra_headers or {})
    content_type = upstream.headers.get("content-type", "application/json")
    if stream and upstream.ok:
        def chunks() -> Iterator[bytes]:
            uncertain = False
            last = bytearray()
            try:
                for chunk in upstream.iter_content(chunk_size=None):
                    if chunk:
                        last += chunk
                        del last[:-_TAIL]
                        yield chunk
            except requests.RequestException as exc:  # a dropped engine ends the stream cleanly, not with a 500
                uncertain = True
                error = {"error": {"message": f"The model server's connection was lost mid-response: {exc}", "type": "localdeploy_error"}}
                yield f"data: {json.dumps(error)}\n\ndata: [DONE]\n\n".encode()
            finally:
                upstream.close()
                keep(bytes(last))
                finish(uncertain)

        headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return ClosingStreamingResponse(chunks(), status_code=upstream.status_code, media_type="text/event-stream", headers=headers)
    uncertain = True
    try:
        payload = upstream.content
        uncertain = False
    finally:
        upstream.close()
        keep(payload[-_TAIL:] if not uncertain else b"")
        finish(uncertain)
    return Response(content=payload, status_code=upstream.status_code, media_type=content_type.split(";")[0], headers=headers)


def error_message(value: Any, fallback: str = "The model request failed.") -> str:
    """The message in an engine's error value, whatever shape it came in (object, string or something else)."""
    error = value.get("error") if isinstance(value, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error) if error else fallback


def error_text(response: Response) -> str:
    """Why ``forward`` answered with an error."""
    return _message_in(response.body)


def _message_in(body: Any) -> str:
    text = bytes(body).decode("utf-8", "replace")
    try:
        return error_message(json.loads(text))
    except ValueError:
        return text[:2000] or "The model request failed."


class NotServed(Exception):
    """Nothing here answers for the model a request names. The message says what to do."""

    def __init__(self, message: str, status: int = 404) -> None:
        super().__init__(message)
        self.status = status


def profile_target(model: Optional[str]) -> str:
    """The deployment for a request that names no hub name: a profile, by its name or its model; a model that is in Ollama,
    by its tag; and when the request names none, the default profile or else the default name."""
    from api_server import load_config, profile_for_openai_model, resolve_profile

    from ..backends import decision
    from ..backends.ollama import full_tag
    from .engines.ollama import installed

    asked = model if isinstance(model, str) else ""
    settings = load_config()
    name, unknown = profile_for_openai_model(settings, asked)
    profile = (settings.get("profiles") or {}).get(name) or {}
    backend = str(profile.get("backend") or "ollama").lower()
    if unknown and (backend in ("ollama", decision.DECISION_BACKEND) or profile.get("managed") or not profile):
        if installed(asked):
            return config.OLLAMA_MODEL + full_tag(asked)
        raise NotServed(f"Model '{asked}' is not available here. GET /v1/models lists what is; `ollama pull {asked}` adds a model of Ollama's.")
    if not profile:
        if not asked and (found := config.default_chat()):
            return found
        raise NotServed(str(resolve_profile(settings, {"profile": name})[2]))
    if backend == decision.DECISION_BACKEND:
        raise NotServed(f"'{name}' is a decision model. It answers typed questions at POST /v1/systemone and does not generate text.", 400)
    return name


_SCHEMA_ROOM = 4000  # characters of a schema that are shown to the model, about 1,000 tokens
_NESTED = {"properties", "$defs", "definitions", "items", "prefixItems", "anyOf", "oneOf", "allOf"}


def _outline(schema: Any, depth: int) -> Any:
    """A JSON schema down to ``depth`` levels; below that a value keeps its type, description and choices."""
    if isinstance(schema, list):
        return [_outline(part, depth) for part in schema]
    if not isinstance(schema, dict):
        return schema
    out: Dict[str, Any] = {}
    for key, value in schema.items():
        if key in _NESTED:
            if depth:
                named = isinstance(value, dict) and key in ("properties", "$defs", "definitions")
                out[key] = {name: _outline(part, depth - 1) for name, part in value.items()} if named else _outline(value, depth - 1)
        elif key not in ("title", "$schema"):
            out[key] = value
    return out


def _wanted_format(response_format: Dict[str, Any]) -> Optional[str]:
    """What an answer must look like, in words for the model. Engines enforce a schema without showing it, so the model
    knows neither what a field means nor that it exists until it has to fill it in. Of 16 questions a 0.8B model answered
    6 correctly with the schema only enforced and 12 with the schema shown (docs/API_OPTIONS.md, "Structured output")."""
    if response_format.get("type") not in ("json_schema", "json_object"):
        return None
    schema = (response_format.get("json_schema") or {}).get("schema") or response_format.get("schema")
    if isinstance(schema, dict):
        for depth in (8, 4, 3, 2, 1):
            shown = json.dumps(_outline(schema, depth), ensure_ascii=False, separators=(",", ":"))
            if len(shown) <= _SCHEMA_ROOM:
                return f"Answer with JSON only. It must match this JSON schema:\n{shown}"
    return "Answer with one JSON object only."


_LOCAL_ONLY = {"profile", "context_limit", "safe_mode", "allow_clamp", "timeout_seconds", "keep_alive"}
_PATHS = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "embeddings": "/v1/embeddings", "rerank": "/v1/rerank",
          "decide": "/v1/systemone"}
_KIND_FOR = {"chat": "chat", "messages": "chat", "embeddings": "embed", "rerank": "rerank", "decide": "decision"}


_CONTEXT_OVERFLOW_TERMS = (
    "context length", "context window", "context size", "context_length_exceeded",
    "prompt is too long", "exceed_context_size", "input is too long",
)
_TOO_LONG = "Maximum context length exceeded"


def _overflows(message: str) -> bool:
    """Whether an error says that the conversation does not fit the model's context window."""
    return any(term in message.lower() for term in _CONTEXT_OVERFLOW_TERMS)


def error_response(status: int, message: str, anthropic: bool = False, code: str = "localdeploy_error") -> JSONResponse:
    if _overflows(message):  # in the words agents know: they shorten the conversation and go on, instead of failing
        status, code = 400, "context_length_exceeded"
        message = f"{'prompt is too long' if anthropic else _TOO_LONG}: {message.removeprefix(f'{_TOO_LONG}: ')}"
    if anthropic:
        return JSONResponse(status_code=status, content={"type": "error", "error": {"type": "api_error" if status >= 500 else "invalid_request_error", "message": message}})
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": "localdeploy_error", "param": None, "code": code}})


def target(model: Optional[str]) -> Optional[str]:
    """The deployment that serves ``model`` when it is a hub name or hub deployment id."""
    return config.resolve(model) if isinstance(model, str) else None


def limits(dep: Dict[str, Any]) -> Dict[str, Any]:
    """{prompt_chars, output_tokens, images, set_by}: what a deployment accepts. The lowest limit somebody set, in .env or
    for the model; without one its context window decides. Coding agents send 60,000 characters before the first question
    and write files of thousands of tokens, so there is no small default."""
    own = {**(dep.get("profile") or {}), **dep}
    where = "the profile" if dep.get("source") == "profile" else "the deployment"

    def lowest(variable: str, field: str) -> Any:
        found = [(value, source) for value, source in ((env_int(variable, 0), f"{variable} in .env"),
                                                       (int(own.get(field) or 0), f"{field} of {where}")) if value > 0]
        return min(found) if found else (None, None)

    prompt, set_by = lowest("GLOBAL_MAX_PROMPT_CHARS", "max_prompt_chars")
    if prompt is None:
        prompt, set_by = prompt_guard_chars(int(dep.get("context") or 0)), "the model's context window"
    return {"prompt_chars": prompt, "output_tokens": lowest("GLOBAL_MAX_OUTPUT_TOKENS", "max_output_tokens")[0], "set_by": set_by,
            "images": lowest("GLOBAL_MAX_IMAGES", "max_images")}


def _image_problem(messages: Any, allowed: Tuple[Optional[int], Optional[str]]) -> Optional[str]:
    """Why the pictures of a request are refused: too many of them, or one too large. Only limits somebody set count."""
    found = []
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                url = part.get("image_url")
                found.append(str((url.get("url") if isinstance(url, dict) else url) or (part.get("source") or {}).get("data") or ""))
    most, set_by = allowed
    if most and len(found) > most:
        return f"Too many images: {len(found)} exceeds configured limit {most} ({set_by})."
    megabytes = env_int("GLOBAL_MAX_IMAGE_MB", 0)
    for image in found if megabytes else []:
        size = len(image.rsplit(",", 1)[-1]) * 3 / 4 / 1048576
        if size > megabytes:
            return f"Image is too large: {size:.1f} MB exceeds configured limit {megabytes} MB (GLOBAL_MAX_IMAGE_MB in .env)."
    return None


def _show_format(messages: List[Any], response_format: Dict[str, Any]) -> List[Any]:
    """Say in the last question what the answer must look like. What comes before stays as it is, and with it what the
    engine has cached."""
    text = _wanted_format(response_format)
    last = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict) and messages[i].get("role") == "user"), None)
    if not text or last is None:
        return messages
    return [*messages[:last], {**messages[last], "content": _joined(messages[last].get("content") or "", text)}, *messages[last + 1:]]


def forward(dep_id: str, api: str, body: Dict[str, Any]) -> Response:
    anthropic = api == "messages"
    try:
        dep = config.get_deployment(dep_id)
    except EngineError as exc:
        return error_response(404, str(exc), anthropic)
    engine = get_engine(dep["engine"])
    want_kind = _KIND_FOR[api]
    if dep.get("kind", "chat") != want_kind:
        return error_response(400, f"'{body.get('model')}' is a {dep.get('kind', 'chat')} model; this endpoint needs a {want_kind} model.", anthropic)
    if anthropic and not engine.supports_anthropic:
        from ..anthropic_api import through_chat

        return through_chat(body, lambda chat: forward(dep_id, "chat", chat))
    if api in ("chat", "messages") and not (isinstance(body.get("messages"), list) and body["messages"]):
        return error_response(400, "messages must be a list with at least one message.", anthropic)
    if dep["engine"] == "ollama" and require_gpu_only():
        return error_response(400, "GPU-only mode is enabled; refusing to call Ollama, which may run a model on the CPU.", anthropic)
    if dep.get("source") == "profile":
        from api_server import load_config, resolve_profile

        refused = resolve_profile(load_config(), {"profile": dep_id})[2]
        if refused:
            return error_response(404 if "disabled" in refused else 400, refused, anthropic)
    if dep["engine"] == "strata":
        from ..utils import enable_strata

        if not enable_strata():
            return error_response(404, "The Strata backend is disabled. Set ENABLE_STRATA=true.", anthropic)
    allowed = limits(dep)
    profile = dep.get("profile") or {}
    if api in ("chat", "messages", "decide"):
        size = (_text_size(body.get("state")) + _text_size(body.get("questions")) if api == "decide" else
                _text_size(body.get("messages")) + _text_size(body.get("system")) + _text_size(body.get("tools")))
        if size > allowed["prompt_chars"]:
            return error_response(400, f"Prompt is too large: {size} characters exceeds configured limit {allowed['prompt_chars']} "
                               f"({allowed['set_by']}).", anthropic)
        schema, most = len(json.dumps(body.get("response_format") or "")), env_int("GLOBAL_MAX_RESPONSE_SCHEMA_CHARS", 0)
        if most and schema > most:
            return error_response(400, f"Response schema is too large: {schema} characters exceeds configured limit {most} "
                               "(GLOBAL_MAX_RESPONSE_SCHEMA_CHARS in .env).", anthropic)
        refused = _image_problem(body.get("messages"), allowed["images"])
        if refused:
            return error_response(400, refused, anthropic)
    started = time.monotonic()
    name = str(body.get("model") or dep_id)
    counted = _count_in(dep)

    def failed(status: int, message: str, code: str = "localdeploy_error") -> Response:
        """An answer that never came from the engine, noted in the request log like the ones that did."""
        _count_out(dep, counted)
        _record(dep, name, api, time.monotonic() - started, error=message)
        answer = error_response(status, message, anthropic, code)
        answer.headers["X-LocalDeploy-Deployment"] = dep_id
        return answer

    try:
        # A lease keeps the deployment from being evicted, idle-stopped or switched until the answer is passed on.
        run = scheduler.acquire(dep_id, reason=f"request for {name}")
    except scheduler.NoRoom as exc:
        return failed(503, f"Cannot load '{name}': {exc}", "no_room")
    except EngineError as exc:
        return failed(503, f"Cannot load '{name}': {exc}", "load_failed")
    except Exception:
        _count_out(dep, counted)
        raise
    try:
        base = engine.base_url(dep, run).rstrip("/")
    except Exception:
        scheduler.release(dep_id)
        _count_out(dep, counted)
        raise
    if not is_loopback_url(base):
        scheduler.release(dep_id)
        return failed(400, f"Refusing non-local engine URL {base}.")
    try:
        upstream_body = {k: v for k, v in body.items() if k not in _LOCAL_ONLY}
        requested = upstream_body.get("model")
        # A server that runs somewhere else can have more models than the one its profile names.
        elsewhere = dep["engine"] == "external" and dep.get("source") == "profile" and requested not in (None, dep_id)
        upstream_body["model"] = requested if elsewhere else engine.upstream_model(dep, run)
        if not engine.takes_repeat_penalty:
            upstream_body.pop("repeat_penalty", None)
        if api == "decide" and not engine.systemone_model:
            upstream_body.pop("model")  # llama-server hosts one model and answers for it
        defaults = dict(dep.get("request_defaults") or {})
        if dep["engine"] == "strata" and profile and api == "chat":
            from ..backends.strata import reasoning_fields

            defaults = {**reasoning_fields(profile), **defaults}
        for key, value in defaults.items():
            if key != "repeat_penalty" or engine.takes_repeat_penalty:
                upstream_body.setdefault(key, value)  # a client's own choice always wins
        if dep.get("show_schema", True) and api == "chat" and isinstance(upstream_body.get("response_format"), dict):
            upstream_body["messages"] = _show_format(upstream_body["messages"], upstream_body["response_format"])
        if api == "chat" and isinstance(upstream_body.get("messages"), list):
            upstream_body["messages"] = one_system_message(upstream_body["messages"])
        elif anthropic and isinstance(upstream_body.get("messages"), list):  # its opening system text has a field of its own
            system, upstream_body["messages"] = split_system(upstream_body["messages"])
            if system:
                upstream_body["system"] = "\n\n".join(filter(None, (_text_of(upstream_body.get("system")), system)))
        engine.adapt(upstream_body, api)
        clamped = None
        cap = allowed["output_tokens"]
        if cap and api == "chat" and not (upstream_body.get("max_tokens") or upstream_body.get("max_completion_tokens")):
            upstream_body["max_tokens"] = cap  # a request that names no limit must not get past one
        for key in ("max_tokens", "max_completion_tokens"):
            if cap and isinstance(upstream_body.get(key), int) and upstream_body[key] > cap:
                upstream_body[key] = clamped = cap
        stream = bool(upstream_body.get("stream"))
        headers = dict(engine.request_headers(dep))
        if anthropic:
            headers.setdefault("anthropic-version", "2023-06-01")
        state.touch(dep_id)
        try:
            upstream = loopback.post(f"{base}{_PATHS[api]}", json=upstream_body, headers=headers, stream=stream,
                                     timeout=(5, int(body.get("timeout_seconds") or dep.get("timeout_seconds") or 7200)),
                                     allow_redirects=False)
        except requests.ConnectionError:
            scheduler.release(dep_id)  # nothing answered, so nothing is running for this request
            return failed(503, f"{engine.title} is not answering at {base} for '{name}'.", "engine_down")
        except requests.Timeout:
            scheduler.release(dep_id, uncertain=True)  # the engine may still be generating
            return failed(504, f"{engine.title} did not answer in time.", "engine_timeout")
        extra = {"X-LocalDeploy-Deployment": dep_id, "X-LocalDeploy-Backend": dep["engine"]}
        if clamped:
            extra["X-LocalDeploy-Max-Tokens-Clamped"] = str(clamped)
    except Exception as exc:
        scheduler.release(dep_id, scheduler.lost_answer(exc))
        _count_out(dep, counted)
        raise
    asked = time.monotonic()
    tail = {"bytes": b""}

    def finished(uncertain: bool) -> None:
        scheduler.release(dep_id, uncertain)
        _count_out(dep, counted)
        error = "The connection to the model server was lost." if uncertain else None if upstream.ok else _message_in(tail["bytes"])
        _record(dep, name, api, time.monotonic() - asked, tail["bytes"], error)

    answer = _relay(upstream, stream, extra, done=finished, tail_to=lambda data: tail.__setitem__("bytes", data))
    if not upstream.ok and _overflows(_message_in(answer.body)):
        return error_response(400, _message_in(answer.body), anthropic)
    return answer


def _count_in(dep: Dict[str, Any]) -> Any:
    """The Monitor shows how many requests each model is answering."""
    from ..control import monitor

    return monitor.note_request_start(str(dep.get("model") or ""))


def _count_out(dep: Dict[str, Any], counted: Any) -> None:
    from ..control import monitor

    monitor.note_request_end(str(dep.get("model") or ""), counted)


def _record(dep: Dict[str, Any], name: str, api: str, elapsed: float, tail: bytes = b"", error: Optional[str] = None) -> None:
    """Put a request in the Monitor's request log (numbers only, and why it failed)."""
    try:
        from ..control import monitor

        text = tail.decode("utf-8", "ignore")
        tokens = re.findall(r'"(?:completion_tokens|output_tokens|predicted_n)"\s*:\s*(\d+)', text)
        speed = re.findall(r'"predicted_per_second"\s*:\s*([\d.]+)', text)
        out_tokens = int(tokens[-1]) if tokens else None
        tps = float(speed[-1]) if speed else (out_tokens / elapsed if out_tokens and elapsed > 0 else None)
        monitor.record_request(profile=name, model=str(dep.get("model") or ""), backend=dep.get("engine"), kind=api, success=not error, error=error,
                               elapsed_seconds=elapsed, metrics={"eval_count": out_tokens, "tokens_per_second": tps},
                               context_limit=dep.get("context"))
    except Exception:  # noqa: BLE001 - the log must never break an answer
        pass


def models_list() -> list:
    """Hub names and routers for /v1/models. ``backend``, ``model_id`` and ``supports_vision`` are what a profile's entry calls
    them (server.py): other programs choose a model by these, and it must not matter to them which of the two serves it."""
    from .clients import takes_images

    out = []
    running = {r["dep_id"] for r in scheduler.residents(max_age=10)}
    deps = config.deployments()
    for name, dep_id in sorted(config.names().items()):
        dep = deps.get(dep_id) or {}
        out.append({"id": name, "object": "model", "created": 0, "owned_by": "localdeploy",
                    "localdeploy": {"deployment": dep_id, "engine": dep.get("engine"), "kind": dep.get("kind", "chat"),
                                    "model": dep.get("model"), "loaded": dep_id in running, "context": dep.get("context"),
                                    "backend": dep.get("engine"), "model_id": dep.get("model"), "supports_vision": bool(dep) and takes_images(dep)}})
    from .routing import routers

    for name, spec in sorted(routers().items()):  # local/auto: clients call it like any chat model
        targets = sorted({r["target"] for r in spec["routes"].values()} | {spec["fallback"]} | ({spec["images"]} if spec.get("images") else set()))
        out.append({"id": name, "object": "model", "created": 0, "owned_by": "localdeploy",
                    "localdeploy": {"kind": "router", "decision": spec["decision"], "targets": targets, "fallback": spec["fallback"]}})
    return out

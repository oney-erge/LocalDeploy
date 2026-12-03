"""Subset of the Anthropic Messages protocol for profiles, translated to and from the OpenAI chat route."""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterator

from fastapi.responses import JSONResponse, StreamingResponse


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": "invalid_request_error", "message": message}})


def messages_response(body: Dict[str, Any]) -> Any:
    from .server import OpenAIChatCompletionRequest, openai_chat_completions
    # Names and Strata profiles never reach this adapter: the gateway forwards them to their engine first.
    try:
        if not isinstance(body.get("model"), str) or not isinstance(body.get("max_tokens"), int):
            raise ValueError("model and integer max_tokens are required.")
        if not isinstance(body.get("messages"), list):
            raise ValueError("messages must be an array.")
        if body.get("thinking") and body["thinking"].get("type") != "disabled":
            raise ValueError("Anthropic extended thinking is not supported by this adapter.")
        system = body.get("system")
        if isinstance(system, list):
            if any(part.get("type") != "text" for part in system):
                raise ValueError("Only text system blocks are supported.")
            system = "\n".join(part.get("text", "") for part in system)
        messages = [{"role": "system", "content": system}] if system else []
        for item in body["messages"]:
            role, content = item.get("role"), item.get("content")
            if role not in {"user", "assistant"}:
                raise ValueError("Messages must have user or assistant roles.")
            if isinstance(content, str):
                messages.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                raise ValueError("Message content must be text or an array of blocks.")
            parts, calls = [], []
            for block in content:
                kind = block.get("type")
                if kind == "text":
                    parts.append({"type": "text", "text": block.get("text", "")})
                elif kind == "image" and role == "user":
                    source = block.get("source") or {}
                    if source.get("type") != "base64":
                        raise ValueError("Only base64 images are supported.")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"}})
                elif kind == "tool_use" and role == "assistant":
                    calls.append({"id": block.get("id"), "type": "function", "function": {
                        "name": block.get("name"), "arguments": json.dumps(block.get("input", {}))}})
                elif kind == "tool_result" and role == "user":
                    if parts:
                        messages.append({"role": "user", "content": parts})
                        parts = []
                    result = block.get("content", "")
                    if isinstance(result, list):
                        if any(part.get("type") != "text" for part in result):
                            raise ValueError("Only text tool results are supported.")
                        result = "\n".join(part.get("text", "") for part in result)
                    messages.append({"role": "tool", "tool_call_id": block.get("tool_use_id"), "content": str(result)})
                else:
                    raise ValueError(f"Unsupported content block: {kind}")
            if parts or calls:
                message: Dict[str, Any] = {"role": role, "content": parts or None}
                if calls:
                    message["tool_calls"] = calls
                messages.append(message)
        tools = []
        for tool in body.get("tools") or []:
            if not tool.get("name") or not isinstance(tool.get("input_schema"), dict):
                raise ValueError("Only custom tools with an input_schema are supported.")
            tools.append({"type": "function", "function": {"name": tool["name"],
                          "description": tool.get("description", ""), "parameters": tool["input_schema"]}})
        tool_choice = (body.get("tool_choice") or {}).get("type", "auto")
        if tool_choice not in {"auto", "none"}:
            raise ValueError("Only auto and none tool choices are supported.")
        request = OpenAIChatCompletionRequest(model=body["model"], messages=messages, tools=tools,
                    tool_choice=tool_choice, max_tokens=body["max_tokens"], temperature=body.get("temperature"),
                    top_p=body.get("top_p"), stream=False)
        result = openai_chat_completions(request)
        if isinstance(result, JSONResponse):
            parsed = json.loads(result.body)
            return _error(parsed.get("error", {}).get("message", "LocalDeploy request failed"), result.status_code)
        message = result["choices"][0]["message"]
        content = []
        if message.get("content"):
            content.append({"type": "text", "text": message["content"]})
        for call in message.get("tool_calls", []):
            content.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                            "input": json.loads(call["function"]["arguments"])})
        stop = "tool_use" if message.get("tool_calls") else ("max_tokens" if result["choices"][0]["finish_reason"] == "length" else "end_turn")
        usage = result.get("usage", {})
        response = {"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
                    "model": body["model"], "content": content, "stop_reason": stop, "stop_sequence": None,
                    "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        return _error(str(exc))

    if not body.get("stream"):
        return response

    # The backend is called non-streaming for this adapter. Emit valid
    # SSE events after generation, including tool-use blocks and token usage.
    def stream() -> Iterator[str]:
        def event(name: str, data: Dict[str, Any]) -> str:
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        start = dict(response, content=[], stop_reason=None, usage={"input_tokens": response["usage"]["input_tokens"], "output_tokens": 0})
        yield event("message_start", {"type": "message_start", "message": start})
        for index, block in enumerate(content):
            if block["type"] == "text":
                initial, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
            else:
                initial = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"], ensure_ascii=False)}
            yield event("content_block_start", {"type": "content_block_start", "index": index, "content_block": initial})
            yield event("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
            yield event("content_block_stop", {"type": "content_block_stop", "index": index})
        yield event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                       "usage": {"output_tokens": response["usage"]["output_tokens"]}})
        yield event("message_stop", {"type": "message_stop"})
    return StreamingResponse(stream(), media_type="text/event-stream")

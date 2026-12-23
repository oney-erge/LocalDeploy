"""The Anthropic Messages API for engines that only speak OpenAI's: translated to a chat request and back."""
from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, Iterator

from fastapi.responses import JSONResponse, Response, StreamingResponse


def through_chat(body: Dict[str, Any], ask: Callable[[Dict[str, Any]], Response]) -> Response:
    """Answer ``body``, a Messages request, with ``ask``, which takes a chat request and answers in OpenAI's shape."""
    from .hub.proxy import error_response, error_text

    try:
        if not isinstance(body.get("messages"), list):
            raise ValueError("messages must be an array.")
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
                elif kind in ("thinking", "redacted_thinking") and role == "assistant":
                    continue  # what the model thought earlier is not part of the conversation in the chat API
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
        choice = body.get("tool_choice") or {}
        request = {"model": body.get("model"), "messages": messages, "stream": False, **{
            key: value for key, value in (("max_tokens", body.get("max_tokens")), ("temperature", body.get("temperature")),
                                          ("top_p", body.get("top_p")), ("stop", body.get("stop_sequences"))) if value is not None}}
        if tools:
            request.update(tools=tools, tool_choice={"any": "required", "tool": {"type": "function", "function": {"name": choice.get("name")}}}.get(
                choice.get("type"), choice.get("type") or "auto"))
        if (body.get("thinking") or {}).get("type") == "disabled":
            request["chat_template_kwargs"] = {"enable_thinking": False}
        answer = ask(request)
        if answer.status_code >= 400:
            return error_response(answer.status_code, error_text(answer), True)
        result = json.loads(answer.body)
        message = result["choices"][0]["message"]
        content = []
        if message.get("content"):
            content.append({"type": "text", "text": message["content"]})
        for call in message.get("tool_calls") or []:
            content.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                            "input": json.loads(call["function"]["arguments"])})
        stop = "tool_use" if message.get("tool_calls") else ("max_tokens" if result["choices"][0]["finish_reason"] == "length" else "end_turn")
        usage = result.get("usage") or {}
        response = {"id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
                    "model": body.get("model"), "content": content, "stop_reason": stop, "stop_sequence": None,
                    "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}}
    except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        return error_response(400, str(exc), True)

    if not body.get("stream"):
        return JSONResponse(response)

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

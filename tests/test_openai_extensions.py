from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient

import api_server
from api_server import app
from localdeploy.backends import ollama

client = TestClient(app)


def test_hub_responses_routes_and_streams_tool_calls(monkeypatch):
    from fastapi.responses import JSONResponse, StreamingResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment" if name == "local/chat" else None)
    captured = []
    def forward(dep_id, kind, body):
        captured.append((dep_id, kind, body))
        call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"id":1}'}}
        if not body["stream"]:
            return JSONResponse({"choices": [{"message": {"content": "Hello", "tool_calls": [call]}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        data = {"choices": [{"delta": {"content": "Hello", "tool_calls": [call]}}]}
        return StreamingResponse(iter([f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n"]), media_type="text/event-stream")
    monkeypatch.setattr(proxy, "forward", forward)
    body = {"model": "local/chat", "input": "Hi"}
    response = client.post("/v1/responses", json=body)
    assert response.status_code == 200 and response.json()["output"][1]["name"] == "lookup"
    assert response.json()["usage"]["total_tokens"] == 5
    streamed = client.post("/v1/responses", json={**body, "stream": True})
    assert "event: response.output_text.delta" in streamed.text
    assert "event: response.function_call_arguments.done" in streamed.text
    assert "event: response.completed" in streamed.text
    assert captured[0][0:2] == ("deployment", "chat")


def test_hub_responses_stream_reports_empty_answer(monkeypatch):
    from fastapi.responses import StreamingResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment")
    monkeypatch.setattr(proxy, "forward", lambda *args: StreamingResponse(iter(["data: [DONE]\n\n"])))
    response = client.post("/v1/responses", json={"model": "local/chat", "input": "Hi", "stream": True})
    assert "event: response.failed" in response.text
    assert "model returned no answer" in response.text


def test_hub_responses_puts_parallel_function_calls_in_one_assistant_turn(monkeypatch):
    from fastapi.responses import JSONResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment")
    captured = []

    def forward(dep_id, kind, body):
        captured.append(body)
        return JSONResponse({"choices": [{"message": {"content": "Done"}}]})

    monkeypatch.setattr(proxy, "forward", forward)
    items = [
        {"role": "user", "content": "Look up both"},
        {"type": "function_call", "call_id": "call_a", "name": "lookup", "arguments": '{"id":1}'},
        {"type": "function_call", "call_id": "call_b", "name": "lookup", "arguments": '{"id":2}'},
        {"type": "function_call_output", "call_id": "call_a", "output": "one"},
        {"type": "function_call_output", "call_id": "call_b", "output": "two"},
    ]
    assert client.post("/v1/responses", json={"model": "local/chat", "input": items}).status_code == 200
    messages = captured[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
    assert [c["id"] for c in messages[1]["tool_calls"]] == ["call_a", "call_b"]


def test_hub_responses_serve_codex(monkeypatch):
    """The shapes Codex 0.149 sends and reads, recorded from the program itself."""
    from fastapi.responses import JSONResponse, StreamingResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment")
    captured = []
    calls = [{"id": "call_9", "type": "function", "function": {"name": "mcp__docs__fetch", "arguments": "{}"}},
             {"id": "call_10", "type": "function", "function": {"name": "exec_command", "arguments": "{}"}}]

    def forward(dep_id, kind, body):
        captured.append(body)
        if not body["stream"]:
            return JSONResponse({"choices": [{"message": {"content": None, "tool_calls": calls}}]})
        data = {"choices": [{"delta": {"tool_calls": [{**c, "index": i} for i, c in enumerate(calls)]}}]}
        return StreamingResponse(iter([f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n"]), media_type="text/event-stream")

    monkeypatch.setattr(proxy, "forward", forward)
    text = lambda kind, value: [{"type": kind, "text": value}]  # noqa: E731
    body = {
        "model": "local/coder", "instructions": "You are Codex.", "tool_choice": "auto",
        "tools": [
            {"type": "function", "name": "exec_command", "description": "run", "parameters": {"type": "object"}, "strict": False},
            {"type": "namespace", "name": "mcp__docs", "description": "docs", "tools": [
                {"type": "function", "name": "fetch", "description": "get", "parameters": {"type": "object"}}]},
            {"type": "web_search", "external_web_access": False}],
        "input": [
            {"type": "message", "role": "developer", "content": text("input_text", "Permissions")},
            {"type": "message", "role": "user", "content": text("input_text", "Read the docs")},
            {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
            {"type": "message", "role": "assistant", "content": text("output_text", "I will look.")},
            {"type": "function_call", "call_id": "call_1", "namespace": "mcp__docs", "name": "fetch", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": text("input_text", "The page")}],
    }
    answer = client.post("/v1/responses", json=body)
    assert answer.status_code == 200
    sent = captured[0]
    assert [t["function"]["name"] for t in sent["tools"]] == ["exec_command", "mcp__docs__fetch"], "web_search has nobody to run it"
    assert [m["role"] for m in sent["messages"]] == ["system", "developer", "user", "assistant", "tool"]
    assert sent["messages"][3]["content"] == text("text", "I will look.")
    assert sent["messages"][3]["tool_calls"][0]["function"]["name"] == "mcp__docs__fetch"
    assert sent["messages"][4]["content"] == "The page"
    expected = [("mcp__docs", "fetch"), (None, "exec_command")]
    assert [(o.get("namespace"), o["name"]) for o in answer.json()["output"]] == expected
    streamed = client.post("/v1/responses", json={**body, "stream": True}).text
    done = json.loads(streamed.split("event: response.completed\ndata: ")[1].split("\n")[0])["response"]["output"]
    assert [(o.get("namespace"), o["name"]) for o in done] == expected
    client.post("/v1/responses", json={**body, "tool_choice": {"type": "function", "namespace": "mcp__docs", "name": "fetch"}})
    assert captured[-1]["tool_choice"] == {"type": "function", "function": {"name": "mcp__docs__fetch"}}


def test_hub_responses_stream_asks_for_usage_and_names_the_profile(monkeypatch):
    from fastapi.responses import StreamingResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment" if name == "local/chat" else None)
    captured = []
    chunks = [{"choices": [{"delta": {"content": "Hi"}}]}, {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 1}}]

    def forward(dep_id, kind, body):
        captured.append(body)
        return StreamingResponse(iter(["".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"]))

    monkeypatch.setattr(proxy, "forward", forward)
    response = client.post("/v1/responses", json={"model": "gpt-4o", "profile": "local/chat", "input": "Hi", "stream": True})
    assert captured[0]["stream_options"] == {"include_usage": True}
    assert captured[0]["model"] == "local/chat"
    completed = [line for line in response.text.splitlines() if line.startswith("data:") and "response.completed" in line]
    assert json.loads(completed[0][5:])["response"]["usage"]["input_tokens"] == 7


def test_hub_responses_reports_incomplete_when_the_token_limit_ends_the_reasoning(monkeypatch):
    from fastapi.responses import JSONResponse, StreamingResponse
    from localdeploy.hub import proxy

    monkeypatch.setattr(api_server, "_hub_target", lambda name: "deployment")
    reasoning = {"choices": [{"delta": {"reasoning_content": "Thinking"}, "finish_reason": "length"}]}

    def forward(dep_id, kind, body):
        if body["stream"]:
            return StreamingResponse(iter([f"data: {json.dumps(reasoning)}\n\ndata: [DONE]\n\n"]))
        return JSONResponse({"choices": [{"message": {"content": "", "reasoning_content": "Thinking"}, "finish_reason": "length"}]})

    monkeypatch.setattr(proxy, "forward", forward)
    body = {"model": "local/think", "input": "Hi"}
    result = client.post("/v1/responses", json=body)
    assert result.status_code == 200
    assert result.json()["status"] == "incomplete" and result.json()["incomplete_details"] == {"reason": "max_output_tokens"}
    streamed = client.post("/v1/responses", json={**body, "stream": True}).text
    assert "event: response.incomplete" in streamed and "response.failed" not in streamed


def test_vision_route_runs_the_model_call_off_the_event_loop(monkeypatch):
    import asyncio

    loops = []

    def run_local_request(kind, payload):
        try:  # a worker thread has no running loop; the event loop's thread would
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            pass
        return _success(response="A cat")

    monkeypatch.setattr(api_server, "run_local_request", run_local_request)
    response = client.post("/vision", json={"prompt": "What is this?", "images_base64": ["aGk="]})
    assert response.status_code == 200 and response.json()["response"] == "A cat" and loops == []


def _success(**overrides):
    value = {
        "success": True,
        "backend": "ollama",
        "profile": "gemma3_4b_ollama_safe",
        "model": "gemma3:4b",
        "response": "",
        "tool_calls": [],
        "metrics": {"prompt_eval_count": 4, "eval_count": 2, "tokens_per_second": 20.0},
        "estimated_prompt_tokens": 4,
    }
    value.update(overrides)
    return value


def test_chat_completions_returns_normalized_tool_call(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "run_local_request",
        lambda kind, payload: _success(
            tool_calls=[{"function": {"name": "weather", "arguments": {"city": "Austin"}}}]
        ),
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3_4b_ollama_safe",
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
        },
    )
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Austin"}'


def test_responses_endpoint_returns_function_call_item(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "run_local_request",
        lambda kind, payload: _success(
            tool_calls=[{"id": "call_1", "function": {"name": "lookup", "arguments": "{\"id\":1}"}}]
        ),
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "gemma3_4b_ollama_safe",
            "input": "Look it up",
            "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        },
    )
    body = response.json()
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["output"][0]["type"] == "function_call"
    assert body["output"][0]["name"] == "lookup"


def test_responses_stream_emits_progressive_typed_events(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "stream_ollama_events",
        lambda prepared: iter(
            [
                {"content": "hello ", "tool_calls": [], "done": False, "metrics": None},
                {
                    "content": "world",
                    "tool_calls": [],
                    "done": True,
                    "done_reason": "stop",
                    "metrics": {"prompt_eval_count": 3, "eval_count": 2},
                },
            ]
        ),
    )
    response = client.post(
        "/v1/responses",
        json={"model": "gemma3_4b_ollama_safe", "input": "Say hello", "stream": True},
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("event: response.output_text.delta") == 2
    assert "event: response.completed" in response.text
    assert '"output_text": "hello world"' in response.text


def test_chat_completions_stream_feeds_monitor(monkeypatch) -> None:
    # Regression: streaming responses bypassed run_local_request entirely, so
    # the Monitor tab's request log/alerts never saw streamed traffic - likely
    # the majority of real OpenAI-compatible client usage (Continue, Cline, etc).
    from localdeploy.control import monitor

    monkeypatch.setattr(
        api_server,
        "stream_ollama_events",
        lambda prepared: iter(
            [
                {"content": "hi", "tool_calls": [], "done": False, "metrics": None},
                {"content": "", "tool_calls": [], "done": True, "done_reason": "stop",
                 "metrics": {"prompt_eval_count": 5, "eval_count": 3, "tokens_per_second": 12.0}},
            ]
        ),
    )
    calls = []
    monkeypatch.setattr(monitor, "record_request", lambda **kwargs: calls.append(kwargs))
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gemma3_4b_ollama_safe", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert len(calls) == 1
    assert calls[0]["success"] is True
    assert calls[0]["kind"] == "chat"
    assert calls[0]["metrics"]["tokens_per_second"] == 12.0
    assert monitor._active_requests == {}


def test_chat_completions_stream_error_still_feeds_monitor(monkeypatch) -> None:
    from localdeploy.backends.ollama import BackendCallError
    from localdeploy.control import monitor

    def _boom(prepared):
        raise BackendCallError("Ollama is not running or is unreachable.")
        yield  # pragma: no cover - unreachable, keeps this a generator

    monkeypatch.setattr(api_server, "stream_ollama_events", _boom)
    calls = []
    monkeypatch.setattr(monitor, "record_request", lambda **kwargs: calls.append(kwargs))
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gemma3_4b_ollama_safe", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert len(calls) == 1
    assert calls[0]["success"] is False
    assert "unreachable" in calls[0]["error"]
    assert monitor._active_requests == {}


def test_responses_stream_feeds_monitor(monkeypatch) -> None:
    from localdeploy.control import monitor

    monkeypatch.setattr(
        api_server,
        "stream_ollama_events",
        lambda prepared: iter(
            [
                {"content": "hello ", "tool_calls": [], "done": False, "metrics": None},
                {"content": "world", "tool_calls": [], "done": True, "done_reason": "stop",
                 "metrics": {"prompt_eval_count": 3, "eval_count": 2, "ttft_ms": 150.0}},
            ]
        ),
    )
    calls = []
    monkeypatch.setattr(monitor, "record_request", lambda **kwargs: calls.append(kwargs))
    response = client.post(
        "/v1/responses",
        json={"model": "gemma3_4b_ollama_safe", "input": "Say hello", "stream": True},
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert len(calls) == 1
    assert calls[0]["success"] is True
    assert calls[0]["metrics"]["ttft_ms"] == 150.0
    assert monitor._active_requests == {}


def test_embeddings_base64_is_little_endian_float32(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "embed_ollama",
        lambda *args, **kwargs: {"embeddings": [[1.0, -2.0]], "prompt_eval_count": 1},
    )
    response = client.post(
        "/v1/embeddings",
        json={"model": "gemma3_4b_ollama_safe", "input": "x", "encoding_format": "base64"},
    )
    encoded = response.json()["data"][0]["embedding"]
    assert base64.b64decode(encoded).hex() == "0000803f000000c0"


class _OllamaResponse:
    ok = True
    status_code = 200
    text = ""

    def json(self):
        return {
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {"id": 1}}}],
            },
            "eval_count": 20,
            "eval_duration": 2_000_000_000,
            "prompt_eval_count": 5,
            "prompt_eval_duration": 500_000_000,
            "done_reason": "stop",
        }


def test_ollama_detailed_forwards_tools_and_records_native_rate(monkeypatch) -> None:
    captured = {}

    def fake_post(url, json, timeout):
        captured["payload"] = json
        return _OllamaResponse()

    monkeypatch.setattr(ollama.requests, "post", fake_post)
    prepared = {
        "profile": {"base_url": "http://127.0.0.1:11434"},
        "model": "model",
        "messages": [{"role": "user", "content": "Use a tool"}],
        "system_prompt": "",
        "prompt": "Use a tool",
        "images_base64": [],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
        "tool_choice": "auto",
        "context_limit_used": 2048,
        "max_output_tokens_used": 128,
        "temperature": 0,
        "top_p": 1,
        "repeat_penalty": 1,
        "num_gpu": None,
        "timeout_seconds": 30,
        "response_format": None,
    }
    result = ollama.call_ollama_detailed(prepared)
    assert captured["payload"]["tools"][0]["function"]["name"] == "lookup"
    assert result["tool_calls"][0]["function"]["name"] == "lookup"
    assert result["metrics"]["tokens_per_second"] == 10.0

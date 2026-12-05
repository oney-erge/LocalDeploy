"""The Ollama-compatible API's translation between Ollama and OpenAI formats."""
from __future__ import annotations

import json

from localdeploy.hub import ollama_api


def test_messages_get_tool_call_ids_and_images():
    msgs = [
        {"role": "user", "content": "look", "images": ["AAAA"]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {"path": "a.py"}}}]},
        {"role": "tool", "content": "print(1)"},
    ]
    out = ollama_api.to_openai_messages(msgs, system="be brief")
    assert out[0] == {"role": "system", "content": "be brief"}
    assert out[1]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    call = out[2]["tool_calls"][0]
    assert call["function"] == {"name": "read", "arguments": json.dumps({"path": "a.py"})}
    assert out[3]["tool_call_id"] == call["id"], "tool results are matched to calls in order"


def test_options_format_and_think_map_to_openai_fields():
    body = ollama_api.to_openai_body({"options": {"temperature": 0.2, "num_predict": 64, "num_ctx": 9999}, "format": {"type": "object"},
                                      "think": False, "stream": False, "tools": [{"type": "function"}]}, "up", [])
    assert body["temperature"] == 0.2 and body["max_tokens"] == 64 and "num_ctx" not in body
    assert body["response_format"]["type"] == "json_schema" and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["tools"] and body["stream"] is False


class _Stream:
    ok, status_code = True, 200

    def __init__(self, events):
        self.events = events

    def iter_lines(self):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode()
        yield b"data: [DONE]"

    def close(self):
        pass


def test_streamed_answer_becomes_ndjson_with_tool_calls_at_the_end():
    events = [
        {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"x\"}"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
    ]
    resp = ollama_api._answer("local/coder", _Stream(events), True, 0.0, "message")  # noqa: SLF001
    import asyncio

    async def collect():
        return [json.loads(chunk) async for chunk in resp.body_iterator]

    lines = asyncio.run(collect())
    assert lines[0]["message"]["thinking"] == "hmm" and lines[1]["message"]["content"] == "Hi"
    final = lines[-1]
    assert final["done"] is True and final["eval_count"] == 3 and final["prompt_eval_count"] == 5
    assert final["message"]["tool_calls"] == [{"function": {"name": "read", "arguments": {"path": "x"}}}]


def test_heartbeat_answers_like_ollama():
    from fastapi.testclient import TestClient

    import api_server

    resp = TestClient(api_server.app).head("/")
    assert resp.status_code == 200


def test_a_browser_at_the_gateway_address_lands_on_the_web_ui():
    from fastapi.testclient import TestClient

    import api_server

    client = TestClient(api_server.app)
    page = client.get("/", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}, follow_redirects=False)
    assert page.status_code == 307 and page.headers["location"] == "/ui/"
    for accept in ("*/*", "application/json", None):  # curl, Ollama's clients and libraries: the heartbeat, unchanged
        headers = {"Accept": accept} if accept else {}
        resp = client.get("/", headers=headers, follow_redirects=False)
        assert resp.status_code == 200 and resp.text == "Ollama is running (LocalDeploy)"

"""Anthropic Messages for profiles (translated onto the OpenAI chat route) and context-overflow errors."""
import json

from fastapi.testclient import TestClient

import api_server
from localdeploy.backends import ollama

client = TestClient(api_server.app)


class FakeResponse:
    def __init__(self, data, status_code=200):
        self.data = data
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = json.dumps(data)

    def json(self):
        return self.data


def test_anthropic_messages_and_tool_replay(monkeypatch):
    payloads = []

    def post(url, **kwargs):
        payloads.append(kwargs["json"])
        return FakeResponse({"message": {"content": "", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"path": "a"}}}]}, "done": True})

    monkeypatch.setattr(ollama.requests, "post", post)
    body = {"model": "gemma3_4b_ollama_safe", "max_tokens": 100,
            "messages": [{"role": "user", "content": "Read a file"}],
            "tools": [{"name": "read_file", "input_schema": {"type": "object"}}]}
    response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    message = response.json()
    assert message["stop_reason"] == "tool_use"
    block = message["content"][0]
    assert block["type"] == "tool_use" and block["input"] == {"path": "a"}
    assert payloads[-1]["tools"][0]["function"]["name"] == "read_file"

    body["messages"].extend([{"role": "assistant", "content": [block]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block["id"], "content": "hello"}]}])
    body["stream"] = True
    streamed = client.post("/v1/messages", json=body)
    assert streamed.status_code == 200
    assert "event: message_start" in streamed.text
    assert '"type": "input_json_delta"' in streamed.text
    assert "event: message_stop" in streamed.text
    replayed = payloads[-1]["messages"][-1]
    assert replayed["role"] == "tool" and replayed["tool_name"] == "read_file"


def test_anthropic_auth_header(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    response = client.post("/v1/messages", headers={"x-api-key": "secret"}, json={})
    assert response.status_code == 400
    assert client.post("/v1/messages", headers={"x-api-key": "wrong"}, json={}).status_code == 401


def test_context_overflow_is_a_recognizable_400(monkeypatch):
    monkeypatch.setattr(ollama.requests, "post", lambda url, **kwargs: FakeResponse(
        {"error": "the input length exceeds the context length"}, status_code=400))
    response = client.post("/v1/chat/completions", json={
        "model": "gemma3_4b_ollama_safe", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"

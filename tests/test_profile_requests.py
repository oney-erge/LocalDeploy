"""What an engine receives when a client asks a profile, and what the client gets back.

Profiles on llama.cpp and on servers run elsewhere take the same path as names (``hub/proxy.py``). They had one of their own,
which dropped pictures without a word, sent a conversation as one message, and held a streamed answer back until it was complete."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from localdeploy import server
from localdeploy.hub import proxy, scheduler

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
PICTURE = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "Person", "schema": {
    "type": "object", "properties": {"age": {"type": "integer", "description": "in years"}}, "required": ["age"]}}}
client = TestClient(server.app)


class Answer:
    ok, status_code, headers = True, 200, {"content-type": "application/json"}
    content = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 7, "completion_tokens": 2}, "timings": {"predicted_per_second": 40.0}}).encode()

    def iter_content(self, chunk_size=None):
        for word in ("o", "k"):
            yield b'data: {"choices":[{"delta":{"content":"%s"}}]}\n\n' % word.encode()
        yield b"data: [DONE]\n\n"

    def close(self):
        pass


@pytest.fixture(autouse=True)
def engine(monkeypatch, tmp_path):
    """Records every request that reaches an engine."""
    model = tmp_path / "Seeing-8B.gguf"
    model.write_bytes(b"GGUF")
    profiles = {
        "seeing": {"backend": "llamacpp", "managed": True, "model_id": str(model), "supports_vision": True, "context_limit": 8192,
                   "max_output_tokens": 2048, "max_prompt_chars": 30000, "max_images": 2, "temperature": 0.2, "top_p": 0.9,
                   "repeat_penalty": 1.05, "think": False, "timeout_seconds": 300},
        "studio": {"backend": "lmstudio", "model_id": "loaded-there", "base_url": "http://127.0.0.1:1234", "api_key": "s3cret"},
        "off": {"backend": "llamacpp", "managed": True, "model_id": str(model), "enabled": False}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"version": 1, "default_profile": "studio",
                                "profiles": {name: {"enabled": True, **profile} for name, profile in profiles.items()}}), encoding="utf-8")
    for name, value in (("CONFIG_PATH", str(path)), ("DEFAULT_MODEL_PROFILE", ""), ("ENABLE_LLAMA_CPP", "true")):
        monkeypatch.setenv(name, value)
    for name in ("GLOBAL_MAX_OUTPUT_TOKENS", "GLOBAL_MAX_PROMPT_CHARS", "GLOBAL_MAX_IMAGES", "GLOBAL_MAX_IMAGE_MB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scheduler, "ensure_ready", lambda dep_id, reason="": {"base_url": "http://127.0.0.1:8123"})
    sent = []
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **options: sent.append({**options, "url": url, "body": json}) or Answer())
    return sent


def _chat(model="seeing", content="hi", **body):
    messages = body.pop("messages", [{"role": "user", "content": content}])
    return client.post("/v1/chat/completions", json={"model": model, "messages": messages, **body})


def test_a_picture_reaches_the_model(engine):
    content = [{"type": "text", "text": "What is this?"}, PICTURE]
    assert _chat(content=content).status_code == 200
    assert engine[-1]["body"]["messages"] == [{"role": "user", "content": content}]
    assert client.post("/vision", json={"profile": "seeing", "prompt": "What is this?", "images_base64": [PNG]}).json()["success"] is True
    assert engine[-1]["body"]["messages"] == [{"role": "user", "content": content}]


def test_a_conversation_keeps_its_turns_and_tools(engine):
    turns = [{"role": "system", "content": "s"}, {"role": "user", "content": "My name is Ada."}, {"role": "assistant", "content": "Hi Ada."},
             {"role": "user", "content": "What is my name?"}]
    tools = [{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}]
    _chat(messages=turns, tools=tools)
    assert engine[-1]["body"]["messages"] == turns and engine[-1]["body"]["tools"] == tools


def test_the_profile_speaks_where_the_client_is_silent(engine):
    _chat()
    body = engine[-1]["body"]
    assert {k: body[k] for k in ("temperature", "top_p", "repeat_penalty", "max_tokens")} == {
        "temperature": 0.2, "top_p": 0.9, "repeat_penalty": 1.05, "max_tokens": 2048}
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and engine[-1]["timeout"][1] == 300
    _chat(temperature=0.7, repeat_penalty=1.2, max_tokens=50, timeout_seconds=60)
    assert {k: engine[-1]["body"][k] for k in ("temperature", "repeat_penalty", "max_tokens")} == {"temperature": 0.7, "repeat_penalty": 1.2, "max_tokens": 50}
    assert engine[-1]["timeout"][1] == 60 and "timeout_seconds" not in engine[-1]["body"]


def test_the_model_is_told_what_a_structured_answer_must_look_like(engine):
    """The engine enforces the schema without showing it to the model, and the field's meaning is only in the schema."""
    _chat(content="Bob is 5.", response_format=SCHEMA, context_limit=8192, allow_clamp=True)
    body = engine[-1]["body"]
    assert body["response_format"] == SCHEMA and body["messages"][0]["content"].startswith("Bob is 5.\n\nReturn only valid JSON.")
    assert "- age: integer - in years" in body["messages"][0]["content"] and "context_limit" not in body


def test_a_streamed_answer_arrives_in_pieces(engine):
    with client.stream("POST", "/v1/chat/completions", json={"model": "seeing", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as answer:
        assert [json.loads(line[6:])["choices"][0]["delta"]["content"] for line in answer.iter_lines() if line.startswith("data: {")] == ["o", "k"]
    assert engine[-1]["body"]["stream"] is True


@pytest.mark.parametrize("path, body", [
    ("/v1/messages", {"max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/responses", {"input": "hi"}),
    ("/chat", {"prompt": "hi"}),
])
def test_every_api_reaches_the_profile(engine, path, body):
    answer = client.post(path, json={"profile" if path == "/chat" else "model": "seeing", **body})
    assert answer.status_code == 200, answer.text
    assert [m["content"] for m in engine[-1]["body"]["messages"]] == ["hi"]


def test_limits_somebody_set_still_hold(engine, monkeypatch):
    refused = _chat(content="x" * 30001)
    assert refused.status_code == 400 and "30000 (max_prompt_chars of the profile)" in refused.json()["error"]["message"]
    refused = _chat(content=[PICTURE] * 3)
    assert refused.status_code == 400 and "Too many images: 3 exceeds configured limit 2" in refused.json()["error"]["message"]
    monkeypatch.setenv("GLOBAL_MAX_IMAGE_MB", "1")
    large = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 2_000_000}}
    assert "Image is too large" in _chat(content=[large]).json()["error"]["message"]
    assert engine == []
    monkeypatch.setenv("GLOBAL_MAX_OUTPUT_TOKENS", "100")
    _chat()
    _chat(max_tokens=9000)
    assert [sent["body"]["max_tokens"] for sent in engine] == [100, 100]


def test_a_server_run_elsewhere_gets_its_key_and_the_model_asked_for(engine):
    _chat("studio")
    _chat("another-one-there")  # not a profile, so the default profile's server is asked for it
    assert [sent["body"]["model"] for sent in engine] == ["loaded-there", "another-one-there"]
    assert all(sent["headers"]["Authorization"] == "Bearer s3cret" for sent in engine)
    assert "s3cret" not in client.get("/hub/deployments").text


def test_a_profile_that_cannot_answer_says_why(engine, monkeypatch):
    assert _chat("off").status_code == 404 and "disabled" in _chat("off").json()["error"]["message"]
    monkeypatch.setenv("REQUIRE_GPU_ONLY", "true")
    assert "GPU-only mode" in _chat().json()["error"]["message"]
    monkeypatch.delenv("REQUIRE_GPU_ONLY")
    monkeypatch.setenv("DEFAULT_MODEL_PROFILE", "seeing")
    unknown = _chat("no-such-model")
    assert unknown.status_code == 404 and "Model 'no-such-model' is not available here" in unknown.json()["error"]["message"]
    assert engine == []


def test_a_native_request_is_counted_once(engine):
    from localdeploy.control import monitor

    before = len(monitor._request_history)  # noqa: SLF001
    result = client.post("/chat", json={"profile": "seeing", "prompt": "hi"}).json()
    assert result["response"] == "ok" and result["metrics"]["tokens_per_second"] == 40.0
    assert len(monitor._request_history) == before + 1  # noqa: SLF001

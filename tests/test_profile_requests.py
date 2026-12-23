"""What an engine receives when a client asks a profile, and what the client gets back.

Profiles take the same path as names (``hub/proxy.py``). They had one of their own, which dropped pictures without a word, sent
a conversation as one message, and held a streamed answer back until it was complete."""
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
    headers = {"content-type": "application/json"}

    def __init__(self, message=None, status_code=200, body=None):
        self.ok, self.status_code = status_code < 400, status_code
        self.content = json.dumps(body or {
            "choices": [{"message": {"role": "assistant", "content": "ok", **(message or {})}, "finish_reason": "stop"}],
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
        "small": {"backend": "ollama", "model_id": "tiny", "context_limit": 16384, "safe_context_limit": 8192, "repeat_penalty": 1.1,
                  "temperature": 0.3, "think": False},
        "second": {"backend": "ollama", "model_id": "tiny", "base_url": "http://127.0.0.1:11999", "context_limit": 4096},
        "judge": {"backend": "decision", "model_id": "org/router"},
        "off": {"backend": "llamacpp", "managed": True, "model_id": str(model), "enabled": False}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"version": 1, "default_profile": "studio",
                                "profiles": {name: {"enabled": True, **profile} for name, profile in profiles.items()}}), encoding="utf-8")
    for name, value in (("CONFIG_PATH", str(path)), ("DEFAULT_MODEL_PROFILE", ""), ("ENABLE_LLAMA_CPP", "true")):
        monkeypatch.setenv(name, value)
    for name in ("GLOBAL_MAX_OUTPUT_TOKENS", "GLOBAL_MAX_PROMPT_CHARS", "GLOBAL_MAX_IMAGES", "GLOBAL_MAX_IMAGE_MB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scheduler, "ensure_ready", lambda dep_id, reason="": {"base_url": "http://127.0.0.1:8123"})
    sent = Sent()
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **options: sent.append({**options, "url": url, "body": json}) or sent.answer)
    return sent


class Sent(list):
    answer = Answer()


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


@pytest.mark.parametrize("profile", ["seeing", "small", "studio"])
def test_the_model_is_shown_what_a_structured_answer_must_look_like(engine, profile):
    """Every engine enforces the schema without showing it to the model, and what a field means is only in the schema."""
    turns = [{"role": "user", "content": "My name is Ada."}, {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "Bob is 5."}]
    _chat(profile, messages=turns, response_format=SCHEMA, context_limit=8192, allow_clamp=True)
    body = engine[-1]["body"]
    assert body["response_format"] == SCHEMA and body["messages"][:2] == turns[:2] and "context_limit" not in body
    said, _, shown = body["messages"][2]["content"].partition("\n\nAnswer with JSON only. It must match this JSON schema:\n")
    assert said == "Bob is 5." and json.loads(shown) == SCHEMA["json_schema"]["schema"]
    _chat(profile, response_format={"type": "text"})
    assert engine[-1]["body"]["messages"] == [{"role": "user", "content": "hi"}], "plain text was asked for"


def test_a_large_schema_is_shown_without_its_deepest_details():
    leaf = {"type": "object", "properties": {f"f{i}": {"type": "string", "description": "x" * 40} for i in range(30)}}
    steps = {"type": "array", "description": "what to do", "items": {"type": "object", "properties": {f"tool{i}": leaf for i in range(20)}}}
    schema = {"type": "object", "title": "Plan", "properties": {"steps": steps, "title": {"type": "string", "enum": ["a", "b"]}}, "required": ["steps"]}
    text = proxy._wanted_format({"type": "json_schema", "json_schema": {"schema": schema}})  # noqa: SLF001
    shown = json.loads(text.split("\n", 1)[1])
    assert len(text) < 4100 and len(json.dumps(schema)) > 40000
    assert shown["required"] == ["steps"] and shown["properties"]["title"] == {"type": "string", "enum": ["a", "b"]}, "a field may be called title"
    assert shown["properties"]["steps"]["description"] == "what to do" and "tool3" in json.dumps(shown) and "f3" not in json.dumps(shown)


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


def test_an_ollama_profile_gets_what_its_api_would_ignore(engine):
    """Ollama takes no context, repeat penalty, tool choice or max_completion_tokens with a request, and has two switches for thinking."""
    tools = [{"type": "function", "function": {"name": name}} for name in ("look", "listen")]
    _chat("small", max_completion_tokens=50, tools=tools, tool_choice={"type": "function", "function": {"name": "look"}})
    asked = engine[-1]
    assert asked["url"] == "http://127.0.0.1:9/v1/chat/completions" and asked["body"]["model"] == "tiny:latest-localdeploy-ctx8192-rp1.1"
    assert asked["body"]["max_tokens"] == 50 and asked["body"]["temperature"] == 0.3 and asked["body"]["tools"] == tools[:1]
    assert asked["body"]["reasoning_effort"] == "none" and "repeat_penalty" not in asked["body"]
    _chat("small", tools=tools, tool_choice="none")
    assert "tools" not in engine[-1]["body"]
    client.post("/v1/messages", json={"model": "small", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}],
                                      "tools": [{"name": "look", "input_schema": {}}, {"name": "listen", "input_schema": {}}],
                                      "tool_choice": {"type": "tool", "name": "listen"}})
    asked = engine[-1]
    assert asked["url"].endswith("/v1/messages") and asked["body"]["model"] == "tiny:latest-localdeploy-ctx8192-rp1.1"
    assert asked["body"]["thinking"] == {"type": "disabled"} and [t["name"] for t in asked["body"]["tools"]] == ["listen"]
    _chat("second")
    assert engine[-1]["url"] == "http://127.0.0.1:11999/v1/chat/completions" and engine[-1]["body"]["model"] == "tiny", "an Ollama of its own"


def test_what_a_request_names_decides_who_answers(engine, monkeypatch):
    messages = [{"role": "user", "content": "hi"}]
    assert client.post("/v1/chat/completions", json={"messages": messages}).headers["X-LocalDeploy-Deployment"] == "studio", "nothing: the default"
    assert _chat("tiny").headers["X-LocalDeploy-Deployment"] == "small", "the model of a profile"
    judge = _chat("judge")
    assert judge.status_code == 400 and "/v1/systemone" in judge.json()["error"]["message"]
    monkeypatch.setenv("DEFAULT_MODEL_PROFILE", "small")
    monkeypatch.setattr("localdeploy.hub.engines.ollama.installed", lambda tag: tag == "other")
    assert _chat("other").headers["X-LocalDeploy-Deployment"] == "ollama:other:latest"
    assert engine[-1]["body"]["model"] == "other:latest-localdeploy-ctx8192-rp1.1" and engine[-1]["body"]["temperature"] == 0.3, "as the default runs"
    for path, kind in (("/v1/chat/completions", "localdeploy_error"), ("/v1/messages", "not_found_error"), ("/v1/responses", "localdeploy_error")):
        unknown = client.post(path, json={"model": "gpt-4o", "input": "hi", "messages": messages})
        assert unknown.status_code == 404 and unknown.json()["error"]["type"] == kind and "ollama pull gpt-4o" in unknown.json()["error"]["message"]


def test_after_get_and_run_a_request_needs_no_model(engine, monkeypatch, tmp_path):
    """A new user has names and no profiles, so nothing was the default and the request failed although a model was there."""
    where = {"base_url": "http://127.0.0.1:1234/v1"}
    deployments = {name: {"engine": "external", "model": name, "kind": kind, "settings": where}
                   for name, kind in (("finder", "embed"), ("coder", "chat"), ("talker", "chat"))}
    names = {"local/embed": "finder", "local/coder": "coder"}
    path = tmp_path / "new-user.json"
    monkeypatch.setenv("CONFIG_PATH", str(path))
    ask = lambda: client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})  # noqa: E731

    path.write_text(json.dumps({"version": 1, "profiles": {}, "hub": {"deployments": {}, "names": {}}}), encoding="utf-8")
    assert ask().status_code == 404 and "localdeploy pick chat" in ask().json()["error"]["message"]
    path.write_text(json.dumps({"version": 1, "profiles": {}, "hub": {"deployments": deployments, "names": names}}), encoding="utf-8")
    assert ask().headers["X-LocalDeploy-Deployment"] == "coder", "the first name that chats"
    names["local/chat"] = "talker"
    path.write_text(json.dumps({"version": 1, "profiles": {}, "hub": {"deployments": deployments, "names": names}}), encoding="utf-8")
    assert ask().headers["X-LocalDeploy-Deployment"] == "talker"
    names["local/chat"] = "ollama:qwen3:14b"  # a model of Ollama's that nobody set up
    path.write_text(json.dumps({"version": 1, "profiles": {}, "hub": {"deployments": deployments, "names": names}}), encoding="utf-8")
    assert ask().headers["X-LocalDeploy-Deployment"] == "ollama:qwen3:14b"


def test_the_messages_api_works_with_a_server_that_only_speaks_openai(engine):
    engine.answer = Answer({"content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "read_file", "arguments": '{"path": "a"}'}}]})
    body = {"model": "studio", "max_tokens": 100, "system": "s", "messages": [{"role": "user", "content": "Read a file"}],
            "tools": [{"name": "read_file", "input_schema": {"type": "object"}}], "tool_choice": {"type": "any"}}
    answer = client.post("/v1/messages", json=body)
    assert answer.status_code == 200 and answer.json()["stop_reason"] == "tool_use", answer.text
    [block] = answer.json()["content"]
    assert block == {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a"}}
    asked = engine[-1]["body"]
    assert asked["tools"][0]["function"]["name"] == "read_file" and asked["tool_choice"] == "required" and asked["messages"][0]["role"] == "system"
    body["messages"] += [{"role": "assistant", "content": [{"type": "thinking", "thinking": "..."}, block]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "hello"}]}]
    streamed = client.post("/v1/messages", json={**body, "stream": True})
    assert "event: message_start" in streamed.text and '"type": "input_json_delta"' in streamed.text and "event: message_stop" in streamed.text
    assert engine[-1]["body"]["messages"][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "hello"}


@pytest.mark.parametrize("profile", ["small", "studio"])
def test_agents_recognise_a_conversation_that_is_too_long(engine, profile):
    """They shorten it and go on; with any other error they stop."""
    engine.answer = Answer(status_code=400, body={"error": {"message": "the request (9000 tokens) exceeds the available context size (8192 tokens)"}})
    chat = _chat(profile)
    assert chat.status_code == 400 and chat.json()["error"]["code"] == "context_length_exceeded"
    messages = client.post("/v1/messages", json={"model": profile, "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]})
    assert messages.status_code == 400 and "prompt is too long" in messages.json()["error"]["message"]


def test_every_request_is_in_the_log_with_the_reason_it_failed(engine, monkeypatch):
    from localdeploy.control import monitor

    logged = []
    monkeypatch.setattr(monitor, "record_request", lambda **request: logged.append((request["success"], request["error"])))
    _chat("small")
    _chat("small", stream=True)
    client.post("/v1/responses", json={"model": "small", "input": "hi", "stream": True})
    engine.answer = Answer(status_code=500, body={"error": {"message": "the model crashed"}})
    _chat("small")
    monkeypatch.setattr(scheduler, "ensure_ready", lambda *a, **k: (_ for _ in ()).throw(scheduler.NoRoom("Not enough memory.")))
    assert _chat("small").status_code == 503
    assert logged == [(True, None)] * 3 + [(False, "the model crashed"), (False, "Cannot load 'small': Not enough memory.")]
    assert monitor._active_requests == {}  # noqa: SLF001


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

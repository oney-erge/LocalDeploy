"""The Ollama-compatible API's translation between Ollama and OpenAI formats."""
from __future__ import annotations

import asyncio
import json

from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from localdeploy import server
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


def _translated(*events):
    """What an Ollama client reads when the gateway's chat path streams these events."""
    async def collect():
        stream = StreamingResponse(iter([*(f"data: {json.dumps(event)}\n\n" for event in events), "data: [DONE]\n\n"]))
        answer = ollama_api._answer("local/coder", stream, 0.0, "message")  # noqa: SLF001
        return [json.loads(chunk) async for chunk in answer.body_iterator]

    return asyncio.run(collect())


def test_streamed_answer_becomes_ndjson_with_tool_calls_at_the_end():
    events = [
        {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"x\"}"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
    ]
    lines = _translated(*events)
    assert lines[0]["message"]["thinking"] == "hmm" and lines[1]["message"]["content"] == "Hi"
    final = lines[-1]
    assert final["done"] is True and final["eval_count"] == 3 and final["prompt_eval_count"] == 5
    assert final["message"]["tool_calls"] == [{"function": {"name": "read", "arguments": {"path": "x"}}}]


def test_an_engine_lost_during_the_answer_is_an_error_and_not_a_finished_answer():
    lines = _translated({"choices": [{"delta": {"content": "Hi"}}]}, {"error": {"message": "The model server's connection was lost"}})
    assert lines[-1] == {"error": "The model server's connection was lost"}


def _gateway(monkeypatch, engine, answer):
    """One deployment on ``engine``; ``answer(url, body)`` is what its server says."""
    from localdeploy.hub import config, proxy, scheduler

    dep = {"id": "coder", "engine": engine, "model": "m", "kind": "embed" if engine == "vllm" else "chat", "context": 4096}
    monkeypatch.setattr(config, "resolve", lambda name: "coder" if name == "local/coder" else None)
    monkeypatch.setattr(config, "get_deployment", lambda dep_id: dep)
    monkeypatch.setattr(scheduler, "ensure_ready", lambda dep_id, reason="": {"base_url": "http://127.0.0.1:8123"})
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **kwargs: answer(url, json))


class _Reply:
    ok, status_code, headers = True, 200, {"content-type": "application/json"}

    def __init__(self, data):
        self.content = json.dumps(data).encode()

    def close(self):
        pass


def test_a_request_owns_its_model_until_the_answer_is_there(monkeypatch):
    """Without that, another model could be loaded in its place in the middle of the answer."""
    from localdeploy.hub import scheduler

    owned = []

    def answer(url, body):
        owned.append((url.rsplit(":", 1)[1], scheduler.busy("coder")))
        if url.endswith("/api/chat"):
            return _Reply({"message": {"role": "assistant", "content": "ok"}, "done": True})
        return _Reply({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    for engine in ("llamacpp", "ollama"):
        _gateway(monkeypatch, engine, answer)
        reply = TestClient(server.app).post("/api/chat", json={"model": "local/coder", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        assert reply.status_code == 200 and reply.json()["message"]["content"] == "ok"
        assert not scheduler.busy("coder")
    assert [path.split("/", 1)[1] for path, _ in owned] == ["v1/chat/completions", "api/chat"] and all(busy for _, busy in owned)


def test_others_are_answered_while_a_model_loads(monkeypatch):
    """Loading took the event loop with it: the web UI and every other app stood still until the model was there."""
    from localdeploy.hub import scheduler

    seen = []

    def load(dep_id, reason=""):
        try:
            asyncio.get_running_loop()
            seen.append("on the event loop")
        except RuntimeError:
            seen.append("in a worker thread")
        return {"base_url": "http://127.0.0.1:8123"}

    for engine in ("llamacpp", "ollama", "vllm"):
        _gateway(monkeypatch, engine, lambda url, body: _Reply({"choices": [{"message": {"content": "ok"}}], "data": [{"index": 0, "embedding": [1.0]}]}))
        monkeypatch.setattr(scheduler, "ensure_ready", load)
        client = TestClient(server.app)
        if engine == "vllm":
            assert client.post("/api/embed", json={"model": "local/coder", "input": "a"}).json()["embeddings"] == [[1.0]]
            assert client.post("/api/embeddings", json={"model": "local/coder", "prompt": "a"}).json() == {"embedding": [1.0]}
        else:
            client.post("/api/chat", json={"model": "local/coder", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
            client.post("/api/generate", json={"model": "local/coder", "stream": False})
    assert seen == ["in a worker thread"] * 6


def test_problems_are_said_the_way_ollama_says_them(monkeypatch):
    import requests

    from localdeploy.hub import scheduler
    from localdeploy.hub.engines import EngineError

    def no_room(dep_id, reason=""):
        raise EngineError("There is no room for it.")

    for engine in ("llamacpp", "ollama"):
        _gateway(monkeypatch, engine, lambda url, body: _Reply({}))
        monkeypatch.setattr(scheduler, "ensure_ready", no_room)
        reply = TestClient(server.app).post("/api/chat", json={"model": "local/coder", "messages": [{"role": "user", "content": "hi"}]})
        assert reply.status_code == 503 and "There is no room for it." in reply.json()["error"]

    def refused(url, body):
        raise requests.ConnectionError("connection refused")

    _gateway(monkeypatch, "ollama", refused)
    reply = TestClient(server.app).post("/api/chat", json={"model": "somebody-elses", "messages": []})
    assert reply.status_code == 503 and "'somebody-elses'" in reply.json()["error"]


def test_heartbeat_answers_like_ollama():
    import api_server

    resp = TestClient(api_server.app).head("/")
    assert resp.status_code == 200


def test_a_browser_at_the_gateway_address_lands_on_the_web_ui():
    import api_server

    client = TestClient(api_server.app)
    page = client.get("/", headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}, follow_redirects=False)
    assert page.status_code == 307 and page.headers["location"] == "/ui/"
    for accept in ("*/*", "application/json", None):  # curl, Ollama's clients and libraries: the heartbeat, unchanged
        headers = {"Accept": accept} if accept else {}
        resp = client.get("/", headers=headers, follow_redirects=False)
        assert resp.status_code == 200 and resp.text == "Ollama is running (LocalDeploy)"

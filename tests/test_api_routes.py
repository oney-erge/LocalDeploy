"""HTTP-level tests using FastAPI's TestClient. No external services required."""
from __future__ import annotations

import json

import pytest

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    pytest.skip("FastAPI TestClient requires httpx", allow_module_level=True)

import api_server
from api_server import app

client = TestClient(app)


def test_run_benchmark_reports_backend_for_single_profile(monkeypatch) -> None:
    # A single-profile run must report that profile's real backend, not null
    # (null was previously reserved for "unknown", but every single-profile
    # run has a known backend from its config entry).
    monkeypatch.setattr(
        api_server,
        "run_local_request",
        lambda kind, call_data: {"success": True, "elapsed_seconds": 0.1, "response": "ok"},
    )
    result = api_server.run_benchmark({"profile": "gemma3_4b_ollama_safe", "prompt": "hi"})
    assert result["backend"] == "ollama"


def test_run_benchmark_reports_mixed_for_multiple_profiles(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "run_local_request",
        lambda kind, call_data: {"success": True, "elapsed_seconds": 0.1, "response": "ok"},
    )
    result = api_server.run_benchmark({"all_profiles": True, "prompt": "hi"})
    assert result["backend"] == "mixed"


def test_embeddings_returns_openai_shape(monkeypatch) -> None:
    monkeypatch.setattr(
        api_server,
        "embed_ollama",
        lambda base_url, model, inputs, timeout: {
            "embeddings": [[0.25, -0.5] for _ in inputs],
            "prompt_eval_count": 2,
        },
    )
    response = client.post(
        "/v1/embeddings",
        json={"input": ["hello", "world"], "model": "gemma3_4b_ollama_safe"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0] == {"object": "embedding", "embedding": [0.25, -0.5], "index": 0}
    assert body["usage"]["total_tokens"] == 2


def test_v1_models_lists_enabled_profiles() -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert isinstance(body["data"], list)


def test_profiles_endpoint_returns_default() -> None:
    response = client.get("/profiles")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["default_profile"] is not None
    assert isinstance(body["profiles"], dict)


def test_streaming_endpoint_returns_sse_on_validation_error() -> None:
    # Oversized prompt fails validation before backend is called; we should still
    # see a valid SSE stream that delivers the error and a [DONE] terminator.
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gemma3_4b_ollama_safe",
            "messages": [{"role": "user", "content": "x" * 50_000}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "data: " in body
    assert "[DONE]" in body


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_ollama_profile_applies_thinking_control_and_streams_reasoning(monkeypatch, enable_thinking) -> None:
    from localdeploy.backends import ollama

    class OllamaStream:
        ok = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def iter_lines(self):
            if enable_thinking:
                yield b'{"message":{"thinking":"One plus one."},"done":false}'
            yield b'{"message":{"content":"Two."},"done":false}'
            yield b'{"done":true,"done_reason":"length"}'

    def post(url, *, json, timeout, stream):
        assert url.endswith("/api/chat")
        assert json["think"] is enable_thinking
        return OllamaStream()

    monkeypatch.setattr(ollama.requests, "post", post)
    response = client.post("/v1/chat/completions", json={
        "model": "gemma3_4b_ollama_safe",
        "messages": [{"role": "user", "content": "What is one plus one?"}],
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    })
    assert '"finish_reason": "error"' not in response.text, response.text
    chunks = [json.loads(line.removeprefix("data: "))["choices"][0]
              for line in response.text.splitlines() if line.startswith("data: {")]
    deltas = [choice["delta"] for choice in chunks]
    assert ({"reasoning_content": "One plus one."} in deltas) is enable_thinking
    assert {"content": "Two."} in deltas
    assert chunks[-1]["finish_reason"] == "length"


def test_native_chat_request_schema_has_no_stream_field() -> None:
    schema = client.get("/openapi.json").json()
    chat_request = schema["components"]["schemas"]["ChatRequest"]
    assert "stream" not in chat_request.get("properties", {})

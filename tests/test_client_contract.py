"""What other programs read from LocalDeploy. YBM and AgentGymnasium are written against these answers, so a change that breaks
one of these tests breaks them on somebody's machine: keep the old field or path for two releases (docs/API_OPTIONS.md, "Stable for
other programs"). Each test asks for the fields those programs use and for nothing more."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import api_server
from localdeploy.control import _ollama
from localdeploy.hub import proxy, scheduler
from localdeploy.machine import nvml
from localdeploy.backends import decision

client = TestClient(api_server.app)

QUESTIONS = {
    "route": {"type": "choice", "instructions": "Which?", "criteria": {"chat": "talk", "task": "work"}},
    "q0": {"type": "noul", "instructions": "Is it urgent?"},
}


@pytest.fixture(autouse=True)
def gateway(monkeypatch, tmp_path):
    """The same vision model once behind a name and once as a profile, a text-only name, and a decision profile."""
    seeing = tmp_path / "models" / "org" / "seeing"
    seeing.mkdir(parents=True)
    for name in ("Seeing-4B-Q4_K_M.gguf", "mmproj-F16.gguf"):
        (seeing / name).write_bytes(b"GGUF")
    monkeypatch.setenv("LOCALDEPLOY_MODELS_DIR", str(tmp_path / "models"))
    settings = {
        "version": 1, "default_profile": "ollama_vision",
        "profiles": {
            "ollama_vision": {"enabled": True, "backend": "ollama", "model_id": "qwen3-vl:8b", "supports_vision": True},
            "router": {"enabled": True, "backend": decision.DECISION_BACKEND, "model_id": "org/router"}},
        "hub": {"deployments": {
            "seeing": {"engine": "llamacpp", "model": "hf:org/seeing/Seeing-4B-Q4_K_M.gguf", "kind": "chat"},
            "blind": {"engine": "llamacpp", "model": "hf:org/blind/Blind-4B.gguf", "kind": "chat"}},
            "names": {"local/vision": "seeing", "local/coder": "blind"}}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))


def test_health_answers_without_a_token(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "s3cret")
    answer = client.get("/health")
    assert answer.status_code == 200
    assert not answer.json()["llamacpp"].get("reachable"), "true means a llama-server LocalDeploy did not start and cannot stop"


def test_models_are_chosen_by_the_same_fields_whatever_serves_them():
    listed = {m["id"]: m["localdeploy"] for m in client.get("/v1/models").json()["data"]}
    assert set(listed) == {"local/vision", "local/coder", "ollama_vision", "router"}
    assert {name: entry["kind"] for name, entry in listed.items()} == {
        "local/vision": "chat", "local/coder": "chat", "ollama_vision": "chat", "router": "decision"}
    seeing = {name: (entry["backend"], entry["model_id"]) for name, entry in listed.items() if entry.get("supports_vision")}
    assert seeing == {"local/vision": ("llamacpp", "hf:org/seeing/Seeing-4B-Q4_K_M.gguf"), "ollama_vision": ("ollama", "qwen3-vl:8b")}
    assert isinstance(client.get("/models").json()["ollama"]["models"], list), "the Ollama models that are installed"


def test_the_token_is_taken_as_a_bearer_token(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "s3cret")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_chat_answers_in_the_openai_shape(monkeypatch):
    class Upstream:
        ok, status_code, headers = True, 200, {"content-type": "application/json"}
        content = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}], "usage": {}}).encode()

        def close(self):
            pass

    monkeypatch.setattr(scheduler, "acquire", lambda dep_id, **_: {"port": 8101})
    monkeypatch.setattr(scheduler, "release", lambda *a, **k: None)
    monkeypatch.setattr(proxy.requests, "post", lambda *a, **k: Upstream())
    answer = client.post("/v1/chat/completions", json={"model": "local/coder", "messages": [{"role": "user", "content": "hello"}],
                                                       "temperature": 0.1, "max_tokens": 700})
    assert answer.status_code == 200 and answer.json()["choices"][0]["message"]["content"] == "hi"


def test_a_decision_answers_with_a_choice_and_with_a_probability(monkeypatch):
    monkeypatch.setattr(decision, "decide", lambda name, profile, state, questions: {"latency_ms": 5, "answers": {
        "route": {"type": "choice", "choice": "task", "confidence": 0.9, "probabilities": {"chat": 0.1, "task": 0.9}},
        "q0": {"type": "noul", "noul": 0.2}}})
    for body in ({"model": "router"}, {}):  # without a model the enabled decision profile answers
        answer = client.post("/v1/systemone", json={**body, "state": "book a table", "questions": QUESTIONS})
        answers = answer.json()["answers"]
        assert answer.status_code == 200 and set(answers) == set(QUESTIONS)
        assert answers["route"]["choice"] == "task" and answers["route"]["confidence"] == answers["route"]["probabilities"]["task"] == 0.9
        assert answers["q0"]["noul"] == 0.2


def test_hardware_reports_the_memory_of_every_gpu_and_the_ram(monkeypatch):
    def no_library():
        raise nvml.Unavailable("no library")

    monkeypatch.setattr(nvml, "_load", no_library)
    monkeypatch.setattr(nvml.tools, "find", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(nvml.tools, "output", lambda command, timeout=10: "Tesla M10, 580.1, 8192, 192, 8000, 0, 40, 1000, 5000\n")
    found = client.get("/system/hardware").json()
    assert found["success"] is True and isinstance(found["gpus"], list)
    assert isinstance(found["system"]["ram_total_mb"], (int, float))
    gpu = next(g for g in found["gpus"] if g["name"] == "Tesla M10")
    assert (gpu["vram_total_mb"], gpu["vram_free_mb"]) == (8192, 8000)


def test_free_unloads_everything_and_counts_it(monkeypatch):
    monkeypatch.setattr(_ollama, "list_running", lambda: ([], None))
    monkeypatch.setattr(_ollama, "unload_all", lambda: (0, None))
    monkeypatch.setattr(scheduler, "stop_managed", lambda **_: ["seeing"])
    freed = client.post("/models/free", json={}).json()
    assert freed["success"] is True and freed["unloaded"] == 1


@pytest.mark.parametrize("field", ["profile", "model"])
def test_stop_takes_the_id_the_model_list_gave(monkeypatch, field):
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda dep_id, *a, **k: stopped.append(dep_id) or {"stopped": dep_id})
    assert client.post("/models/stop", json={field: "local/vision"}).json()["success"] is True and stopped == ["seeing"]

    def busy(dep_id, *a, **k):
        raise scheduler.Busy("answering a request")

    monkeypatch.setattr(scheduler, "stop", busy)
    assert client.post("/models/stop", json={field: "local/vision"}).json()["success"] is False
    assert client.post("/models/stop", json={"profile": "nothing"}).json()["success"] is False

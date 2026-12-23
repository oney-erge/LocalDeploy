"""A deployment's context window reaches Ollama: its OpenAI and Anthropic APIs take none with a request."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localdeploy import server
from localdeploy.backends import ollama as ollama_backend
from localdeploy.control import _ollama
from localdeploy.hub import config, scheduler
from localdeploy.hub.engines import EngineError
from localdeploy.hub.engines import ollama as engine

DETECT, RUNNING = engine.OllamaEngine.detect, engine.OllamaEngine.running  # conftest replaces both for every other test
NATIVE = 40960  # what the test model was trained for; Ollama never runs more
SERVER_WIDE = 4096


class FakeOllama:
    """What Ollama 0.32 does with contexts, recorded from the real one: a model runs with its own num_ctx on the OpenAI API,
    one loaded copy serves every tag that shares the files, and it is listed under the tag that loaded it."""

    def __init__(self, store: Path):
        self.manifests, self.loaded, self.asked, self.refuse_create = store / "manifests" / "registry.ollama.ai" / "library", None, [], False
        self.add("tiny:latest")
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self):
                size = int(self.headers.get("Content-Length") or 0)
                self._answer(*fake.answer(self.path, json.loads(self.rfile.read(size) or b"{}")))

            do_GET = do_POST = do_DELETE = _handle

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def path(self, tag):
        name, _, version = tag.partition(":")
        return self.manifests / name / (version or "latest")

    def add(self, tag, num_ctx=None):
        self.path(tag).parent.mkdir(parents=True, exist_ok=True)
        layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:weights", "size": 1000}]
        if num_ctx:
            layers.append({"mediaType": "application/vnd.ollama.image.params", "digest": f"sha256:ctx{num_ctx}", "size": 18, "num_ctx": num_ctx})
        self.path(tag).write_text(json.dumps({"layers": layers}), encoding="utf-8")

    def tags(self):
        return sorted(f"{p.parent.name}:{p.name}" for p in self.manifests.rglob("*") if p.is_file())

    def load(self, tag, options=None):
        layers = json.loads(self.path(tag).read_text(encoding="utf-8"))["layers"]
        wanted = (options or {}).get("num_ctx") or next((ln["num_ctx"] for ln in layers if ln.get("num_ctx")), SERVER_WIDE)
        context = min(wanted, NATIVE)
        if not self.loaded or self.loaded["context_length"] != context:
            self.loaded = {"name": tag if ":" in tag else f"{tag}:latest", "context_length": context, "size": 2048 << 20, "size_vram": 1024 << 20}

    def answer(self, path, body):
        self.asked.append((path, body))
        if path == "/api/version":
            return 200, {"version": "0.32.14"}
        if path == "/api/tags":
            return 200, {"models": [{"name": t, "size": 1000} for t in self.tags()]}
        if path == "/api/ps":
            return 200, {"models": [self.loaded] if self.loaded else []}
        if path == "/api/create":
            if self.refuse_create:
                return 400, {"error": "neither 'from' or 'files' was specified"}
            self.add(body["model"], body["parameters"]["num_ctx"])
            return 200, {"status": "success"}
        name = body.get("model") or body.get("name")
        if not self.path(name).is_file():
            return 404, {"error": f"model '{name}' not found"}
        if path == "/api/delete":
            self.path(name).unlink()
            return 200, {}
        if body.get("keep_alive") == 0:
            self.loaded = None
            return 200, {"done": True}
        self.load(name, body.get("options"))
        if path == "/v1/chat/completions":
            return 200, {"choices": [{"message": {"role": "assistant", "content": str(self.loaded["context_length"])}, "finish_reason": "stop"}]}
        return 200, {"message": {"role": "assistant", "content": str(self.loaded["context_length"])}, "done": True}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    fake = FakeOllama(tmp_path / "ollama-models")
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({"version": 1, "profiles": {}}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(settings))
    monkeypatch.setenv("OLLAMA_BASE_URL", fake.url)
    monkeypatch.setattr(engine.OllamaEngine, "detect", lambda self: {**DETECT(self), "installed": True})
    monkeypatch.setattr(engine.OllamaEngine, "running", RUNNING)
    monkeypatch.setattr(engine.OllamaEngine, "model_info", lambda self, dep: {"context_length": NATIVE, "file_bytes": 1000})
    monkeypatch.setattr(scheduler, "READY_TIMEOUT", 5)
    yield fake
    fake.http.shutdown()


def _deploy(name="agent", **fields):
    config.upsert_deployment(name, {"engine": "ollama", "model": "tiny", "kind": "chat", **fields})
    config.set_name(f"local/{name}", name)
    scheduler.invalidate()


def _ask(name="agent", path="/v1/chat/completions"):
    answer = TestClient(server.app).post(path, json={"model": f"local/{name}", "stream": False,
                                                     "messages": [{"role": "user", "content": "Which context?"}]})
    assert answer.status_code == 200, answer.text
    return (answer.json()["choices"][0] if "choices" in answer.json() else answer.json())["message"]["content"]


def test_a_deployment_runs_with_its_own_context_on_every_api(fake):
    _deploy(context=32768)
    assert _ask() == "32768" and _ask(path="/api/chat") == "32768"
    _deploy(context=16384)
    assert _ask() == "16384", "a changed context applies to the next request"
    _deploy("plain")
    assert _ask("plain") == str(SERVER_WIDE), "without a context of its own, Ollama's setting applies"


def test_a_loaded_deployment_is_not_loaded_again_for_each_request(fake):
    _deploy(context=32768)
    _ask()
    fake.asked.clear()
    _ask()
    assert not [path for path, _ in fake.asked if path in ("/api/create", "/api/generate")]


def test_a_context_above_what_the_model_was_trained_for_still_becomes_ready(fake):
    _deploy(context=262144)
    assert _ask() == str(NATIVE)


def test_the_model_loaded_with_another_context_is_not_taken_for_the_deployment(fake):
    """The Ollama app may have loaded the same model with its own context; the first request must not wait for that one."""
    fake.load("tiny")
    _deploy(context=32768)
    assert _ask() == "32768"


def test_a_context_loaded_by_the_models_own_name_is_the_deployments(fake):
    """A profile asks for the same model with num_ctx in the request. Ollama then lists it under the model's name."""
    fake.load("tiny", {"num_ctx": 32768})
    _deploy(context=32768)
    assert _ask() == "32768"


def test_memory_belongs_to_the_deployment_whose_context_is_loaded(fake):
    _deploy("short", context=8192)
    _deploy("long", context=32768)
    _ask("long")
    scheduler.invalidate()
    loaded = scheduler.residents()
    assert [(r["dep_id"], r["model"], r["vram_mb"]) for r in loaded] == [("long", "tiny", 1024)]


def test_people_see_their_models_and_not_the_context_tags(fake):
    _deploy(context=32768)
    _ask()
    assert fake.tags() == ["tiny:latest", "tiny:latest-localdeploy-ctx32768"]
    assert [m["name"] for m in _ollama.list_installed()[0]] == ["tiny:latest"]
    assert [m["name"] for m in _ollama.list_running()[0]] == ["tiny:latest"]
    assert ollama_backend.ollama_models(fake.url) == (["tiny:latest"], None)
    [item] = engine.ENGINE.library_items()
    assert item["name"] == "tiny:latest" and item["shares_files_with"] == [] and item["frees_bytes"] == 1000


def test_deleting_a_model_deletes_its_context_tags(fake):
    """They share its files, so one left behind would keep them on the disk."""
    fake.add("tiny:latest-localdeploy-ctx32768", 32768)
    fake.add("other:latest-localdeploy-ctx32768", 32768)
    _ollama.delete_model("tiny")
    assert fake.tags() == ["other:latest-localdeploy-ctx32768"]
    assert [m["name"] for m in _ollama.list_installed()[0]] == ["other:latest-localdeploy-ctx32768"], (
        "one whose model was removed elsewhere is listed, because it holds the files")


def test_an_ollama_that_cannot_set_a_context_says_so(fake):
    fake.refuse_create = True
    _deploy(context=32768)
    with pytest.raises(EngineError, match="could not set the context of tiny to 32768 tokens: .*neither 'from'"):
        scheduler.ensure_ready("agent")


@pytest.mark.parametrize("name", ["tiny", "qwen3:8b", "user/model", "hf.co/org/Repo-GGUF:Q4_K_M"])
def test_a_context_tag_names_its_model(name):
    tag = ollama_backend.context_tag(name, 32768)
    assert ollama_backend.model_tag(tag) == ollama_backend.full_tag(name) and tag.count(":") == 1

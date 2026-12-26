"""A deployment written down on one computer and set up on another: what is recorded, what is said to differ, and that
recreating it does what the page promises. Also the snippets that connect an app."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

import api_server
from localdeploy.hub import config, estimator, getrun, quickcheck, recommender, scheduler
from localdeploy.hub.engines import llamacpp, ollama

from tests.waiting import ended

client = TestClient(api_server.app)
REF = "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"
FILE = b"GGUF the weights"
SHA = hashlib.sha256(FILE).hexdigest()


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """One computer with a deployment that somebody set up by hand. ``download`` puts the file in place."""
    folder = tmp_path / "models" / "unsloth" / "Qwen3.5-4B-GGUF"
    folder.mkdir(parents=True)
    file = folder / "Qwen3.5-4B-Q4_K_M.gguf"
    file.write_bytes(FILE)
    monkeypatch.setenv("LOCALDEPLOY_MODELS_DIR", str(tmp_path / "models"))
    path = tmp_path / "config.json"
    monkeypatch.setenv("CONFIG_PATH", str(path))
    path.write_text(json.dumps({"profiles": {}, "hub": {
        "deployments": {"my-coder": {"engine": "llamacpp", "model": REF, "kind": "chat", "context": 32768, "title": "Work", "port": 8123,
                                     "settings": {"kv": "q8_0", "binary": "C:/me/llama-server.exe"}, "tuned": {"ubatch": 2048}}},
        "names": {"local/coder": "my-coder"}}}), encoding="utf-8")
    here = SimpleNamespace(gpu="RTX 3080", started=[], listing={"quants": [{"files": [{"path": file.name, "size": 16, "sha256": SHA}]}]}, file=file, path=path,
                           placed={"verdict": "fits", "vram_mb": 4096, "ram_mb": 512})
    monkeypatch.setattr(recommender, "hardware", lambda: {"gpu": here.gpu, "vram_mb": 8192, "ram_mb": 32768})
    monkeypatch.setattr(recommender, "header_for", lambda ref: {"params_b": 4})
    monkeypatch.setattr(estimator, "estimate_remote", lambda info, tokens, *a, **k: {**here.placed, "verdict": "fits" if tokens <= 16384 else here.placed["verdict"]})
    monkeypatch.setattr(llamacpp.ENGINE, "detect", lambda: {"installed": True, "version": "b9000"})
    monkeypatch.setattr(llamacpp.ENGINE, "model_info", lambda dep: {"arch": "qwen35", "params_b": 4.0, "quant": "Q4_K_M"})
    monkeypatch.setattr("localdeploy.hub.browse.repo_files", lambda repo: here.listing)
    monkeypatch.setattr(getrun, "fetch", lambda job, ref, download: file.write_bytes(FILE) if download else None)
    monkeypatch.setattr(scheduler, "is_running", lambda dep_id: False)
    monkeypatch.setattr(scheduler, "start", lambda dep_id, job=None, reason="": here.started.append(dep_id))
    monkeypatch.setattr(quickcheck, "run", lambda dep_id, job=None: {"ok": True})

    def another():
        """The same file format on a computer without the model, the deployment or the name."""
        path.write_text(json.dumps({"profiles": {}}), encoding="utf-8")
        file.unlink()
        here.gpu = "RTX 5090"

    here.another = another
    return here


def _export(dep_id="my-coder"):
    return client.post("/system/manifest/export", json={"profile": dep_id}).json()


def _check(written):
    return client.post("/system/manifest/validate", json={"manifest": written}).json()


def _recreate(written):
    answer = client.post("/system/manifest/recreate", json={"manifest": written}).json()
    return SimpleNamespace(**ended(answer["job"]["id"]))


def _texts(report, symbol):
    return " ".join(row["text"] for row in report["diffs"] if row["symbol"] == symbol)


def test_any_deployment_is_written_down_without_what_is_only_yours(computer):
    answer = _export()
    written = answer["manifest"]
    assert written["model"] == {"ref": REF, "kind": "chat", "sha256": SHA, "arch": "qwen35", "params_b": 4.0, "quant": "Q4_K_M"}
    assert written["engine"] == {"name": "llamacpp", "version": "b9000"} and written["names"] == ["local/coder"]
    assert written["deployment"] == {"context": 32768, "settings": {"kv": "q8_0"}, "tuned": {"ubatch": 2048}}
    assert written["computer"]["gpu"] == "RTX 3080" and "C:/me" not in answer["json"] and "Work" not in answer["json"]
    assert yaml.safe_load(answer["yaml"]) == json.loads(answer["json"]) == written


def test_what_cannot_be_written_down_says_why(computer):
    config.upsert_deployment("mine", {"engine": "llamacpp", "model": "C:/private/tuned.gguf"})
    config.upsert_deployment("studio", {"engine": "external", "model": "x", "settings": {"base_url": "http://127.0.0.1:1234/v1"}})
    for dep_id, reason in (("mine", "a folder of yours"), ("studio", "sets up its own models"), ("nothing", "Unknown deployment")):
        answer = _export(dep_id)
        assert not answer["success"] and reason in answer["error"]


def test_a_check_on_the_same_computer_finds_nothing_to_do(computer):
    report = _check(_export()["manifest"])
    assert report["can_recreate"] and "the same file" in _texts(report, "ok") and "It fits" in _texts(report, "ok")


def test_a_check_elsewhere_says_what_differs_and_changes_nothing(computer, monkeypatch):
    written = _export()["manifest"]
    computer.another()
    monkeypatch.setattr(llamacpp.ENGINE, "detect", lambda: {"installed": True, "version": "b9100"})
    report = _check(written)
    told = _texts(report, "info")
    assert report["can_recreate"] and "b9100 here and was b9000 there" in told and "is downloaded first" in told and "RTX 5090" in told
    assert json.loads(computer.path.read_text(encoding="utf-8")) == {"profiles": {}} and computer.started == []

    computer.listing["quants"][0]["files"][0]["sha256"] = "0" * 64
    assert "changed at its source" in _texts(_check(written), "warn")
    computer.listing["quants"] = []
    gone = _check(written)
    assert not gone["can_recreate"] and "cannot be downloaded" in _texts(gone, "bad")


def test_a_model_that_does_not_fit_is_refused_with_a_context_that_would(computer):
    written = _export()["manifest"]
    computer.placed["verdict"] = "wont_fit"
    report = _check(written)
    assert not report["can_recreate"] and "does not fit" in _texts(report, "bad") and "16,384 tokens" in _texts(report, "info")
    job = _recreate(written)
    assert job.state == "failed" and "does not fit" in job.error and computer.started == []


def test_recreating_it_elsewhere_gives_the_same_deployment_and_name(computer):
    written = _export()["manifest"]
    computer.another()
    job = _recreate(written)
    assert job.state == "done", job.error
    dep = config.get_deployment(job.result["deployment"])
    assert (dep["model"], dep["context"], dep["settings"]) == (REF, 32768, {"kv": "q8_0"})
    assert "tuned" not in dep, "what was fastest on another GPU is not carried over"
    assert config.names() == {"local/coder": dep["id"]} and computer.started == [dep["id"]]
    # Twice is the same as once.
    assert _recreate(written).result["deployment"] == dep["id"] and len(config.deployments()) == 1


def test_recreating_it_replaces_nothing_that_is_here(computer):
    written = _export()["manifest"]
    written["deployment"]["context"] = 8192
    dep_id = "llamacpp-qwen3-5-4b-q4-k-m"
    config.upsert_deployment(dep_id, {"engine": "llamacpp", "model": REF, "context": 4096})
    job = _recreate(written)
    assert job.result["deployment"] == f"{dep_id}-2" and config.get_deployment(dep_id)["context"] == 4096
    assert config.names()["local/coder"] == "my-coder" and config.names()[f"local/{dep_id}-2"] == f"{dep_id}-2"


def test_a_manifest_cannot_choose_a_program_to_run(computer):
    written = _export()["manifest"]
    written["deployment"]["settings"] = {"binary": "evil.exe", "mmproj": "//server/share/x.gguf", "extra_args": ["--host", "0.0.0.0"]}
    assert "options of its own: --host 0.0.0.0" in _texts(_check(written), "warn")
    computer.another()
    assert config.get_deployment(_recreate(written).result["deployment"])["settings"] == {"extra_args": ["--host", "0.0.0.0"]}


def test_a_manifest_from_an_older_version_still_works(computer, monkeypatch):
    # Match the class patch in conftest so teardown cannot leave a bound stub on the singleton.
    monkeypatch.setattr(ollama.OllamaEngine, "detect", lambda self: {"installed": True, "running": True, "version": "0.12.0"})
    monkeypatch.setattr(ollama, "installed", lambda tag: True)
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: True)
    old = {"schema_version": 1, "model": {"name": "gemma3:4b", "digest": "sha256:abc", "quantization": "Q4_K_M", "source": "ollama"},
           "runtime": {"provider": "ollama", "version": "0.11.0"}, "deployment": {"context_length": 4096, "keep_alive": "60m"}, "hardware": {"gpu": "RTX 3080"}}
    assert _check(old)["can_recreate"]
    dep = config.get_deployment(_recreate(old).result["deployment"])
    assert (dep["engine"], dep["model"], dep["context"]) == ("ollama", "gemma3:4b", 4096)


@pytest.mark.parametrize("text", [{}, {"model": "x"}, {"model": {}}, {"model": {"ref": "x"}, "schema_version": 9}, {"model": {"ref": "x"}, "engine": {"name": "nothing"}}])
def test_anything_else_is_refused_in_words(computer, text):
    answer = _check(text)
    assert not answer["success"] and answer["error"]


# ---- integration snippets ---------------------------------------------------------------------------------------

def test_integration_snippets_returns_all_cards():
    body = client.get("/system/integration-snippets", params={"model": "gemma3:4b", "context": 8192}).json()
    assert body["success"] is True
    labels = {c["label"] for c in body["cards"]}
    assert {"curl", "Python (openai SDK)"} <= labels and "Open WebUI" not in labels
    curl_card = next(c for c in body["cards"] if c["label"] == "curl")
    assert "gemma3:4b" in curl_card["snippet"]
    assert "/v1/chat/completions" in curl_card["snippet"]


def test_integration_snippets_include_auth_header_when_token_set(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret123")
    body = client.get(
        "/system/integration-snippets", params={"model": "gemma3:4b"}, headers={"X-API-Token": "secret123"}
    ).json()
    curl_card = next(c for c in body["cards"] if c["label"] == "curl")
    assert "X-API-Token" in curl_card["snippet"]


def test_integration_snippets_use_loopback_host_port():
    mapped = TestClient(api_server.app, base_url="http://127.0.0.1:8001")
    body = mapped.get("/system/integration-snippets", params={"model": "gemma3:4b"}).json()
    assert body["base_url"] == "http://127.0.0.1:8001"
    cards = {card["label"]: card["snippet"] for card in body["cards"]}
    assert "~/.continue/config.yaml" in cards["Continue (VS Code)"]
    assert "YOUR_GATEWAY_HOST" in cards["Docker Compose (external service)"]

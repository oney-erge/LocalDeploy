"""How good the estimates are: measured and expected side by side, and a file that gives nothing personal away."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api_server
from localdeploy.control import hardware
from localdeploy.hub import accuracy, config, estimator, measurement, recommender, state
from localdeploy.hub.engines import llamacpp, settings_hash

INFO = {"arch": "qwen35", "quant": "Q4_K_M", "params_b": 8.0, "layers": 32, "experts": 0, "tensor_bytes": 5_000_000_000}


@pytest.fixture
def measured(tmp_path, monkeypatch):
    """Two models on one GPU: ``measured(id, vram, ram, tps)`` notes what a run of it took."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"profiles": {}, "hub": {"deployments": {
        "my-secret-project": {"engine": "llamacpp", "model": "C:/Users/someone/private.gguf", "context": 8192},
        "public": {"engine": "llamacpp", "model": "hf:unsloth/Qwen3.5-8B-GGUF/Qwen3.5-8B-Q4_K_M.gguf", "context": 8192}}}}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))
    monkeypatch.setattr(hardware, "detect_hardware", lambda: {"gpus": [{"name": "RTX 4070", "backend": "CUDA", "vram_total_mb": 12288, "bandwidth_gbs": 504}],
                                                              "gpu_summary": {"best_pool_total_mb": 12288}, "system": {"ram_total_mb": 32768}})
    monkeypatch.setattr(llamacpp.ENGINE, "model_info", lambda dep: INFO)
    monkeypatch.setattr(estimator, "place", lambda *a, **k: {"placement": "gpu", "vram_mb": 6000, "ram_mb": 100, "full_gpu_vram_mb": 6000})
    measurement._devices.cache_clear()

    def note(dep_id, vram, ram, tps=None):
        dep = config.get_deployment(dep_id)
        launched = {"extra": {"memory_settings": {"context": 8192}}}
        measurement.record(dep, settings_hash(dep), launched, "process", vram, ram, False)
        if tps:
            state.record(dep_id, settings_hash(dep), "quick_decode_tps", tps)

    yield SimpleNamespace(note=note)
    measurement._devices.cache_clear()


def test_nothing_measured_is_an_empty_report(measured):
    report = accuracy.report()
    assert report["rows"] == [] and report["typical"] == {"memory": None, "speed": None} and report["too_low"] is None


def test_expected_and_measured_side_by_side(measured, monkeypatch):
    monkeypatch.setattr(recommender, "predict_tps", lambda info, placed, hw, engine: 60.0)
    measured.note("public", 5000, 90, tps=50.0)
    measured.note("my-secret-project", 8000, 90)
    report = TestClient(api_server.app).get("/hub/accuracy").json()
    assert report["success"]
    rows = {row["deployment"]: row for row in report["rows"]}
    assert rows["public"]["vram_mb"] == {"expected": 6000, "measured": 5000, "off_percent": 20}
    assert rows["public"]["speed_tps"] == {"expected": 60.0, "measured": 50.0, "off_percent": 20}
    assert rows["public"]["ram_mb"] is None, "90 MB is too little to judge an estimate by"
    assert rows["my-secret-project"]["vram_mb"]["off_percent"] == -25 and rows["my-secret-project"]["speed_tps"] is None
    assert report["typical"]["memory"] in (22, 23) and report["typical"]["speed"] == 20
    assert report["too_low"] == {"off_percent": -25, "deployment": "my-secret-project"}


def test_a_tuned_model_is_not_held_against_the_speed_estimate(measured, monkeypatch):
    monkeypatch.setattr(recommender, "predict_tps", lambda *a: 60.0)
    config.upsert_deployment("public", {**config.get_deployment("public"), "tuned": {"batch": 4096}})
    measured.note("public", 5000, 90, tps=150.0)
    row = accuracy.report()["rows"][0]
    assert row["speed_tps"] is None and row["vram_mb"]["measured"] == 5000


def test_the_file_to_share_names_no_deployment_and_no_private_file(measured):
    measured.note("public", 5000, 90)
    measured.note("my-secret-project", 8000, 90)
    shared = accuracy.report()["shared"]
    text = json.dumps(shared)
    assert "secret" not in text and "private" not in text and "someone" not in text and "Users" not in text
    assert set(shared) == {"format", "localdeploy", "computer", "models"}
    assert "Qwen3.5-8B" not in text and "hf:" not in text, "a file in LocalDeploy's own folder can be private too"
    assert shared["computer"]["gpu"] == "RTX 4070" and shared["models"][0]["quant"] == "Q4_K_M"


def test_one_deployment_with_an_unknown_engine_does_not_empty_the_page(measured):
    measured.note("public", 5000, 90)
    config.save_hub(lambda hub, _cfg: hub["deployments"].update({"odd": {"engine": "exllama", "model": "x"}}))
    assert [row["deployment"] for row in accuracy.report()["rows"]] == ["public"]

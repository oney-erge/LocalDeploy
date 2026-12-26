"""Measured footprints are local to one deployment, machine and set of launch options."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from localdeploy.control import hardware
from localdeploy.hub import config, estimator, measurement, scheduler, state, system
from localdeploy.hub.engines import llamacpp, ollama, settings_hash

# conftest disables Ollama discovery for every test. Exercise it only against the stubbed /api/ps response.
_ollama_running = ollama.OllamaEngine.running


@pytest.fixture
def devices(monkeypatch):
    cards = [{"name": "GTX 1650", "backend": "CUDA", "vram_total_mb": 4096}]
    monkeypatch.setattr(hardware, "detect_hardware", lambda: {"gpus": cards})
    measurement._devices.cache_clear()
    yield cards
    measurement._devices.cache_clear()


DEP = {"id": "demo", "model": "private.gguf", "engine": "llamacpp", "context": 8192,
       "settings": {"gpu_layers": 10, "extra_args": ["--cpu-moe", "--api-key", "private-key"]}}


def test_launch_saves_only_memory_flags(devices, monkeypatch):
    logs = []
    cmd = ["llama-server", "-m", "/private/weights", "-c", "8192", "-ngl", "10", "--fit", "off",
           "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "512", "-np", "1",
           *DEP["settings"]["extra_args"], "--swa-full", "--ctx-size=32768", "--parallel", "2", "--slot-save-path", "/private/path"]
    monkeypatch.setattr(llamacpp.ENGINE, "command", lambda dep, port: cmd)
    monkeypatch.setattr(llamacpp.ENGINE, "_settings", lambda dep: {})
    monkeypatch.setattr(system, "spawn", lambda command, path: 12345)
    launched = llamacpp.ENGINE.launch(DEP, 8000, SimpleNamespace(log=logs.append))
    measurement.record(DEP, settings_hash(DEP), launched, "process", 3500, 8700, False)
    reading = measurement.lookup(DEP)
    assert reading["measurement"] == {
        "engine": "llamacpp", "gpu": "GTX 1650", "context": 32768, "source": "process",
        "kv_type": "q8_0", "gpu_layers": 10, "cpu_moe": True, "fit": False,
        "batch": 1024, "ubatch": 512, "parallel": 2, "swa_full": True,
    }
    assert reading["basis"] == "measured" and reading["measured_at"] > 0
    assert (reading["vram_mb"], reading["ram_mb"]) == (3500, 8700)
    assert "private" not in json.dumps([logs, launched["extra"], state.measurements(), reading])
    assert measurement.lookup(dict(DEP, context=16384)) is None
    assert measurement.lookup(dict(DEP, settings={"gpu_layers": 10})) is None
    assert measurement.lookup(dict(DEP, tuned={"gpu_layers": 12})) is None


def test_legacy_measurement_missing_expert_placement_is_not_reused(devices):
    dep = dict(DEP, settings={"gpu_layers": 10, "n_cpu_moe": 42})
    for settings in ({"gpu_layers": 10}, dep["settings"]):
        launch = {"extra": {"memory_settings": settings}}
        measurement.record(dep, settings_hash(dep), launch, "process", 3500, 8700, False)
        assert bool(measurement.lookup(dep)) == ("n_cpu_moe" in settings)


def test_only_validated_values_can_be_copied_from_flags():
    settings = measurement.llama_settings(["--fit", "--n-cpu-moe", "8", "-ngl", "private", "-ctk", "private"])
    assert settings == {"fit": True, "n_cpu_moe": 8}
    assert measurement.llama_settings(["-ngl", "0", "--no-fit", "-ctv", "q4_0"]) == {
        "gpu_layers": 0, "fit": False, "kv_type": "f16/q4_0",
    }


def test_server_selected_context_comes_only_from_current_startup(devices, tmp_path):
    log = tmp_path / "demo.log"
    prefix = "--- previous run\nllama_context: n_ctx = 2048\n--- current run\nllama_context: n_ctx_train = 131072\n"
    log.write_text(prefix + "llama_context: n_ctx = 32768\n", encoding="utf-8")
    dep = dict(DEP, context=None)
    launched = {"log_path": str(log), "extra": {"memory_settings": measurement.llama_settings(["-c", "0"])}}
    measurement.record(dep, settings_hash(dep), launched, "process", 3500, 8700, False)
    assert measurement.lookup(dep)["measurement"]["context"] == 32768
    log.write_text(prefix, encoding="utf-8")
    measurement.record(dep, settings_hash(dep), launched, "process", 3500, 8700, False)
    assert "context" not in measurement.lookup(dep)["measurement"]
    assert str(log) not in json.dumps(state.measurements())


def test_explicit_cpu_zero_vram_and_missing_gpu_are_distinct(devices):
    dep = dict(DEP, settings={"gpu_layers": 0})
    launch = {"extra": {"memory_settings": measurement.llama_settings(["-ngl", "0", "--device", "none"])}}
    measurement.record(dep, settings_hash(dep), launch, "process", 0, 6700, False)
    assert measurement.lookup(dep)["vram_mb"] == 0
    assert measurement.lookup(dep)["measurement"]["gpu_layers"] == 0
    devices.clear()
    measurement._devices.cache_clear()
    measurement.record(dep, settings_hash(dep), launch, "process", None, 6900, False)
    assert measurement.lookup(dep) is None
    assert state.latest("demo", "footprint_ram_mb")["value"] == 6900


def test_reuse_checks_detected_devices_not_free_memory_or_probe_order(devices):
    devices.append({"name": "Other GPU", "vram_total_mb": 8192})
    measurement.record(DEP, settings_hash(DEP), {}, "gpu_delta", 3200, 600, False)
    devices.reverse()
    devices[0]["vram_free_mb"] = 128
    measurement._devices.cache_clear()
    assert measurement.lookup(DEP)["measurement"]["source"] == "gpu_delta"
    devices[0]["name"] = "Replacement"
    measurement._devices.cache_clear()
    assert measurement.lookup(DEP) is None
    devices.clear()
    measurement._devices.cache_clear()
    measurement.record(DEP, settings_hash(DEP), {}, "process", 3000, 400, False)
    assert measurement.lookup(DEP) is None  # Two unknown machines are not a match.


def test_old_or_partial_measurements_never_supply_mismatched_ram(devices):
    digest = settings_hash(DEP)
    state.record(DEP["id"], digest, "footprint_vram_mb", 2700)
    state.record(DEP["id"], digest, "footprint_ram_mb", 100)
    assert measurement.lookup(DEP) is None
    measurement.record(DEP, digest, {}, "process", 410, 9800, True)
    assert measurement.lookup(DEP) is None
    measurement.record(DEP, digest, {}, "process", 3600, 800, False)
    measurement.record(DEP, digest, {}, "process", 310, 9700, True)
    assert state.latest(DEP["id"], "partial_vram_mb")["value"] == 310
    assert measurement.lookup(DEP)["ram_mb"] == 800
    measurement.record(DEP, digest, {}, "process", 3400, None, False)
    measurement.record(DEP, digest, {}, "process", None, 5600, False)
    assert measurement.lookup(DEP)["vram_mb"] == 3400
    assert measurement.lookup(DEP)["ram_mb"] is None


def test_missing_ram_still_reserves_estimate(monkeypatch):
    monkeypatch.setattr(estimator, "estimate", lambda *args, **kwargs: {
        "basis": "measured", "vram_mb": 100, "ram_mb": None, "estimated_ram_mb": 7000,
    })
    machine = {"vram_free_mb": 4096, "vram_reserve_mb": 512, "ram_available_mb": 8192, "ram_reserve_mb": 2048}
    assert not scheduler.plan(DEP, current=[], machine=machine)["fits"]


def test_wsl_does_not_measure_launcher_ram(monkeypatch):
    monkeypatch.setattr(llamacpp.ENGINE, "_settings", lambda dep: {"runtime": "wsl"})
    monkeypatch.setattr(system, "process_rss_mb", lambda pid: pytest.fail("queried the Windows launcher"))
    assert llamacpp.ENGINE.footprint(DEP, {"pid": 7}) == {"vram_mb": None, "ram_mb": None}


def test_ollama_only_shows_the_server_reported_context(devices, monkeypatch):
    dep = {"id": "demo", "model": "demo", "engine": "ollama", "context": 32768}
    model = {"name": "demo:latest-localdeploy-ctx32768", "context_length": 4096, "size_vram": 1024**3}
    monkeypatch.setattr(ollama.OllamaEngine, "running", _ollama_running)
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"models": [model]})
    monkeypatch.setattr(ollama._ollama.loopback, "get", lambda *args, **kwargs: response)
    for expected in (4096, None):
        reading = ollama.ENGINE.footprint(dep, {})
        measurement.record(dep, settings_hash(dep), {}, "engine", 1024, 0, False, reading.get("context"))
        assert measurement.lookup(dep)["measurement"].get("context") == expected
        model.pop("context_length", None)


def test_server_settings_invalidate_ollama_observation(devices, monkeypatch):
    dep = {"id": "demo", "model": "demo", "engine": "ollama"}
    measurement.record(dep, settings_hash(dep), {}, "engine", 3500, 800, False)
    assert measurement.lookup(dep)["measurement"]["source"] == "engine"
    monkeypatch.setattr(system, "get_user_env", lambda key: "4096" if key == "OLLAMA_CONTEXT_LENGTH" else None)
    assert measurement.lookup(dep) is None


def test_scheduler_captures_same_launch_and_skips_partial_offload(devices, monkeypatch):
    monkeypatch.setattr(config, "deployments", lambda **kwargs: {"demo": DEP})
    monkeypatch.setattr(config, "hub_section", lambda: {})
    monkeypatch.setattr(system, "find_free_port", lambda *args: 8190)
    monkeypatch.setattr(scheduler, "ensure_reaper", lambda: None)
    monkeypatch.setattr(scheduler, "plan", lambda *args, **kwargs: {
        "fits": True, "evict": [], "estimate": {"full_gpu_vram_mb": 3500},
    })
    engine = SimpleNamespace(title="server", managed_process=True, loads_at_start=True,
                             detect=lambda: {"installed": True}, model_present=lambda dep: True,
                             launch=lambda *args: {"extra": {"memory_settings": {"context": 8192, "gpu_layers": 10}}},
                             ready=lambda *args: True, footprint=lambda *args: {"vram_mb": 200, "ram_mb": 9000})
    monkeypatch.setattr(scheduler, "get_engine", lambda engine_id: engine)
    monkeypatch.setattr(scheduler.time, "sleep", lambda seconds: None)
    scheduler.start("demo")
    assert measurement.lookup(DEP) is None
    assert state.latest("demo", "partial_vram_mb")["extra"]["measurement"]["context"] == 8192
    engine.footprint = lambda *args: {"vram_mb": 3400, "ram_mb": 7200}
    scheduler.start("demo")
    assert measurement.lookup(DEP)["measurement"]["gpu_layers"] == 10
    assert measurement.lookup(DEP)["ram_mb"] == 7200

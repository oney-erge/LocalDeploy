"""Strata backend: profiles, catalog, memory estimate, adapter, API proxy, Kilo registration, deploy flow.

Everything runs against an in-process fake Strata server and temp files; no GPU, model or network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    pytest.skip("FastAPI TestClient requires httpx", allow_module_level=True)

from api_server import app
from localdeploy.backends import strata as backend
from localdeploy import jobs
from localdeploy.hub import clientfiles, clients
from localdeploy.strata import bench, catalog, fit, profile as sprofile, runtime
from tests.fake_strata import FakeStrata

client = TestClient(app)


# ----------------------------------------------------------------- helpers --

def iq3s_profile(base_url: str = "http://127.0.0.1:8080", **overrides: Any) -> Dict[str, Any]:
    entry = catalog.find("qwen/IQ3_S")
    name, prof = sprofile.build_profile(entry, overrides)
    prof["base_url"] = base_url
    prof["name"] = name
    return prof


@pytest.fixture()
def config_file(tmp_path, monkeypatch):
    """A temp config.json holding one Strata profile pointed at a fake server; returns a setter."""
    path = tmp_path / "config.json"
    monkeypatch.setenv("CONFIG_PATH", str(path))

    def write(base_url: str, **profile_fields: Any) -> str:
        prof = iq3s_profile(base_url)
        prof.update(profile_fields)
        path.write_text(json.dumps({"version": 1, "default_profile": prof["name"], "profiles": {prof["name"]: prof}}), encoding="utf-8")
        return prof["name"]

    return write


# ---------------------------------------------------------------- profiles --

def test_launch_flags_map_the_strata_block_one_to_one():
    prof = iq3s_profile(ple_io="mmap", set={"prefill": 65536})
    flags = sprofile.launch_flags(sprofile.strata_block(prof))
    assert flags[:4] == ["--family", "qwen", "--model", "IQ3_S"]
    assert ["--context", "131072"] == flags[flags.index("--context"):flags.index("--context") + 2]
    assert ["--kv", "int8"] == flags[flags.index("--kv"):flags.index("--kv") + 2]
    assert ["--parallel", "1"] == flags[flags.index("--parallel"):flags.index("--parallel") + 2]
    assert "ple-io=mmap" in flags and "prefill=65536" in flags
    assert flags.count("--set") == 2


def test_profile_is_generic_not_qwen_specific():
    custom = catalog.entry_from_block({"family": "newfam", "model": "XQ-9", "custom_label": "My Model"})
    name, prof = sprofile.build_profile(custom, {"context": 65536, "kv": "q4_0"})
    block = sprofile.strata_block(prof)
    assert block["family"] == "newfam" and block["model"] == "XQ-9" and block["kv"] == "q4_0"
    assert prof["backend"] == "strata" and prof["context_limit"] == 65536
    assert sprofile.launch_flags(block)[:4] == ["--family", "newfam", "--model", "XQ-9"]


def test_validate_rejects_bad_blocks():
    assert sprofile.validate({"context": 4096})  # no model named
    assert sprofile.validate({"family": "qwen", "model": "IQ3_S", "kv": "bogus"})
    assert sprofile.validate({"family": "qwen", "model": "IQ3_S", "parallel": 99})
    assert not sprofile.validate({"family": "qwen", "model": "IQ3_S"})


def test_context_label():
    assert sprofile.context_label(131072) == "128k" and sprofile.context_label(100000) == "100000"


# ----------------------------------------------------------------- catalog --

def test_local_catalog_adds_models_without_code(tmp_path, monkeypatch):
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"models": [{"id": "acme/Z1", "family": "acme", "model": "Z1", "title": "Acme Z1", "experts_gb": 10, "weights_gb": 12}]}))
    monkeypatch.setenv("STRATA_CATALOG_PATH", str(extra))
    assert catalog.find("acme/Z1")["title"] == "Acme Z1"
    assert catalog.find("qwen/IQ3_S")  # shipped entries are still there


def test_broken_local_catalog_does_not_break_the_shipped_one(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setenv("STRATA_CATALOG_PATH", str(bad))
    assert catalog.find("qwen/IQ3_S")


# --------------------------------------------------------------------- fit --

def _est(entry_id="qwen/IQ3_S", **kw):
    base = dict(context=131072, vram_total_gb=32, vram_free_gb=31, ram_total_gb=61.6, ram_available_gb=58, disk_free_gb=1400)
    base.update(kw)
    return fit.estimate(catalog.find(entry_id), **base)


def test_iq3s_fits_a_32gb_gpu_with_64gb_ram():
    result = _est()
    assert result["verdict"] == "FITS" and result["severity"] in {"ok", "soft"}
    assert result["strata"]["kv_cache"] == pytest.approx(1.8, abs=0.1)  # 131072 tokens x 13.7 KB, int8
    assert result["strata"]["expert_cache_gpu"] > 15  # most spare VRAM becomes an expert cache


def test_busy_gpu_is_reported_as_a_blocker_not_a_misfit():
    result = _est(vram_free_gb=8.8)
    assert result["tier"] == "tight" and any("VRAM" in b for b in result["blockers"])


def test_ram_just_above_the_experts_is_a_note_not_a_blocker():
    """Observed live: IQ3_S starts at full speed with 49 GB available (experts 50 GB, GPU cache takes the rest)."""
    tight = _est(ram_available_gb=53)
    assert tight["blockers"] == [] and tight["tier"] == "comfortable" and "RAM is tight" in tight["headline"]
    short = _est(ram_available_gb=40)
    assert short["tier"] == "tight" and any("SSD" in b for b in short["blockers"])


def test_estimate_while_serving_judges_on_totals(monkeypatch):
    from localdeploy.strata import runtime

    hw = {"gpus": [{"vram_total_mb": 32607, "vram_free_mb": 1200}], "system": {"ram_total_mb": 63000, "ram_available_mb": 3000}}
    monkeypatch.setattr("localdeploy.control.hardware.detect_hardware", lambda: hw)
    monkeypatch.setattr(runtime, "strata_health", lambda base, prof=None, timeout=2.0: {"ready": True})
    result = runtime.estimate_profile(iq3s_profile())
    assert result["serving"] is True and result["blockers"] == [] and result["headline"].startswith("Strata is serving")


def test_serving_profiles_tells_profiles_on_one_port_apart(monkeypatch):
    from localdeploy.strata import runtime

    monkeypatch.setattr(runtime, "_LAUNCH_IDS", {})
    monkeypatch.setattr(runtime.downloads, "plan_for",
                        lambda prof: {"ok": True, "plan": {"profile": f"launch-{sprofile.strata_block(prof)['model'].lower()}-128k"}})
    profiles = {"s": iq3s_profile(), "xxs": dict(iq3s_profile(), strata=dict(sprofile.strata_block(iq3s_profile()), model="IQ3_XXS"))}
    launches = [{"profile": "launch-iq3_s-128k", "state": "ready", "port": 8080}]
    assert runtime.serving_profiles(profiles, launches) == ["s"]
    assert runtime.serving_profiles(profiles, []) == []


def test_small_ram_means_ssd_streaming_not_a_hard_block():
    result = _est(vram_total_gb=12, vram_free_gb=12, ram_total_gb=24, ram_available_gb=20)
    assert result["tier"] == "ssd_streaming" and result["severity"] == "soft"


def test_context_kv_format_changes_kv_size():
    int8 = _est()["strata"]["kv_cache"]
    q4 = _est(kv="q4_0")["strata"]["kv_cache"]
    assert q4 == pytest.approx(int8 / 2, rel=0.05)


def test_not_enough_disk_is_a_hard_stop_until_installed():
    assert _est(disk_free_gb=50)["severity"] == "hard"
    assert _est(disk_free_gb=50, installed=True)["severity"] != "hard"


def test_unknown_model_sizes_ask_for_the_plan():
    result = fit.estimate({"id": "x/y", "family": "x", "model": "y"}, context=8192, vram_total_gb=24, vram_free_gb=24, ram_total_gb=64, ram_available_gb=60)
    assert result["success"] is False and "plan" in result["headline"].lower()


def test_fit_check_route_dispatches_strata_profiles(config_file):
    name = config_file("http://127.0.0.1:1")
    body = client.post("/system/fit-check", json={"profile": name}).json()
    assert body["success"] is True and "strata" in body


# ------------------------------------------------------------------- kilo ---

def test_jsonc_comments_and_trailing_commas_parse():
    text = '{\n // note\n "a": [1, 2,], /* x */ "b": {"url": "http://x//y",},\n}'
    assert clientfiles.loads_jsonc(text) == {"a": [1, 2], "b": {"url": "http://x//y"}}


@pytest.fixture()
def kilo_file(tmp_path, monkeypatch, config_file):
    """A Kilo config with another provider, a Strata profile in config.json, and no Kilo CLI."""
    monkeypatch.setattr(clients, "kilo_binary", lambda: None)
    cfg = tmp_path / "kilo.jsonc"
    monkeypatch.setenv("KILO_CONFIG_PATH", str(cfg))
    # keep/buffer are what earlier LocalDeploy versions wrote; Kilo never read them.
    cfg.write_text(json.dumps({"enabled_providers": ["other"], "model": "other/x",
                               "compaction": {"threshold_percent": 65, "keep": {"tokens": 24000}, "buffer": 16384},
                               "provider": {"other": {"name": "Other", "models": {"x": {}}}}}))
    return cfg, config_file("http://127.0.0.1:8080")


def test_kilo_registers_strata_through_its_name_without_touching_other_providers(kilo_file):
    cfg, name = kilo_file
    result = clients.register_deployment(name, "kilo", set_default=True)
    data = json.loads(cfg.read_text())
    assert result["ok"] and result["changed"] and result["backup"]
    assert data["provider"]["other"] == {"name": "Other", "models": {"x": {}}}, "other providers are untouched"
    assert data["enabled_providers"] == ["other", "localdeploy"]
    provider = data["provider"]["localdeploy"]
    assert provider["options"]["baseURL"].endswith(":8000/v1") and provider["options"]["chunkTimeout"] == 1_800_000
    entry = provider["models"][result["name"]]
    assert entry["tool_call"] is True and entry["reasoning"] is True and entry["limit"]["context"] == 131072
    assert entry["limit"]["input"] == 131072 - entry["limit"]["output"]
    # Strata runs alone, so it is also the helper model: background tasks never stop it.
    assert data["model"] == data["small_model"] == f"localdeploy/{result['name']}"
    # The user's threshold stays; the keys Kilo reads are set, and the stale ones are gone.
    assert data["compaction"] == {"threshold_percent": 65, "prune": True, "tail_turns": 1, "auto": True,
                                  "reserved": 4096, "preserve_recent_tokens": 6000}
    assert data["tool_output"] == {"max_lines": 500, "max_bytes": 20480}
    again = clients.register_deployment(name, "kilo", set_default=True)
    assert again["changed"] is False, "an unchanged config is not rewritten"


def test_kilo_refuses_to_overwrite_an_unparseable_file(kilo_file):
    cfg, name = kilo_file
    cfg.write_text("{ definitely not json")
    result = clients.register_deployment(name, "kilo")
    assert result["ok"] is False and cfg.read_text() == "{ definitely not json"


def test_kilo_unregister_removes_the_names_and_the_old_strata_provider(kilo_file):
    cfg, name = kilo_file
    registered = clients.register_deployment(name, "kilo")
    data = json.loads(cfg.read_text())
    data["provider"]["strata"] = {"models": {"old": {}}}
    data["enabled_providers"].append("strata")
    cfg.write_text(json.dumps(data))
    clients.unregister([name])
    data = json.loads(cfg.read_text())
    assert "strata" not in data["provider"] and registered["name"] not in data["provider"]["localdeploy"]["models"]
    assert "model" not in data and data["provider"]["other"]


# ---------------------------------------------------------------- adapter ---

def test_health_models_and_served_id():
    with FakeStrata() as fake:
        assert backend.strata_health(fake.base_url)["ready"] is True
        assert backend.served_model_id(fake.base_url) == "fake-strata-model"
        assert backend.fetch_json(fake.base_url, "/metrics")["live_tok_s"] == 55.2


def test_health_reports_loading_and_unreachable():
    with FakeStrata(ready=False) as fake:
        health = backend.strata_health(fake.base_url)
        assert health["reachable"] is True and health["ready"] is False
    assert backend.strata_health("http://127.0.0.1:1")["reachable"] is False
    assert backend.strata_health("http://example.com:8080")["reachable"] is False  # loopback only


def _prepared(fake, **extra):
    prof = iq3s_profile(fake.base_url)
    base = {"profile": prof, "model": "m", "prompt": "hi", "system_prompt": "be brief", "images_base64": [], "temperature": None,
            "top_p": None, "response_format": None, "max_output_tokens_used": 4096, "timeout_seconds": 30}
    base.update(extra)
    return base


def test_call_strata_returns_answer_and_keeps_reasoning_separate():
    with FakeStrata() as fake:
        prepared = _prepared(fake)
        assert backend.call_strata(prepared) == "Hello from Strata."
        assert prepared["usage"]["completion_tokens"] == 30
        body = fake.requests[-1]["body"]
        assert body["messages"][0] == {"role": "system", "content": "be brief"} and "reasoning_effort" not in body  # thinking stays on


def test_small_output_budget_lowers_effort_instead_of_dropping_thinking():
    with FakeStrata() as fake:
        backend.call_strata(_prepared(fake, max_output_tokens_used=512))
        assert fake.requests[-1]["body"]["reasoning_effort"] == "low"


def test_think_false_asks_for_no_reasoning():
    with FakeStrata() as fake:
        prepared = _prepared(fake)
        prepared["profile"]["think"] = False
        backend.call_strata(prepared)
        assert fake.requests[-1]["body"]["reasoning_effort"] == "none"


def test_answer_eaten_by_thinking_raises_actionable_error():
    with FakeStrata() as fake:
        fake.empty_answer = True
        with pytest.raises(backend.BackendCallError, match="thinking"):
            backend.call_strata(_prepared(fake))


def test_call_strata_when_not_running_says_how_to_start_it():
    prepared = _prepared(type("F", (), {"base_url": "http://127.0.0.1:1"})())
    with pytest.raises(backend.BackendCallError, match="not running"):
        backend.call_strata(prepared)


# ------------------------------------------------------------- API serving ---

def test_chat_completions_streams_reasoning_and_content_through(config_file):
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        with client.stream("POST", "/v1/chat/completions", json={"model": name, "stream": True, "reasoning_effort": "high",
                                                                    "messages": [{"role": "user", "content": "hi"}]}) as response:
            text = "".join(response.iter_text())
        assert response.status_code == 200 and response.headers["x-localdeploy-backend"] == "strata"
        assert '"reasoning_content": "Let me think. "' in text and "Hello" in text and text.rstrip().endswith("[DONE]")
        sent = fake.requests[-1]["body"]
        assert sent["reasoning_effort"] == "high"  # client extras survive
        assert sent["model"] == "fake-strata-model"  # translated to the id Strata serves
        assert "safe_mode" not in sent and "profile" not in sent  # LocalDeploy-only fields stripped


def test_tool_calls_stream_and_non_stream(config_file):
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        plain = client.post("/v1/chat/completions", json={"model": name, "tools": tools, "messages": [{"role": "user", "content": "x"}]}).json()
        call = plain["choices"][0]["message"]["tool_calls"][0]
        assert plain["choices"][0]["finish_reason"] == "tool_calls" and call["function"]["name"] == "read_file"
        with client.stream("POST", "/v1/chat/completions", json={"model": name, "stream": True, "tools": tools,
                                                                    "messages": [{"role": "user", "content": "x"}]}) as response:
            text = "".join(response.iter_text())
        assert '"finish_reason": "tool_calls"' in text and '"read_file"' in text


def test_assistant_history_with_reasoning_content_is_preserved(config_file):
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "thought"},
                   {"role": "user", "content": "c"}]
        client.post("/v1/chat/completions", json={"model": name, "messages": history})
        assert fake.requests[-1]["body"]["messages"][1]["reasoning_content"] == "thought"


def test_anthropic_messages_are_proxied_natively(config_file):
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        body = client.post("/v1/messages", json={"model": name, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}).json()
        assert body["content"][0]["text"] == "Hello from Strata." and fake.requests[-1]["path"] == "/v1/messages"


def test_not_running_tries_to_start_strata_and_says_why_it_cannot(config_file):
    name = config_file("http://127.0.0.1:1")
    response = client.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "hi"}]})
    # A stopped Strata profile is started on the first request; here Strata is not installed, so the reason is given.
    assert response.status_code == 503 and "not installed" in response.json()["error"]["message"]


def test_guardrails_still_apply_to_strata_profiles(config_file):
    with FakeStrata() as fake:
        name = config_file(fake.base_url, max_prompt_chars=100)
        too_big = client.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "x" * 500}]})
        assert too_big.status_code == 400 and "too large" in too_big.json()["error"]["message"]
        name = config_file(fake.base_url, enabled=False)
        assert client.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "x"}]}).status_code == 404


def test_output_limit_is_clamped_not_rejected(config_file, monkeypatch):
    monkeypatch.setenv("GLOBAL_MAX_OUTPUT_TOKENS", "1000")
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        response = client.post("/v1/chat/completions", json={"model": name, "max_tokens": 64000, "messages": [{"role": "user", "content": "x"}]})
        assert response.status_code == 200 and fake.requests[-1]["body"]["max_tokens"] == 1000
        assert response.headers["x-localdeploy-max-tokens-clamped"] == "1000"


def test_legacy_chat_route_and_models_listing_use_strata(config_file):
    with FakeStrata() as fake:
        name = config_file(fake.base_url)
        chat = client.post("/chat", json={"profile": name, "prompt": "hi", "max_output_tokens": 2048}).json()
        assert chat["success"] and chat["backend"] == "strata" and chat["response"] == "Hello from Strata." and chat["usage"]["completion_tokens"] == 30
        models = client.get("/v1/models").json()["data"]
        assert any(m["id"] == name and m["localdeploy"]["backend"] == "strata" for m in models)
        assert client.get("/models").json()["strata_profiles"][0]["profile"] == name
        assert client.get("/health").json()["strata"]["base_url"]


def test_ollama_requests_are_unaffected(monkeypatch):
    """Preserve existing behavior: a plain Ollama profile keeps LocalDeploy's own request path."""
    from localdeploy.hub.proxy import profile_target

    assert profile_target("gemma3_4b_ollama_safe") is None


# ---------------------------------------------------------------- benchmark --

def test_stream_chat_measures_ttft_and_tokens():
    with FakeStrata() as fake:
        result = bench.stream_chat(fake.base_url, iq3s_profile(fake.base_url), [{"role": "user", "content": "hi"}], max_tokens=64)
        assert result["usage_exact"] and result["completion_tokens"] == 30 and result["prompt_tokens"] == 120
        assert result["content"].startswith("Hello") and result["reasoning"] == "Let me think. " and result["ttft_s"] >= 0


def test_speed_run_reports_target_and_writes_report(tmp_path):
    with FakeStrata() as fake:
        prof = iq3s_profile(fake.base_url)
        prof["strata"]["target_tps"] = 50
        report = bench.run_speed(None, "p", prof, contexts=[2048], needle=False, out_dir=tmp_path)
        assert report["summary"]["target_tok_s"] == 50 and Path(report["report_path"]).is_file()
        assert report["speed"][0]["prompt_tokens"] == 120


def test_filler_is_deterministic_and_sized():
    assert bench.filler(5000, 1) == bench.filler(5000, 1) and len(bench.filler(5000, 1)) == 5000
    assert bench.filler(5000, 1) != bench.filler(5000, 2)


# ------------------------------------------------------------ control plane ---

def test_create_profile_route_writes_config_and_is_idempotent(config_file, tmp_path, monkeypatch):
    config_file("http://127.0.0.1:1")
    body = client.post("/strata/profiles", json={"catalog_id": "qwen/IQ3_XXS", "overrides": {"context": 65536}}).json()
    assert body["success"] and body["profile"] == "strata_qwen38_flash_next_iq3_xxs_64k"
    again = client.post("/strata/profiles", json={"catalog_id": "qwen/IQ3_XXS", "overrides": {"context": 65536}}).json()
    assert again["profile"] == body["profile"]
    saved = json.loads(Path(__import__("os").environ["CONFIG_PATH"]).read_text())["profiles"]
    assert body["profile"] in saved and len(saved) == 2


def test_create_profile_for_custom_files_and_unknown_model(config_file):
    config_file("http://127.0.0.1:1")
    custom = client.post("/strata/profiles", json={"family": "qwen", "model": "IQ3_S", "model_path": "C:/models/mine", "custom_label": "mine"}).json()
    assert custom["success"] and custom["profile_data"]["strata"]["model_path"] == "C:/models/mine"
    assert client.post("/strata/profiles", json={"catalog_id": "nope/none"}).json()["success"] is False


def test_catalog_route_lists_entries_with_fit(monkeypatch, config_file):
    config_file("http://127.0.0.1:1")
    monkeypatch.setattr("localdeploy.control.strata.cli.find_strata", lambda: None)
    body = client.get("/strata/catalog").json()
    ids = [e["id"] for e in body["entries"]]
    assert "qwen/IQ3_S" in ids and all("fit" in e for e in body["entries"]) and body["installed"] is False


def test_status_route_works_without_strata_installed(monkeypatch, config_file):
    config_file("http://127.0.0.1:1")
    monkeypatch.setattr("localdeploy.control.strata.cli.find_strata", lambda: None)
    body = client.get("/strata/status").json()
    assert body["success"] and body["installed"] is False and body["monitor"]["reachable"] is False


def test_kilo_routes(kilo_file):
    synced = client.post("/strata/kilo/sync", json={}).json()
    assert synced["success"] and synced["names"] and synced["base_url"].endswith(":8000/v1")
    status = client.get("/strata/kilo").json()
    assert status["registered"] and status["enabled"] and synced["names"][0] in status["models"]


def test_serve_dispatches_to_strata_and_returns_a_job(config_file, monkeypatch):
    name = config_file("http://127.0.0.1:1")
    captured = {}

    def fake_deploy(job, profile_name, profile, **kw):
        captured.update(profile=profile_name, kw=kw)
        return {"served_model": "x"}

    monkeypatch.setattr(runtime, "deploy", fake_deploy)
    body = client.post("/models/serve", json={"profile": name}).json()
    assert body["success"] and body["backend"] == "strata" and body["job"]["id"]
    for _ in range(50):
        state = client.get(f"/strata/jobs/{body['job']['id']}").json()["job"]["state"]
        if state in {"done", "failed"}:
            break
        __import__("time").sleep(0.05)
    assert state == "done" and captured["profile"] == name


# ------------------------------------------------------------ deploy logic ---

def _fake_cli(monkeypatch, tmp_path, argv_log):
    monkeypatch.setattr(runtime.cli, "find_strata", lambda: Path(sys.executable))
    monkeypatch.setattr(runtime.cli, "launch_command", lambda args: argv_log.append(list(args)) or [sys.executable, "-c", "print('serving')"])
    monkeypatch.setattr(runtime.cli, "running_launches", lambda: [])
    monkeypatch.setattr(runtime.catalog, "installed_state", lambda f, m: {"found": True, "complete": True, "folder": "x", "weights_gb": 83.6, "partial_gb": 0})
    monkeypatch.setattr(runtime, "release_other_backends", lambda job=None: 0)
    monkeypatch.setattr(runtime.downloads, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(runtime, "estimate_profile", lambda prof, hardware=None: {"severity": "ok", "headline": "fits", "blockers": []})


def test_deploy_flow_waits_for_ready_warms_up_and_syncs_kilo(tmp_path, monkeypatch):
    argv_log = []
    _fake_cli(monkeypatch, tmp_path, argv_log)
    monkeypatch.setattr(clients, "kilo_binary", lambda: None)
    monkeypatch.setenv("KILO_CONFIG_PATH", str(tmp_path / "kilo.jsonc"))
    with FakeStrata() as fake:
        prof = iq3s_profile(fake.base_url, ple_io="mmap")
        cfg = tmp_path / "config.json"
        cfg.write_text(json.dumps({"profiles": {"p": prof}}), encoding="utf-8")
        monkeypatch.setenv("CONFIG_PATH", str(cfg))
        job = jobs.Job("deploy", "t")
        result = runtime.deploy(job, "p", prof, max_wait_seconds=60)
    assert result["served_model"] == "fake-strata-model" and result["warmup"]["reply"]
    flags = argv_log[0]
    assert "--yes" in flags and "--no-tui" in flags and "--restart" in flags and "ple-io=mmap" in flags
    assert result["kilo"]["ok"] and (tmp_path / "kilo.jsonc").is_file()


def test_deploy_refuses_when_files_are_missing(tmp_path, monkeypatch):
    _fake_cli(monkeypatch, tmp_path, [])
    monkeypatch.setattr(runtime.catalog, "installed_state", lambda f, m: {"found": True, "complete": False, "partial_gb": 12.0})
    with pytest.raises(RuntimeError, match="not downloaded"):
        runtime.deploy(jobs.Job("deploy", "t"), "p", iq3s_profile())


def test_deploy_blocks_when_another_program_holds_the_gpu(tmp_path, monkeypatch):
    _fake_cli(monkeypatch, tmp_path, [])
    monkeypatch.setattr(runtime, "estimate_profile", lambda prof, hardware=None: {
        "severity": "soft", "headline": "tight", "blockers": ["only 8.8 GB of VRAM is free now (need 9.0 GB)"]})
    monkeypatch.setattr(runtime.monitor, "gpu_holders", lambda: [{"pid": 4242, "name": "python.exe"}])
    with pytest.raises(RuntimeError, match=r"VRAM.*python\.exe \(PID 4242\)"):
        runtime.deploy(jobs.Job("deploy", "t"), "p", iq3s_profile())


def test_deploy_reports_a_launch_that_exits_without_a_server(tmp_path, monkeypatch):
    _fake_cli(monkeypatch, tmp_path, [])
    monkeypatch.setattr(runtime.cli, "launch_command", lambda args: [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"])
    with pytest.raises(RuntimeError, match="exit code 3"):
        runtime.deploy(jobs.Job("deploy", "t"), "p", iq3s_profile("http://127.0.0.1:1"), max_wait_seconds=30)


# ---------------------------------------------------------------------- UI ---

def test_strata_ui_assets_parse_and_ids_exist():
    """localdeploy/web/js/strata.js must parse and every element id it uses must exist in the page."""
    import re
    import shutil
    import subprocess

    web = Path(__file__).resolve().parent.parent / "localdeploy" / "web"
    js = (web / "js" / "strata.js").read_text(encoding="utf-8")
    html = (web / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)"\)', js))
    assert used, "strata.js should reference page elements"
    missing = sorted(i for i in used if f'id="{i}"' not in html)
    assert not missing, f"ids used by strata.js but missing from index.html: {missing}"
    assert 'href="strata.css?v=' in html and 'from "./strata.js?v=' in (web / "js" / "app.js").read_text(encoding="utf-8")
    if shutil.which("node"):
        done = subprocess.run(["node", "--input-type=module", "--check"], input=js, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_ui_served_with_strata_assets():
    assert client.get("/ui/js/strata.js").status_code == 200 and client.get("/ui/strata.css").status_code == 200


def test_speed_below_target_recommends_the_fallback(tmp_path):
    with FakeStrata() as fake:
        prof = iq3s_profile(fake.base_url)
        prof["strata"].update(target_tps=10**9, fallback="strata_qwen38_flash_next_iq3_xxs_128k")
        report = bench.run_speed(None, "p", prof, contexts=[2048], needle=False, out_dir=tmp_path)
        assert report["summary"]["meets_target_short_ctx"] is False
        assert report["summary"]["fallback_recommended"] == "strata_qwen38_flash_next_iq3_xxs_128k"

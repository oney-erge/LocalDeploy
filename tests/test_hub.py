"""Tests for the hub: GGUF reading, estimates, config/names, scheduler admission, proxy routing,
library, doctor and client set-up. Everything runs against fakes (see conftest._isolate_hub)."""
from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import api_server
from localdeploy.utils import app_home
from localdeploy.hub import config, doctor, estimator, gguf, library, paths, proxy, scheduler, state, system
from localdeploy.hub.engines import base as engine_base
from localdeploy.hub.engines import llamacpp, ollama

PROJECT = Path(__file__).resolve().parent.parent


def test_claude_launcher_is_written_to_user_data(monkeypatch, tmp_path):
    from localdeploy.hub import clients

    monkeypatch.setattr(clients, "model_entries", lambda: {"local/coder": {}})
    result = clients.configure("claude-code")
    launcher = Path(result["path"])
    assert launcher == tmp_path / "ld-data" / ("claude-local.ps1" if os.name == "nt" else "claude-local.sh")
    assert launcher.is_file()
    assert not (app_home() / "scripts" / "claude-local.ps1").exists()


def test_claude_launcher_uses_available_name_and_context(monkeypatch, tmp_path):
    from localdeploy.hub import clients

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    config.upsert_deployment("example", {"engine": "ollama", "model": "example", "kind": "chat", "context": 8192})
    config.set_name("local/chat", "example")
    result = clients.configure("claude-code")
    assert result["model"] == result["small_model"] == "local/chat"
    assert result["context"] == 8192
    assert "local/chat" in Path(result["path"]).read_text(encoding="utf-8")


def test_opencode_v2_provider_keeps_existing_configuration(monkeypatch, tmp_path):
    from localdeploy.hub import clients

    target = tmp_path / "opencode.json"
    target.write_text(json.dumps({"providers": {"another": {"models": {"example": {}}}}}), encoding="utf-8")
    monkeypatch.setattr(clients, "model_entries", lambda standard_only=False: {"local/chat": {"name": "Chat", "limit": {"context": 8192}, "tool_call": True, "modalities": {"input": ["text"], "output": ["text"]}}})
    result = clients._merge_opencode_style(target, "local/chat", v2=True)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert result["ok"] and "another" in data["providers"]
    assert data["providers"]["localdeploy"]["package"] == "@opencode/ai/providers/openai-compatible"
    assert data["model"] == "localdeploy/local/chat"


def test_client_connection_test_reports_model_reply(monkeypatch):
    from fastapi.responses import StreamingResponse

    monkeypatch.setattr(proxy, "target", lambda name: "dep")
    monkeypatch.setattr(proxy, "forward", lambda dep, kind, body: StreamingResponse(iter(['data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n\n'])))
    result = TestClient(api_server.app).post("/hub/clients/test", json={"default": "local/chat"})
    assert result.json() == {"success": True, "model": "local/chat", "answer": "Hello", "reasoning_only": False, "routed_to": None}


def test_client_connection_test_goes_through_a_router(monkeypatch):
    from fastapi.responses import StreamingResponse

    from localdeploy.hub import routing

    sent = []
    monkeypatch.setattr(proxy, "target", lambda name: None)  # local/auto is a router, not a deployment or a name
    monkeypatch.setattr(routing, "is_router", lambda name: name == "local/auto")
    monkeypatch.setattr(routing, "route", lambda name, api, body: {"dep_id": "fast", "target": "local/fast", "body": body})
    monkeypatch.setattr(proxy, "forward", lambda dep, kind, body: sent.append(dep) or StreamingResponse(
        iter(['data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n'])))
    client = TestClient(api_server.app)
    result = client.post("/hub/clients/test", json={"default": "local/auto"}).json()
    assert result["success"] and result["routed_to"] == "local/fast" and sent == ["fast"]

    def refuse(name, api, body):
        raise routing.Blocked("local/auto blocked this message")

    monkeypatch.setattr(routing, "route", refuse)
    assert client.post("/hub/clients/test", json={"default": "local/auto"}).json() == {
        "success": False, "error": "local/auto blocked this message"}


def test_client_connection_test_runs_the_model_request_off_the_event_loop(monkeypatch):
    import asyncio

    from fastapi.responses import StreamingResponse

    loops = []

    def forward(dep, kind, body):
        try:  # a worker thread has no running loop; the event loop's thread would
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            pass
        return StreamingResponse(iter(['data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n']))

    monkeypatch.setattr(proxy, "target", lambda name: "dep")
    monkeypatch.setattr(proxy, "forward", forward)
    result = TestClient(api_server.app).post("/hub/clients/test", json={"default": "local/chat"})
    assert result.json()["success"] and loops == []


def test_client_connection_test_gives_a_reasoning_model_room_to_answer(monkeypatch):
    from fastapi.responses import StreamingResponse
    from localdeploy.hub import clients

    sent = []
    monkeypatch.setattr(proxy, "target", lambda name: "dep")
    monkeypatch.setattr(config, "get_deployment", lambda dep_id: {"engine": "ollama", "model": "qwen3:8b"})
    monkeypatch.setattr(clients, "_capabilities", lambda dep: {"context": 8192, "vision": False, "reasoning": True})
    monkeypatch.setattr(proxy, "forward", lambda dep, kind, body: sent.append(body) or StreamingResponse(
        iter(['data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n'])))
    TestClient(api_server.app).post("/hub/clients/test", json={"default": "local/think"})
    assert sent[0]["max_tokens"] == 1024


def test_client_connection_test_accepts_a_reasoning_only_reply(monkeypatch):
    from fastapi.responses import StreamingResponse

    stream = 'data: {"choices":[{"delta":{"reasoning_content":"Let me think"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
    monkeypatch.setattr(proxy, "target", lambda name: "dep")
    monkeypatch.setattr(proxy, "forward", lambda dep, kind, body: StreamingResponse(iter([stream])))
    result = TestClient(api_server.app).post("/hub/clients/test", json={"default": "local/think"}).json()
    assert result == {"success": True, "model": "local/think", "answer": "", "reasoning_only": True, "routed_to": None}


def test_client_connection_test_reports_an_error_body_that_is_not_an_object(monkeypatch):
    from fastapi.responses import JSONResponse

    monkeypatch.setattr(proxy, "target", lambda name: "dep")
    monkeypatch.setattr(proxy, "forward", lambda dep, kind, body: JSONResponse("Internal Server Error", status_code=500))
    result = TestClient(api_server.app).post("/hub/clients/test", json={"default": "local/chat"}).json()
    assert result == {"success": False, "error": "The model request failed."}


def test_opencode_v2_provider_follows_enabled_providers_token_and_names(monkeypatch, tmp_path):
    from localdeploy.hub import clients

    monkeypatch.delenv("API_TOKEN", raising=False)
    target = tmp_path / "opencode.json"
    target.write_text(json.dumps({
        "enabled_providers": ["anthropic"],
        "small_model": "localdeploy/local/old",
        "providers": {"localdeploy": {"settings": {"apiKey": "{file:/gone/token}", "extra": 1}, "models": {"local/old": {}}}},
    }), encoding="utf-8")
    monkeypatch.setattr(clients, "model_entries", lambda standard_only=False: {"local/chat": {"name": "Chat", "limit": {"context": 8192}, "tool_call": True, "modalities": {"input": ["text"], "output": ["text"]}}})
    clients._merge_opencode_style(target, "local/chat", v2=True)
    data = json.loads(target.read_text(encoding="utf-8"))
    settings = data["providers"]["localdeploy"]["settings"]
    assert data["enabled_providers"] == ["anthropic", "localdeploy"]
    assert "apiKey" not in settings and settings["extra"] == 1
    assert data["small_model"] == "localdeploy/local/chat"  # it named a model this provider no longer has
    assert list(data["providers"]["localdeploy"]["models"]) == ["local/chat"]


@pytest.mark.skipif(os.name == "nt", reason="the POSIX launcher is written on macOS and Linux")
def test_posix_claude_launcher_falls_back_to_the_vs_code_binary(monkeypatch, tmp_path):
    import subprocess

    from localdeploy.hub import clients

    monkeypatch.setattr(clients, "model_entries", lambda: {"local/coder": {}})
    script = Path(clients.configure("claude-code")["path"])
    text = script.read_text(encoding="utf-8")
    assert "anthropic.claude-code-*/resources/native-binary/claude" in text and "Claude Code is not installed." in text
    assert subprocess.run(["sh", "-n", str(script)]).returncode == 0


# --- a tiny GGUF writer ------------------------------------------------------------------------------

def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, meta: Dict[str, Any], tensors: List[tuple], data_sizes: List[int]) -> Path:
    """tensors: (name, dims). Each tensor gets data_sizes[i] bytes; offsets are contiguous."""
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta)))
    for key, value in meta.items():
        out += _s(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        elif isinstance(value, list) and value and isinstance(value[0], str):
            out += struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(value)) + b"".join(_s(v) for v in value)
        elif isinstance(value, list):
            out += struct.pack("<I", 9) + struct.pack("<I", 4) + struct.pack("<Q", len(value)) + b"".join(struct.pack("<I", v) for v in value)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", int(value))
    offset = 0
    for (name, dims), size in zip(tensors, data_sizes):
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<I", 0) + struct.pack("<Q", offset)
        offset += size
    out += b"\0" * ((32 - len(out) % 32) % 32)
    out += b"\1" * offset
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def moe_gguf(path: Path) -> Path:
    meta = {"general.architecture": "qwen3moe", "general.file_type": 15, "qwen3moe.block_count": 2,
            "qwen3moe.embedding_length": 64, "qwen3moe.attention.head_count": 4, "qwen3moe.attention.head_count_kv": 2,
            "qwen3moe.context_length": 4096, "qwen3moe.expert_count": 8, "qwen3moe.expert_used_count": 2,
            "tokenizer.ggml.tokens": ["a", "b", "c"]}
    tensors = [("token_embd.weight", [64, 3]), ("blk.0.attn_q.weight", [64, 64]), ("blk.0.ffn_up_exps.weight", [64, 64, 8]),
               ("blk.1.attn_q.weight", [64, 64]), ("blk.1.ffn_up_exps.weight", [64, 64, 8])]
    return write_gguf(path, meta, tensors, [1000, 2000, 30000, 2000, 30000])


def test_gguf_reads_sizes_experts_and_kv(tmp_path):
    info = gguf.read_file(moe_gguf(tmp_path / "m-Q4_K_M.gguf"))
    assert info["arch"] == "qwen3moe" and info["quant"] == "Q4_K_M"
    assert info["layers"] == 2 and info["experts"] == 8 and info["experts_used"] == 2
    assert info["expert_bytes"] == 60000 and info["dense_bytes"] == 5000
    assert info["layer_bytes"] == [32000, 32000]
    assert info["expert_layer_bytes"] == [30000, 30000]
    assert info["kv_elems_per_token"] == 2 * 2 * (16 + 16)  # layers * kv heads * (k + v head dim)
    assert info["vocab_size"] == 3


def test_a_model_header_is_read_once_across_restarts(tmp_path, monkeypatch):
    path = moe_gguf(tmp_path / "moe-Q4_K_M.gguf")
    reads = []
    real = gguf.read_file
    monkeypatch.setattr(gguf, "read_file", lambda p: reads.append(p) or real(p))
    first = gguf.read_cached(path)
    gguf._CACHE.clear()  # what a restart does
    assert gguf.read_cached(path) == first and len(reads) == 1
    os.utime(path, (1, 1))  # another file took its place
    assert gguf.read_cached(path) == first and len(reads) == 2


def test_gguf_split_parts_and_quant_names(tmp_path):
    assert [p.name for p in gguf.split_parts(tmp_path / "x-00001-of-00003.gguf")] == [
        "x-00001-of-00003.gguf", "x-00002-of-00003.gguf", "x-00003-of-00003.gguf"]
    assert gguf.quant_from_name("Qwen3-8B-UD-Q5_K_XL.gguf") == "UD-Q5_K_XL"
    assert gguf.quant_from_name("model-IQ3_S-00001-of-00002.gguf") == "IQ3_S"
    assert gguf.quant_from_name("SmolLM2-135M-Instruct-Q4_0_4_4.gguf") == "Q4_0_4_4"  # ARM repacks are their own files
    assert gguf.quant_from_name("SmolLM2-135M-Instruct-Q4_0.gguf") == "Q4_0"
    with pytest.raises(gguf.GGUFError):
        (tmp_path / "bad.gguf").write_bytes(b"nope")
        gguf.read_file(tmp_path / "bad.gguf")


# --- estimator ---------------------------------------------------------------------------------------

INFO = {"tensor_bytes": 20 * 1024**3, "expert_bytes": 16 * 1024**3, "layers": 40, "kv_elems_per_token": 10240,
        "vocab_size": 150000, "embedding_length": 4096}


def test_placement_prefers_gpu_then_moe_experts_to_ram_then_layers():
    full = estimator.place(INFO, 32768, "q8_0", 30000)
    assert full["placement"] == "gpu"
    hybrid = estimator.place(INFO, 32768, "q8_0", 12000)
    assert hybrid["placement"] == "moe-hybrid" and 0 < hybrid["cpu_moe_layers"] < 40
    assert hybrid["vram_mb"] <= 12000 and hybrid["ram_mb"] > 4000
    dense = dict(INFO, expert_bytes=0)
    partial = estimator.place(dense, 32768, "q8_0", 12000)
    assert partial["placement"] == "partial" and partial["vram_mb"] <= 12000
    assert estimator.place(dense, 32768, "q8_0", 500)["placement"] == "cpu"


def test_small_models_fit_small_machines_without_a_gpu_runtime():
    # SmolLM2-135M Q4_0 as its GGUF header reads. Measured with llama.cpp's CPU build: 281 MB at 4K context, 551 at 16K.
    smol = {"tensor_bytes": 90107136, "kv_elems_per_token": 11520, "vocab_size": 49152, "embedding_length": 576, "layers": 30}
    mac = {"unified_memory": True, "vram_total_mb": None}
    for machine, measured in (({}, 551), (mac, 551)):
        assert not estimator.discrete_gpu(machine)
        placed = estimator.fold_unified(estimator.place(smol, 16384, "f16", None if machine else 0, gpu_runtime=False), machine)
        assert measured <= placed["ram_mb"] <= measured + 300, "no CUDA context, a small process: close to what it uses"
        assert placed["vram_mb"] == 0
    # The case that failed CI on a 7 GB macOS runner: 1.21 GB could be freed, and the estimate asked for more.
    assert estimator.fold_unified(estimator.place(smol, 16384, "q8_0", None, gpu_runtime=False), mac)["ram_mb"] < 1000
    # A discrete GPU keeps the runtime's cost: measured 974 MB of GPU memory and 562 MB of RAM at 16K.
    cuda = estimator.place(smol, 16384, "f16", 30000)
    assert estimator.discrete_gpu({"vram_total_mb": 32000}) and cuda["vram_mb"] >= 974 and cuda["ram_mb"] == 512
    assert estimator.place(INFO, 32768, "q8_0", 500)["ram_mb"] > estimator.place(INFO, 32768, "q8_0", 500, gpu_runtime=False)["ram_mb"]


@pytest.mark.parametrize("ram_room, verdict", [(4700, "wont_fit"), (4800, "fits")])
def test_explicit_cpu_placement_accounts_for_compute_buffers(monkeypatch, ram_room, verdict):
    from types import SimpleNamespace

    info = {
        "tensor_bytes": 4096 * 1024**2,
        "layers": 32,
        "kv_elems_per_token": 2048,
        "vocab_size": 150000,
        "embedding_length": 4096,
    }
    engine = SimpleNamespace(model_info=lambda dep: info, default_settings=lambda dep, info: {})
    monkeypatch.setattr("localdeploy.hub.engines.get", lambda engine_id: engine)
    monkeypatch.setattr(estimator, "_measured", lambda dep: None)
    machine = {"ram_total_mb": ram_room + 1300, "ram_reserve_mb": 1300, "vram_total_mb": 0}
    dep = {"id": "test", "engine": "llamacpp", "context": 8192, "kv": "f16", "kind": "decision"}

    automatic = estimator.estimate(dep, machine=machine)
    forced = estimator.estimate({**dep, "settings": {"gpu_layers": 0}}, machine=machine)

    assert automatic["ram_mb"] == forced["ram_mb"] == 4724
    assert automatic["vram_mb"] == forced["vram_mb"] == 0
    assert automatic["verdict"] == forced["verdict"] == verdict


def test_kv_cost_follows_cache_type():
    assert estimator.kv_bytes_per_token(INFO, "f16") == pytest.approx(20480)
    assert estimator.kv_bytes_per_token(INFO, "q8_0") == pytest.approx(10240 * 34 / 32)


# --- config, names, scheduler (with a fake engine) ---------------------------------------------------

class FakeEngine(engine_base.Engine):
    name = "fake"
    title = "Fake"
    kinds = ("chat", "embed", "rerank", "decision")
    managed_process = True
    supports_anthropic = True

    def __init__(self) -> None:
        self.launched: List[str] = []
        self.stopped: List[str] = []
        self.running_ids: set = set()

    def detect(self):
        return {"installed": True}

    def model_info(self, dep):
        return dict(INFO, tensor_bytes=int(dep.get("size_gb", 10)) * 1024**3, expert_bytes=0)

    def launch(self, dep, port, job=None):
        self.launched.append(dep["id"])
        self.running_ids.add(dep["id"])
        return {"pid": None, "port": port, "base_url": f"http://127.0.0.1:{port}"}

    def ready(self, dep, run):
        return dep["id"] in self.running_ids

    def stop(self, dep, run):
        self.stopped.append(dep["id"])
        self.running_ids.discard(dep["id"])

    def footprint(self, dep, run):
        return {"vram_mb": int(dep.get("size_gb", 10)) * 1024, "ram_mb": 100}


@pytest.fixture()
def hub_config(tmp_path, monkeypatch):
    """A writable config.json with a hub section and a fake engine."""
    cfg = json.loads((PROJECT / "config.example.json").read_text(encoding="utf-8"))
    cfg["hub"] = {"deployments": {
        "big": {"engine": "fake", "model": "big.gguf", "size_gb": 22},
        "small": {"engine": "fake", "model": "small.gguf", "size_gb": 6},
        "pinned": {"engine": "fake", "model": "p.gguf", "size_gb": 6, "pin": True},
        "embedder": {"engine": "fake", "model": "e.gguf", "kind": "embed", "size_gb": 1},
    }, "names": {"local/coder": "big", "local/fast": "small", "local/embed": "embedder"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))
    fake = FakeEngine()
    from localdeploy.hub import engines

    real = engines.registry
    monkeypatch.setattr(engines, "registry", lambda: {**real(), "fake": fake})
    monkeypatch.setattr(config, "DEPLOYMENT_KEYS", config.DEPLOYMENT_KEYS + ("size_gb",))
    monkeypatch.setattr(system, "find_free_port", lambda start, end, taken=(): 8100 + len(taken))
    return fake


def test_names_resolve_only_hub_names_and_deployments(hub_config):
    assert config.resolve("local/coder") == "big"
    assert config.resolve("small") == "small"
    assert config.resolve("gemma3_4b_ollama_safe") is None  # profiles keep their own route
    assert config.resolve("nope") is None


def test_scheduler_starts_side_by_side_then_evicts_least_recently_used(hub_config, monkeypatch):
    free = {"mb": 30000}

    def gpu():
        used = sum(int(config.get_deployment(d).get("size_gb", 0)) * 1024 for d in hub_config.running_ids)
        return {"total_mb": 32000, "used_mb": used, "free_mb": free["mb"] - used}

    monkeypatch.setattr(system, "gpu_memory", gpu)
    scheduler.ensure_ready("small")
    scheduler.ensure_ready("embedder")
    assert hub_config.launched == ["small", "embedder"] and not hub_config.stopped
    state.save_run("small", last_used=1.0)  # small is the least recently used
    scheduler.ensure_ready("big")
    assert hub_config.stopped == ["small"], "only as much as needed is evicted, oldest first"
    assert state.latest("big", "footprint_vram_mb")["value"] == 22 * 1024


def test_eviction_skips_models_that_free_nothing_needed(hub_config, monkeypatch):
    scheduler.ensure_ready("embedder")
    scheduler.ensure_ready("small")
    state.save_run("embedder", vram_mb=0, last_used=1.0)  # least recently used, but holds no VRAM (CPU-only)
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 14000, "free_mb": 18000})
    decision = scheduler.plan(config.get_deployment("big"))
    assert [r["dep_id"] for r in decision["evict"]] == ["small"]


def test_scheduler_refuses_when_pinned_models_block(hub_config, monkeypatch):
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 23000, "free_mb": 9000})
    scheduler.ensure_ready("pinned")
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 30000, "free_mb": 2000})
    decision = scheduler.plan(config.get_deployment("big"))
    assert decision["evict"] == [] or all(r["dep_id"] != "pinned" for r in decision["evict"])


def test_ram_reserve_scales_with_small_machines(hub_config, monkeypatch):
    from localdeploy.hub import estimator

    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 7168, "available_mb": 4000})
    assert estimator.budget()["ram_reserve_mb"] == 1792, "a quarter of a 7 GB machine, not 6 GB"
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 65536, "available_mb": 40000})
    assert estimator.budget()["ram_reserve_mb"] == 6144


def test_unified_memory_counts_the_gpu_share_as_ram(hub_config, monkeypatch):
    # A 7 GB Apple Silicon machine, like GitHub's macOS runner: no VRAM figure, the GPU uses RAM.
    monkeypatch.setattr(system, "gpu_memory", lambda: None)
    monkeypatch.setattr(system, "unified_memory", lambda: True)
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 7168, "available_mb": 5500})
    dep = dict(config.get_deployment("small"), size_gb=1)
    decision = scheduler.plan(dep)
    assert decision["fits"] and "degraded" not in decision, decision["reason"]
    est = decision["estimate"]
    assert est["placement"] == "gpu" and est["vram_mb"] == 0 and est["ram_mb"] > 1024
    too_big = dict(dep, size_gb=6)
    assert not scheduler.plan(too_big)["fits"]


def test_no_gpu_means_cpu_placement_not_a_vram_shortage(hub_config, monkeypatch):
    monkeypatch.setattr(system, "gpu_memory", lambda: None)
    monkeypatch.setattr(system, "unified_memory", lambda: False)
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 49152, "available_mb": 45000})
    decision = scheduler.plan(dict(config.get_deployment("small"), size_gb=1))
    assert decision["fits"] and "degraded" not in decision, decision["reason"]
    assert decision["estimate"]["placement"] == "cpu"


def test_exclusive_deployment_stops_everything_else(hub_config):
    scheduler.ensure_ready("small")
    dep = config.get_deployment("big")
    dep["exclusive"] = True
    decision = scheduler.plan(dep)
    assert [r["dep_id"] for r in decision["evict"]] == ["small"]


def test_idle_reaper_stops_deployments_past_their_timeout(hub_config):
    scheduler.ensure_ready("small")
    state.save_run("small", last_used=0.0)
    stopped = scheduler.reap_idle(now=10_000.0)
    assert stopped == ["small"] and "small" in hub_config.stopped


# --- proxy routing through the gateway -------------------------------------------------------------------

class _Upstream:
    def __init__(self, payload):
        self.ok, self.status_code = True, 200
        self.headers = {"content-type": "application/json"}
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)

    def close(self):
        pass


def test_gateway_routes_hub_names_to_the_engine(hub_config, monkeypatch):
    calls = []

    def fake_post(url, json=None, **kwargs):  # noqa: A002
        calls.append((url, json))
        return _Upstream({"ok": True, "model": json["model"]})

    monkeypatch.setattr(proxy.requests, "post", fake_post)
    client = TestClient(api_server.app)
    resp = client.post("/v1/chat/completions", json={"model": "local/coder", "messages": [{"role": "user", "content": "hi"}],
                                                      "tools": [{"type": "function", "function": {"name": "f"}}]})
    assert resp.status_code == 200 and resp.headers["X-LocalDeploy-Deployment"] == "big"
    url, body = calls[-1]
    assert url.endswith("/v1/chat/completions") and body["model"] == "big" and body["tools"], "tools pass through unchanged"
    resp = client.post("/v1/embeddings", json={"model": "local/embed", "input": ["a"]})
    assert resp.status_code == 200 and calls[-1][0].endswith("/v1/embeddings")
    resp = client.post("/v1/embeddings", json={"model": "local/coder", "input": ["a"]})
    assert resp.status_code == 400, "a chat model is refused for embeddings"
    assert client.post("/v1/rerank", json={"model": "unknown", "query": "q", "documents": ["d"]}).status_code == 404
    models = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert "local/coder" in models and "gemma3_4b_ollama_safe" in models


@pytest.mark.parametrize("path, body", [
    ("/v1/messages", {"system": [{"type": "text", "text": "s" * 27_000}], "tools": [{"name": "f", "description": "t" * 40_000}]}),
    ("/v1/chat/completions", {"tools": [{"type": "function", "function": {"name": "f", "description": "t" * 67_000}}]}),
])
def test_a_coding_agent_works_on_a_default_install(hub_config, monkeypatch, path, body):
    """Claude Code's first message is 67,000 characters and asks for up to 32,000 tokens. The default limits of the
    old profiles (20,000 characters, 2,048 tokens) refused it."""
    sent = []
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **k: sent.append(json) or _Upstream({"ok": True}))
    monkeypatch.setattr(engine_base.Engine, "supports_anthropic", True)
    monkeypatch.delenv("GLOBAL_MAX_PROMPT_CHARS", raising=False)
    monkeypatch.delenv("GLOBAL_MAX_OUTPUT_TOKENS", raising=False)
    request = {"model": "local/coder", "max_tokens": 32_000, "messages": [{"role": "user", "content": "hi"}], **body}
    client = TestClient(api_server.app)
    assert client.post(path, json=request).status_code == 200 and sent[-1]["max_tokens"] == 32_000
    # A limit somebody set still applies, and the refusal says which one it is.
    monkeypatch.setenv("GLOBAL_MAX_PROMPT_CHARS", "20000")
    refused = client.post(path, json=request)
    assert refused.status_code == 400 and "GLOBAL_MAX_PROMPT_CHARS in .env" in refused.json()["error"]["message"]
    monkeypatch.setenv("GLOBAL_MAX_PROMPT_CHARS", "200000")
    monkeypatch.setenv("GLOBAL_MAX_OUTPUT_TOKENS", "4096")
    assert client.post(path, json=request).headers["X-LocalDeploy-Max-Tokens-Clamped"] == "4096"


def _strict_template(messages):
    """What strict chat templates accept (Qwen3.5: a system message only first; Gemma: no two user turns in a row)."""
    roles = [m["role"] for m in messages]
    assert "system" not in roles[1:] and "developer" not in roles, roles
    assert not any(a == b == "user" for a, b in zip(roles, roles[1:])), roles


@pytest.mark.parametrize("path, messages, expected", [
    # Claude Code: a system message after the user's first one, next to the system field.
    ("/v1/messages", [("user", [{"type": "text", "text": "hi"}]), ("system", "agents")],
     [("user", [{"type": "text", "text": "hi"}, {"type": "text", "text": "<system>\nagents\n</system>"}])]),
    # Codex: its instructions, then a developer message.
    ("/v1/chat/completions", [("system", "a"), ("developer", [{"type": "text", "text": "b"}]), ("user", "hi")],
     [("system", "a\n\nb"), ("user", "hi")]),
    ("/v1/chat/completions", [("user", "hi"), ("assistant", "yes"), ("system", "s"), ("developer", "t"), ("user", "go")],
     [("user", "hi"), ("assistant", "yes"), ("user", "<system>\ns\n</system>\n\n<system>\nt\n</system>\n\ngo")]),
    ("/api/chat", [("system", "a"), ("user", "hi"), ("system", "s")], [("system", "a"), ("user", "hi\n\n<system>\ns\n</system>")]),
])
def test_system_messages_arrive_in_a_form_every_chat_template_takes(hub_config, monkeypatch, path, messages, expected):
    sent = []
    answer = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **k: sent.append(json) or _Upstream(answer))
    monkeypatch.setattr(engine_base.Engine, "supports_anthropic", True)
    body = {"model": "local/coder", "max_tokens": 9, "stream": False, "messages": [{"role": r, "content": c} for r, c in messages]}
    if path == "/v1/messages":
        body["system"] = [{"type": "text", "text": "top"}]
    assert TestClient(api_server.app).post(path, json=body).status_code == 200
    assert [(m["role"], m["content"]) for m in sent[-1]["messages"]] == expected
    _strict_template(sent[-1]["messages"])
    assert sent[-1].get("system") == body.get("system"), "nothing to add to it, so it is passed on as it came"


def test_an_ordinary_conversation_is_passed_on_as_it_came():
    turns = [{"role": "system", "content": "s"}, {"role": "user", "content": "a", "name": "x"}, {"role": "user", "content": "b"},
             {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}, {"role": "tool", "tool_call_id": "1", "content": "c"}]
    assert proxy.one_system_message(turns) == turns


def test_doctor_offers_to_remove_the_old_request_limits(hub_config, monkeypatch, tmp_path):
    env = tmp_path / "home" / ".env"
    env.parent.mkdir()
    env.write_text("API_PORT=8000\nGLOBAL_MAX_PROMPT_CHARS=20000\nGLOBAL_MAX_OUTPUT_TOKENS=2048\n", encoding="utf-8")
    monkeypatch.setattr(doctor, "app_home", lambda: env.parent)
    monkeypatch.setenv("GLOBAL_MAX_PROMPT_CHARS", "20000")
    monkeypatch.setenv("GLOBAL_MAX_OUTPUT_TOKENS", "2048")
    issue = doctor.check_request_limits()[0]
    assert "GLOBAL_MAX_PROMPT_CHARS: 20000" in issue["detail"]
    assert doctor.apply_fix("request-limits")["result"]["saved"]
    assert doctor.check_request_limits() == [] and "API_PORT=8000" in env.read_text(encoding="utf-8")
    assert list((env.parent / "logs" / "backups").glob(".env.*")), "a backup is kept"
    monkeypatch.setenv("GLOBAL_MAX_PROMPT_CHARS", "400000")
    assert doctor.check_request_limits() == [], "a limit agents can work with is the owner's choice"


def test_a_forwarded_request_holds_its_deployment_until_the_answer_is_passed_on(hub_config, monkeypatch):
    seen = {}

    class _Stream(_Upstream):
        def iter_content(self, chunk_size=None):
            seen["busy_while_streaming"] = scheduler.busy("big")
            yield b"data: {}\n\n"

    def fake_post(url, json=None, stream=False, **kwargs):  # noqa: A002
        seen["busy_during_request"] = scheduler.busy("big")
        return _Stream({"ok": True}) if stream else _Upstream({"ok": True})

    monkeypatch.setattr(proxy.requests, "post", fake_post)
    client = TestClient(api_server.app)
    body = {"model": "local/coder", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert seen["busy_during_request"] and not scheduler.busy("big")
    assert client.post("/v1/chat/completions", json={**body, "stream": True}).status_code == 200
    assert seen["busy_while_streaming"] and not scheduler.busy("big")
    with pytest.raises(scheduler.Busy):  # an explicit stop of a busy deployment is refused, not forced
        scheduler._LEASES["big"] = 1
        scheduler.stop("big")
    scheduler._LEASES.clear()

    def timeout(url, **kwargs):
        raise proxy.requests.Timeout("no answer")

    monkeypatch.setattr(proxy.requests, "post", timeout)
    assert client.post("/v1/chat/completions", json=body).status_code == 504
    assert scheduler.busy("big"), "an unanswered request may still be generating"
    scheduler.stop("big", force=True)
    assert not scheduler.busy("big")


def test_prompt_size_guard_accepts_json_schema_type_fields():
    from localdeploy.hub.proxy import _text_size

    tools = [{"name": "Edit", "input_schema": {"type": "object", "properties": {
        "type": {"type": ["string", "null"]}, "mode": {"type": {"enum": ["a"]}}}}}]
    assert _text_size(tools) > 0  # Claude Code sends schemas like this; it used to raise "unhashable type"


def test_profile_names_keep_the_existing_route(hub_config, monkeypatch):
    monkeypatch.setattr(proxy, "forward", lambda *a, **k: pytest.fail("profiles must not go through the hub"))
    client = TestClient(api_server.app)
    resp = client.post("/v1/embeddings", json={"model": "gemma3_4b_ollama_safe", "input": "x"})
    assert resp.json()["error"]["type"] == "localdeploy_error"  # answered by the profile route, not forwarded


# --- library -----------------------------------------------------------------------------------------------

def _ollama_store(root: Path) -> None:
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    moe_gguf(blobs / "sha256-aaa")
    (blobs / "sha256-cfg1").write_bytes(b"{}")
    (blobs / "sha256-cfg2").write_bytes(b"{}")
    for tag, cfg in (("m:a", "cfg1"), ("m:b", "cfg2")):
        name, version = tag.split(":")
        manifest = root / "manifests" / "registry.ollama.ai" / "library" / name / version
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaa",
                                                    "size": (blobs / "sha256-aaa").stat().st_size}],
                                        "config": {"mediaType": "application/vnd.docker.container.image.v1+json",
                                                   "digest": f"sha256:{cfg}", "size": 2}}))


def test_library_counts_shared_ollama_weights_once_and_resolves_blobs(tmp_path, monkeypatch):
    _ollama_store(Path(paths.ollama_models_dir()))
    found = {i["id"]: i for i in ollama.ENGINE.library_items()}
    assert set(found) == {"ollama:m:a", "ollama:m:b"}
    assert found["ollama:m:a"]["frees_bytes"] == 2, "deleting one tag frees only its config; the weights are shared"
    assert found["ollama:m:a"]["shares_files_with"] == ["m:b"]
    assert found["ollama:m:a"]["info"]["experts"] == 8
    assert ollama.ollama_blobs("m:a")["model"].name == "sha256-aaa"


def test_library_delete_rules(tmp_path, monkeypatch, hub_config):
    own = paths.models_dir() / "org" / "repo" / "x-Q4_K_M.gguf"
    moe_gguf(own)
    monkeypatch.setattr(library, "hf_cache_items", lambda: [])
    item_id = f"file:{own}"
    preview = library.delete_preview(item_id)
    assert preview["needs_confirm"] is False and preview["blocked"] is None
    config.upsert_deployment("uses-it", {"engine": "fake", "model": "hf:org/repo/x-Q4_K_M.gguf"})
    library._CACHE["items"] = None
    assert "deployment uses-it" in library.delete_preview(item_id)["blocked"]
    with pytest.raises(Exception):
        library.delete(item_id)
    library.delete(item_id, force=True)
    assert not own.exists()


# --- doctor and clients ------------------------------------------------------------------------------------

def test_doctor_says_nothing_about_a_default_before_there_is_a_model(monkeypatch):
    # A fresh install has no default profile and nothing to make one of; the welcome card handles that.
    monkeypatch.setattr(doctor, "_effective_default", lambda: None)
    monkeypatch.setattr(doctor, "_best_default", lambda: None)
    assert doctor.check_default_profile() == []
    monkeypatch.setattr(doctor, "_best_default", lambda: "gemma_safe")
    [issue] = doctor.check_default_profile()
    assert issue["severity"] == "warning" and "None" not in issue["title"] and issue["fix"]["label"] == "Use gemma_safe"


def test_doctor_finds_and_fixes_default_profile_and_port_clash(hub_config, monkeypatch):
    cfg_path = Path(api_server.get_config_path())
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["profiles"]["strata_x"] = {"backend": "strata", "model_id": "s", "base_url": "http://127.0.0.1:8080", "enabled": True}
    cfg["profiles"]["llama_x"] = {"backend": "llamacpp", "model_id": "C:/none.gguf", "base_url": "http://127.0.0.1:8080", "enabled": False}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(system, "port_in_use", lambda port, host="127.0.0.1": False)
    monkeypatch.setenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080")
    issues = {i["id"]: i for i in doctor.run_checks()["issues"]}
    assert "port-clash" in issues and "default-profile" in issues
    result = doctor.apply_fix("port-clash")["result"]
    assert result["port"] != 8080 and "llama_x" in result["moved"]
    assert "port-clash" not in {i["id"] for i in doctor.run_checks()["issues"]}


def test_clients_add_a_localdeploy_provider_and_keep_others(hub_config, tmp_path, monkeypatch):
    from localdeploy.hub import clients

    kilo = Path(tmp_path / "kilo.jsonc")
    kilo.write_text('{\n  // mine\n  "provider": {"other": {"models": {"x": {}}}}, "model": "other/x"\n}', encoding="utf-8")
    monkeypatch.setattr(clients, "verify_models", lambda provider: {"checked": False})
    monkeypatch.setattr(clients, "_capabilities", lambda dep: {"context": 65536, "vision": False, "reasoning": True})
    result = clients.configure("kilo")
    data = json.loads(kilo.read_text(encoding="utf-8"))
    assert "other" in data["provider"] and data["model"] == "other/x", "other providers and the default stay"
    models = data["provider"]["localdeploy"]["models"]
    assert set(models) == {"local/coder", "local/fast"}, "only chat names are offered to coding agents"
    assert models["local/coder"]["limit"]["input"] < 65536
    assert data["provider"]["localdeploy"]["options"]["baseURL"].endswith(":8000/v1")
    assert result["backup"]


def test_llamacpp_asset_choice_matches_the_driver():
    assets = [{"name": n} for n in ("llama-b1-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip",
                                    "llama-b1-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip",
                                    "llama-b1-bin-win-cpu-x64.zip")]
    release = {"tag_name": "b1", "assets": assets}
    assert {a["name"] for a in llamacpp.pick_assets(release, 13)} == {"llama-b1-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"}
    assert {a["name"] for a in llamacpp.pick_assets(release, 12)} == {"llama-b1-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"}
    assert [a["name"] for a in llamacpp.pick_assets(release, None)] == ["llama-b1-bin-win-cpu-x64.zip"]


# Asset names of llama.cpp release b12939 (2026-12), with the tag shortened to b1.
REAL_ASSETS = """cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b1-bin-ubuntu-cuda-13.5-arm64.tar.gz
cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz cudart-llama-bin-win-cuda-12.4-x64.zip cudart-llama-bin-win-cuda-13.5-arm64.zip
cudart-llama-bin-win-cuda-13.5-x64.zip llama-b1-bin-android-arm64.tar.gz llama-b1-bin-linux-arm64-snapdragon.tar.gz
llama-b1-bin-macos-arm64.tar.gz llama-b1-bin-macos-x64.tar.gz llama-b1-bin-ubuntu-arm64.tar.gz
llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz llama-b1-bin-ubuntu-cuda-13.5-arm64.tar.gz llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz
llama-b1-bin-ubuntu-openvino-2026.4.1-x64.tar.gz llama-b1-bin-ubuntu-rocm-10.0-x64.tar.gz llama-b1-bin-ubuntu-sycl-fp16-x64.tar.gz
llama-b1-bin-ubuntu-vulkan-arm64.tar.gz llama-b1-bin-ubuntu-vulkan-x64.tar.gz llama-b1-bin-ubuntu-x64.tar.gz
llama-b1-bin-win-cpu-arm64.zip llama-b1-bin-win-cpu-x64.zip llama-b1-bin-win-cuda-12.4-x64.zip llama-b1-bin-win-cuda-13.5-arm64.zip
llama-b1-bin-win-cuda-13.5-x64.zip llama-b1-bin-win-rocm-10.0-x64.zip llama-b1-bin-win-sycl-x64.zip
llama-b1-bin-win-vulkan-arm64.zip llama-b1-bin-win-vulkan-x64.zip llama-b1-ui.tar.gz llama-b1-xcframework.zip""".split()


@pytest.mark.parametrize("target, cuda, gpu, backend, expected", [
    (("win", "x64"), 13, True, None, {"llama-b1-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip"}),
    (("win", "x64"), None, True, None, {"llama-b1-bin-win-vulkan-x64.zip"}),  # AMD or Intel GPU
    (("win", "x64"), None, False, None, {"llama-b1-bin-win-cpu-x64.zip"}),
    (("win", "x64"), 13, True, "cpu", {"llama-b1-bin-win-cpu-x64.zip"}),  # forced
    (("win", "arm64"), None, True, None, {"llama-b1-bin-win-vulkan-arm64.zip"}),
    (("ubuntu", "x64"), 13, True, None, {"llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz"}),
    (("ubuntu", "x64"), 12, True, None, {"llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"}),
    (("ubuntu", "arm64"), 13, True, None, {"llama-b1-bin-ubuntu-cuda-13.5-arm64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-13.5-arm64.tar.gz"}),
    (("ubuntu", "x64"), 11, True, None, {"llama-b1-bin-ubuntu-vulkan-x64.tar.gz"}),  # driver too old for any CUDA build
    (("ubuntu", "x64"), None, False, None, {"llama-b1-bin-ubuntu-x64.tar.gz"}),
    (("ubuntu", "arm64"), None, False, None, {"llama-b1-bin-ubuntu-arm64.tar.gz"}),
    (("macos", "arm64"), None, True, None, {"llama-b1-bin-macos-arm64.tar.gz"}),
    (("macos", "x64"), None, False, None, {"llama-b1-bin-macos-x64.tar.gz"}),
])
def test_llamacpp_build_for_every_platform(target, cuda, gpu, backend, expected):
    release = {"tag_name": "b1", "assets": [{"name": n} for n in REAL_ASSETS]}
    picked = llamacpp.pick_assets(release, cuda, target, gpu=gpu, backend=backend)
    assert {a["name"] for a in picked} == expected
    assert llamacpp.build_label(picked) == ("Metal" if target[0] == "macos" else "CUDA" if len(expected) == 2
                                            else "Vulkan" if "vulkan" in next(iter(expected)) else "CPU")


def test_llamacpp_release_list_errors_are_explained(monkeypatch):
    # Seen on GitHub's macOS runners: the API answers a rate limit with an object, not a list of releases.
    class Resp:
        status_code = 403
        text = ""

        def json(self):
            return {"message": "API rate limit exceeded for 1.2.3.4."}

    seen = {}
    monkeypatch.setattr(llamacpp.requests, "get", lambda url, timeout, headers: seen.update(headers) or Resp())
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    with pytest.raises(llamacpp.EngineError, match="rate limit exceeded"):
        llamacpp._github_releases()  # noqa: SLF001
    assert seen["Authorization"] == "Bearer t0ken"


def test_llamacpp_archives_extract_safely(tmp_path):
    import io
    import tarfile

    def tarball(name, entries):
        path = tmp_path / name
        with tarfile.open(path, "w:gz") as tf:
            for entry_name, link in entries:
                info = tarfile.TarInfo(entry_name)
                if link is None:
                    data = b"#!/bin/sh\n"
                    info.size, info.mode = len(data), 0o755
                    tf.addfile(info, io.BytesIO(data))
                else:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                    tf.addfile(info)
        return path

    good = tarball("good.tar.gz", [("build/bin/llama-server", None), ("build/bin/libggml.so.0", None),
                                   ("build/bin/libggml.so", "libggml.so.0")])
    dest = tmp_path / "out"
    dest.mkdir()
    llamacpp.extract_archive(good, dest)
    assert (dest / "build/bin/llama-server").read_bytes() == b"#!/bin/sh\n"
    for bad in ([("../evil", None)], [("bin/link", "../../etc/passwd")], [("bin/abs", "/etc/passwd")]):
        with pytest.raises(llamacpp.EngineError):
            llamacpp.extract_archive(tarball("bad.tar.gz", bad), dest)
    assert not (tmp_path / "evil").exists()


def test_llamacpp_command_uses_only_flags_the_build_supports(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "-fa --fit --jinja --cache-reuse --slot-save-path --metrics --spec-type")
    cmd = llamacpp.ENGINE.command({"id": "d", "model": str(model), "context": 8192, "kind": "chat"}, 8101)
    text = " ".join(cmd)
    assert "--fit on" in text and "-ctk q8_0" in text and "--slot-save-path" in text and "-c 8192" in text
    assert "--n-cpu-moe" not in text and "--load-mode" not in text
    embed = llamacpp.ENGINE.command({"id": "e", "model": str(model), "kind": "embed"}, 8102)
    assert "--embeddings" in embed and "--slot-save-path" not in embed


@pytest.mark.parametrize("option", ["--n-cpu-moe", "-ncmoe"])
def test_explicit_layer_settings_survive_planning_and_launch(tmp_path, monkeypatch, option):
    from localdeploy.hub.measurement import llama_settings

    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: tmp_path / "llama-server")
    monkeypatch.setattr(llamacpp, "server_help", lambda e: f"--device --fit [on|off] {option}")
    settings = {"gpu_layers": 10, "n_cpu_moe": 42}
    dep = {"id": "d", "model": str(model), "settings": settings}
    engine = llamacpp.ENGINE
    assert engine.as_planned(dep, "cpu", 1024) == dep
    cmd = engine.command(dep, 8101)
    assert cmd[cmd.index(option) + 1] == "42"
    parsed = llama_settings(cmd)
    assert parsed["gpu_layers"] == 10 and parsed["n_cpu_moe"] == 42 and not parsed["fit"]
    settings["gpu_layers"] = 0
    cmd = engine.command(dep, 8101)
    assert "--device" in cmd and option not in cmd
    settings.pop("gpu_layers")
    assert option in engine.command(dep, 8101)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "--fit")
    with pytest.raises(llamacpp.EngineError, match="n-cpu-moe"):
        engine.command(dep, 8101)
    settings["extra_args"] = ["--cpu-moe"]
    with pytest.raises(ValueError, match="either"):
        engine.command(dep, 8101)


def test_llamacpp_speaks_each_builds_flag_dialect(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    dep = {"id": "d", "model": str(model), "context": 8192, "kind": "chat", "settings": {"spec": "draft-mtp"}}
    # Help lines as llama.cpp b12931 and ik_llama.cpp e7742f5 print them.
    mainline = ("-fit,  --fit [on|off]                   whether to adjust unset arguments\n"
                "--spec-type none,draft-simple,draft-mtp,ngram-simple   speculative decoding types\n")
    ik = ("         --fit                    automatically determine which tensors to offload\n"
          "  --spec-type SPEC[:k=v,...]      canonical speculative stage entry\n"
          "                                  types: none, draft, dflash, mtp, ngram-cache\n")
    monkeypatch.setattr(llamacpp, "server_help", lambda e: mainline)
    text = " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert "--fit on" in text and "--spec-type draft-mtp" in text
    monkeypatch.setattr(llamacpp, "server_help", lambda e: ik)
    text = " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert "--fit -" in text + " -" and "--fit on" not in text, "ik's --fit is a switch"
    assert "--spec-type mtp" in text, "ik names llama.cpp's draft-mtp just mtp"
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "--fit [on|off]\n")
    assert "--spec-type" not in llamacpp.ENGINE.command(dep, 8101), "an unknown type is not passed"


def test_llamacpp_places_layers_itself_when_the_build_has_no_fit(tmp_path, monkeypatch):
    # ik_llama.cpp has no --fit and keeps every layer on the CPU by default.
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "-fa -ngl --n-cpu-moe --jinja --metrics")
    dep = {"id": "d", "model": str(model), "context": 8192, "kind": "chat"}
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 0, "free_mb": 32000})
    assert " -ngl 999" in " ".join(llamacpp.ENGINE.command(dep, 8101)) and "--fit" not in llamacpp.ENGINE.command(dep, 8101)
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 31000, "free_mb": 1000})
    tight = " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert " -ngl 0" in tight, "1 GB free is below the 1.5 GB reserve: nothing goes on the GPU"


def test_system_changes_are_refused_in_tests():
    with pytest.raises(system.ChangeRefused):
        system.spawn(["echo", "hi"], Path("x.log"))
    with pytest.raises(system.ChangeRefused):
        system.set_user_env("X", "1")


def test_hub_routes_answer(hub_config):
    client = TestClient(api_server.app)
    for path in ("/hub/overview", "/hub/deployments", "/hub/doctor", "/hub/clients", "/hub/engines", "/hub/ollama/settings"):
        body = client.get(path).json()
        assert body["success"] is True, (path, body)
    deps = {d["id"]: d for d in client.get("/hub/deployments").json()["deployments"]}
    assert deps["big"]["estimate"]["basis"] in ("gguf", "measured")
    resp = client.post("/hub/names", json={"name": "local/x", "deployment": "small"}).json()
    assert resp["success"] and resp["names"]["local/x"] == "small"
    assert client.post("/hub/names", json={"name": "local/y", "deployment": "missing"}).json()["success"] is False
    _ = shutil


def test_failures_are_explained_in_plain_language():
    from localdeploy.hub import failures

    why = failures.explain("llama_model_load: ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory")
    assert "ran out of memory" in why["problem"] and "context" in why["action"] and "cudaMalloc" in why["evidence"]
    assert "architecture" in failures.explain("error: unknown model architecture: 'qwen9'")["problem"]
    assert failures.explain("all good") is None
    # Seen on a clean ubuntu:24.04: the CPU build needs OpenMP. It is not a missing model file.
    lib = failures.explain("/x/llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared "
                           "object file: No such file or directory")
    assert "system library" in lib["problem"] and "libgomp1" in lib["action"] and "libgomp.so.1" in lib["evidence"]


def test_a_crashed_server_is_restarted_with_back_off(hub_config, monkeypatch):
    scheduler.ensure_ready("small")
    run = state.get_run("small")
    state.save_run("small", pid=424242)  # a process id that is gone
    monkeypatch.setattr(system, "pid_alive", lambda pid: pid != 424242)
    scheduler.invalidate()
    assert all(r["dep_id"] != "small" for r in scheduler.residents()), "a crashed server holds no memory"
    crashed = state.get_run("small")
    assert crashed["status"] == "crashed" and crashed["extra"]["crashes"] == 1
    assert scheduler.restart_crashed(now=crashed["extra"]["next_retry"] - 1) == [], "waits for the back-off"
    hub_config.running_ids.discard("small")
    assert scheduler.restart_crashed(now=crashed["extra"]["next_retry"] + 1) == ["small"]
    assert state.get_run("small")["status"] == "running"
    _ = run


def test_external_servers_map_to_the_gateway_paths():
    from localdeploy.hub.engines import external

    lm = {"id": "x", "model": "qwen", "settings": {"base_url": "http://127.0.0.1:1234/v1"}}
    dmr = {"id": "y", "model": "ai/qwen", "settings": {"base_url": "http://127.0.0.1:12434/engines/v1"}}
    assert external.ENGINE.base_url(lm, {}) == "http://127.0.0.1:1234"
    assert external.ENGINE.base_url(dmr, {}) == "http://127.0.0.1:12434/engines"
    with pytest.raises(Exception):
        external.ENGINE.base_url({"id": "z", "model": "m", "settings": {"base_url": "http://10.0.0.2:1234/v1"}}, {})


def test_continue_config_is_valid_yaml_with_the_names(hub_config, tmp_path, monkeypatch):
    import yaml

    from localdeploy.hub import clients

    path = tmp_path / "continue" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("name: Mine\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: other\n    provider: anthropic\n    model: x\n", encoding="utf-8")
    monkeypatch.setattr(clients, "_capabilities", lambda dep: {"context": 65536, "vision": False, "reasoning": True})
    clients.configure("continue")
    clients.configure("continue")  # idempotent: the managed block is replaced, not repeated
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = [m["name"] for m in data["models"]]
    assert names.count("local/coder") == 1 and "other" in names
    coder = next(m for m in data["models"] if m["name"] == "local/coder")
    assert coder["provider"] == "openai" and coder["apiBase"].endswith(":8000/v1")


def test_continue_config_merges_into_continues_own_default(hub_config, tmp_path, monkeypatch):
    """Continue writes ``models: []`` (and other keys after it) on first start; appending text after that was
    invalid YAML. The names are merged into the parsed file, and an older text block is replaced."""
    import yaml

    from localdeploy.hub import clients

    path = tmp_path / "continue" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("name: Main Config\nversion: 1.0.0\nschema: v1\nmodels: []\ncontext:\n  - provider: code\n"
                    "# --- LocalDeploy names (managed by LocalDeploy) ---\n  - name: local/old\n", encoding="utf-8")
    monkeypatch.setattr(clients, "_capabilities", lambda dep: {"context": 65536, "vision": False, "reasoning": True})
    clients.configure("continue")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["name"] == "Main Config" and data["context"] == [{"provider": "code"}]
    names = {m["name"]: m["roles"] for m in data["models"]}
    assert names["local/coder"] == ["chat", "edit", "apply"] and names["local/embed"] == ["embed"]
    assert "local/old" not in names
    path.write_text("models: [ broken", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        clients.configure("continue")
    assert path.read_text(encoding="utf-8") == "models: [ broken", "an unreadable file is left as it is"


def test_a_busy_self_managed_server_is_waited_for_not_restarted(monkeypatch):
    """Strata missed a health check under load; the hub must not restart a model its engine reports as running."""
    from localdeploy.hub.engines import strata as strata_engine

    dep = {"id": "s", "engine": "strata", "model": "s", "profile": {"strata": {}}}
    monkeypatch.setattr(scheduler.config, "deployments", lambda include_disabled_profiles=False: {"s": dep})
    answers = iter([False, False, True])
    monkeypatch.setattr(strata_engine.StrataEngine, "ready", lambda self, d, r: next(answers))
    monkeypatch.setattr(strata_engine.StrataEngine, "base_url", lambda self, d, r: "http://127.0.0.1:8080")
    monkeypatch.setattr(scheduler, "_engine_runs", lambda engine, d: True)
    monkeypatch.setattr(scheduler.time, "sleep", lambda s: None)
    monkeypatch.setattr(scheduler, "start", lambda *a, **k: pytest.fail("a running server must not be restarted"))
    run = scheduler.ensure_ready("s")
    assert run["status"] == "running"


def test_lm_studio_picks_are_its_gguf_builds(monkeypatch):
    from localdeploy.hub.catalog import huggingface, lmstudio

    calls = []

    def api(path, **params):
        calls.append(params)
        return [{"id": "lmstudio-community/Qwen3.5-9B-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"], "downloads": 9},
                {"id": "lmstudio-community/some-tts-GGUF", "pipeline_tag": "text-to-speech", "tags": ["gguf"]}]

    monkeypatch.setattr(huggingface, "_api", api)
    cards = lmstudio.search("qwen", limit=5)
    assert calls[0]["author"] == "lmstudio-community" and calls[0]["filter"] == "gguf"
    assert [c["id"] for c in cards] == ["lmstudio:lmstudio-community/Qwen3.5-9B-GGUF"]
    assert cards[0]["source"] == "lmstudio" and cards[0]["name"] == "Qwen3.5-9B" and "llamacpp" in cards[0]["engines"]


def test_llamacpp_install_switches_a_release_to_the_build_asked_for(monkeypatch, tmp_path):
    import zipfile

    class Job:
        def __init__(self):
            self.lines = []

        def log(self, text):
            self.lines.append(text)

        def update(self, **_fields):
            pass

    names = {"cpu": "llama-b1-bin-win-cpu-x64.zip", "vulkan": "llama-b1-bin-win-vulkan-x64.zip"}
    release = {"tag_name": "b1", "assets": [{"name": n, "size": 1, "digest": "sha256:x", "browser_download_url": f"https://x/{n}"}
                                            for n in names.values()]}

    def fetch(url, dest, sha256=None, job=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as archive:
            archive.writestr(llamacpp._EXE, url)  # noqa: SLF001 - the "binary" records which archive it came from
        return dest

    monkeypatch.setattr(llamacpp, "_github_releases", lambda: [release])
    monkeypatch.setattr(llamacpp, "this_platform", lambda: ("win", "x64"))
    monkeypatch.setattr(llamacpp, "cuda_major", lambda: None)
    monkeypatch.setattr(llamacpp, "gpu_vendors", lambda: set())
    monkeypatch.setattr(llamacpp.download, "fetch", fetch)
    monkeypatch.setattr(llamacpp.LlamaCppEngine, "_check_runs", lambda self, exe: None)
    seen = {"devices": ["Vulkan0: AMD Radeon RX 7800 XT (RADV NAVI32)"]}
    monkeypatch.setattr(llamacpp.LlamaCppEngine, "devices", lambda self, exe: seen["devices"])
    engine = llamacpp.LlamaCppEngine()
    assert engine.install(Job())["build"] == "CPU"
    switched = engine.install(Job(), {"backend": "vulkan"})
    assert switched["build"] == "Vulkan"
    exe = Path(switched["path"])
    assert exe.read_text() == f"https://x/{names['vulkan']}", "the Vulkan build replaced the CPU one"
    again = Job()
    assert engine.install(again)["build"] == "Vulkan" and "already installed" in again.lines[-1]
    assert "warning" not in switched and switched["devices"] == seen["devices"]

    # Without a Vulkan driver the Vulkan build sees no device and would run on the CPU: the install says so.
    seen["devices"] = []
    monkeypatch.setattr(llamacpp, "_recorded_build", lambda folder: "CPU")
    blind = engine.install(Job(), {"backend": "vulkan"})
    assert "found no Vulkan device" in blind["warning"]


def test_llamacpp_lists_the_devices_a_build_sees(monkeypatch):
    class Out:
        returncode = 0
        stdout = "Available devices:\n  Vulkan0: llvmpipe (LLVM 20.1.2, 256 bits) (48169 MiB, 46566 MiB free)\n"
        stderr = "load_backend: loaded Vulkan backend\n"

    monkeypatch.setattr(llamacpp.system, "run", lambda cmd, timeout=None: Out())
    assert llamacpp.LlamaCppEngine.devices(Path("llama-server")) == ["Vulkan0: llvmpipe (LLVM 20.1.2, 256 bits) (48169 MiB, 46566 MiB free)"]
    Out.stdout = "Available devices:\n  (none)\n"
    assert llamacpp.LlamaCppEngine.devices(Path("llama-server")) == []


def test_a_config_saved_with_a_byte_order_mark_still_loads(tmp_path, monkeypatch):
    """Windows PowerShell 5.1 (run.bat) wrote config.json with a BOM, and every request then failed with a 500."""
    path = tmp_path / "config.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"version": 1, "profiles": {}}).encode())
    monkeypatch.setenv("CONFIG_PATH", str(path))
    assert api_server.load_config()["version"] == 1
    assert config.load_full()["profiles"] == {}
    start = (PROJECT / "scripts" / "start.ps1").read_text(encoding="utf-8")
    assert r'Set-Content -LiteralPath ".\config.json"' not in start and "UTF8Encoding $false" in start


def test_modelscope_cards_pull_through_ollama_and_skip_later_parts(monkeypatch):
    from localdeploy.control import registry
    from localdeploy.hub.catalog import modelscope

    rows = [{"name": "unsloth/Big-GGUF", "description": "", "capabilities": ["tools"], "variants": [
        {"pull_name": "modelscope.cn/unsloth/Big-GGUF:Big-Q4_K_M-00001-of-00002.gguf", "quant": "Q4_K_M", "params_b": 30.5, "download_bytes": 9},
        {"pull_name": "modelscope.cn/unsloth/Big-GGUF:Big-Q4_K_M-00002-of-00002.gguf", "quant": "Q4_K_M", "params_b": 30.5, "download_bytes": 9},
        {"pull_name": "modelscope.cn/unsloth/Big-GGUF:Big-Q8_0.gguf", "quant": "Q8_0", "params_b": 30.5, "download_bytes": 9}]}]
    monkeypatch.setattr(registry, "_modelscope_rows", lambda query, limit: (rows, None))
    card = modelscope.search("big")[0]
    assert card["source"] == "modelscope" and card["engines"] == ["ollama"]
    assert [v["ref"].rsplit(":", 1)[1] for v in card["variants"]] == ["Big-Q4_K_M-00001-of-00002.gguf", "Big-Q8_0.gguf"]


def test_discover_detail_answers_with_the_card_under_model(monkeypatch):
    # The web UI reads data.model (Discover's model dialog); tests/test_ui_playwright.py fakes this same shape.
    from localdeploy.control import hub as hub_routes

    monkeypatch.setattr(hub_routes.catalog, "detail", lambda source, key: {"name": key, "source": source, "variants": []})
    data = TestClient(api_server.app).get("/hub/discover/huggingface/bartowski/Tiny-GGUF").json()
    assert data == {"success": True, "model": {"name": "bartowski/Tiny-GGUF", "source": "huggingface", "variants": []}}


def test_paths_are_shown_from_home_without_the_user_name():
    import os

    from localdeploy.hub import paths

    home = Path.home()
    assert paths.shown(home / ".config" / "kilo.jsonc") == os.path.join("~", ".config", "kilo.jsonc")
    assert paths.shown(home) == "~"
    sibling = str(home) + "x" + os.sep + "file"  # a folder next to home is not home
    assert paths.shown(sibling) == sibling


def test_requests_through_a_name_reach_the_monitor_log():
    from localdeploy.control import monitor
    from localdeploy.hub import proxy

    tail = b'data: {"choices":[],"usage":{"completion_tokens":42},"timings":{"predicted_n":42,"predicted_per_second":312.5}}\n\ndata: [DONE]\n\n'
    proxy._record({"engine": "llamacpp", "model": "tiny.gguf", "context": 4096}, "local/chat", "chat", 0.4, tail)
    last = monitor._request_history[-1]
    assert (last["profile"], last["backend"], last["output_tokens"], last["tokens_per_second"], last["success"]) == ("local/chat", "llamacpp", 42, 312.5, True)


def test_library_answers_from_a_stale_scan_and_rescans_behind_it(monkeypatch):
    import threading
    import time

    from localdeploy.hub import library

    scans, done = [], threading.Event()

    def scan():
        scans.append(1)
        library._CACHE.update({"at": time.time(), "items": [{"id": "new"}]})
        done.set()
        return library._CACHE["items"]

    monkeypatch.setattr(library, "_scan", scan)
    marked = []
    monkeypatch.setattr(library, "_attach_usage", lambda items: marked.append(len(items)))  # loaded and used-by: always fresh
    monkeypatch.setitem(library._CACHE, "items", [{"id": "old"}])
    monkeypatch.setitem(library._CACHE, "at", time.time() - library.CACHE_SECONDS - 5)
    assert library.items() == [{"id": "old"}]  # answered at once
    assert done.wait(5) and scans == [1]  # and rescanned in the background
    assert library.items() == [{"id": "new"}]
    monkeypatch.setitem(library._CACHE, "items", None)  # an explicit invalidation scans before answering
    assert library.items() == [{"id": "new"}] and scans == [1, 1]
    assert marked == [1, 1]  # each cached answer re-marked what is loaded and what uses it


def test_an_installed_ollama_is_started_when_a_model_needs_it(monkeypatch):
    from localdeploy.hub.engines import EngineError, ollama

    answers = iter([{"installed": True, "running": False}] * 3 + [{"installed": True, "running": True}] * 2)
    started = []
    monkeypatch.setattr(ollama.OllamaEngine, "detect", lambda self: next(answers))
    monkeypatch.setattr(ollama, "_start_daemon", lambda env=None: started.append(env))
    monkeypatch.setattr(ollama.time, "sleep", lambda seconds: None)
    ollama.ENGINE.ensure_running()
    ollama.ENGINE.ensure_running()
    assert started == [None], "started once, and left alone when it runs"
    monkeypatch.setattr(ollama.OllamaEngine, "detect", lambda self: {"installed": False, "running": False})
    with pytest.raises(EngineError, match="not installed"):
        ollama.ENGINE.ensure_running()


def test_an_ollama_pull_shows_one_bar_for_the_whole_model(monkeypatch, tmp_path):
    from localdeploy.control import _ollama
    from localdeploy.hub import catalog, downloads
    monkeypatch.setattr("localdeploy.hub.engines.ollama.OllamaEngine.detect", lambda self: {"installed": True, "running": True})

    # Ollama announces each layer only when it starts it: 207 MB, then 812 MB. Discover showed 1.0 GB for the tag.
    events = [{"status": "pulling manifest"},
              {"status": "pulling 5ba2", "digest": "sha256:5ba2", "total": 207, "completed": 100},
              {"status": "pulling 5ba2", "digest": "sha256:5ba2", "total": 207, "completed": 207},
              {"status": "pulling 889e", "digest": "sha256:889e", "total": 812, "completed": 0},
              {"status": "pulling 889e", "digest": "sha256:889e", "total": 812, "completed": 500},
              {"status": "pulling 889e", "digest": "sha256:889e", "total": 812, "completed": 812},
              {"status": "verifying sha256 digest"}, {"status": "success"}]
    monkeypatch.setattr(_ollama, "pull_stream", lambda tag: iter(events))
    monkeypatch.setattr(catalog, "cache_dir", lambda: tmp_path)
    catalog.cached("ollama-tags:qwen3.5", 3600, lambda: [{"tag": "qwen3.5:0.8b", "size_bytes": 1019}])
    clock = iter(range(0, 1000, 2))
    monkeypatch.setattr(downloads.time, "time", lambda: next(clock))
    updates = []

    class Job:
        def check_cancel(self):
            pass

        def update(self, **fields):
            updates.append(fields)

    downloads._pull_ollama(Job(), "qwen3.5:0.8b")  # noqa: SLF001
    percents = [u["percent"] for u in updates if u.get("percent") is not None]
    assert percents == sorted(percents) and percents[-1] == 100.0, "one bar for the model, never back to zero per layer"
    assert percents[1] < 25, "the first layer is a fifth of the model, not all of it"
    assert all("5ba2" not in u["message"] and "889e" not in u["message"] for u in updates), "no layer digests"
    assert updates[2]["message"] == "Downloading qwen3.5:0.8b from Ollama"
    assert updates[-1]["metrics"]["total_bytes"] == 1019


def test_thinking_off_reaches_an_ollama_model():
    # Ollama's OpenAI API ignores chat_template_kwargs: measured, qwen3.5:0.8b still reasoned (194 tokens for a one-liner).
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    from localdeploy.hub.engines import get as get_engine

    ollama = get_engine("ollama")
    ollama.adapt(off, "chat")
    assert off["reasoning_effort"] == "none"
    for body in ({"chat_template_kwargs": {"enable_thinking": True}}, {"messages": []},
                 {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "high"}):
        before = dict(body)
        ollama.adapt(body, "chat")
        assert body == before, "thinking on, no choice, or the client's own effort: left alone"


def test_ollama_tags_for_apple_mlx_are_offered_only_where_they_run(monkeypatch):
    from localdeploy.hub.catalog import ollama_library

    tags = [{"tag": t, "size_bytes": 1} for t in ("qwen3.5:0.8b", "qwen3.5:0.8b-q8_0", "qwen3.5:0.8b-mlx", "qwen3.5:0.8b-mlx-bf16",
                                                   "qwen3.5:0.8b-nvfp4", "qwen3.5:0.8b-mxfp8", "qwen3.5:2b-bf16")]
    monkeypatch.setattr(ollama_library, "search", lambda name, limit=50: [])
    monkeypatch.setattr(ollama_library, "cached", lambda key, ttl, fetch: tags)
    monkeypatch.setattr(ollama_library, "mlx_available", lambda: False)
    refs = [v["ref"] for v in ollama_library.detail("qwen3.5")["variants"]]
    assert refs == ["qwen3.5:0.8b", "qwen3.5:0.8b-q8_0", "qwen3.5:2b-bf16"], "Ollama refuses MLX tags without the MLX runtime"
    monkeypatch.setattr(ollama_library, "mlx_available", lambda: True)
    assert len(ollama_library.detail("qwen3.5")["variants"]) == len(tags), "an Apple Silicon Mac runs them all"


def test_the_memory_reserve_is_set_in_settings(hub_config, monkeypatch):  # noqa: F811
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "free_mb": 30000, "used_mb": 2000})
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 64000, "available_mb": 40000})
    client = TestClient(api_server.app)
    saved = client.post("/hub/budget", json={"vram_reserve_mb": 2048, "ram_reserve_mb": 4096}).json()
    assert saved["success"] and saved["budget"]["vram_reserve_mb"] == 2048 and saved["budget"]["ram_reserve_mb"] == 4096
    assert config.hub_section()["budget"]["ram_reserve_mb"] == 4096, "kept in config.json"
    assert client.get("/hub/running").json()["budget"]["ram_reserve_mb"] == 4096, "the scheduler's budget uses it"
    too_much = client.post("/hub/budget", json={"ram_reserve_mb": 64000}).json()
    assert too_much["success"] is False and "less than the 62.5 GB" in too_much["error"]
    assert client.post("/hub/budget", json={"vram_reserve_mb": -1}).json()["success"] is False
    reset = client.post("/hub/budget", json={"reset": True}).json()
    assert reset["budget"]["vram_reserve_mb"] == 1536 and reset["budget"]["ram_reserve_mb"] == 6144, "the defaults again"


def test_cancelling_an_ollama_download_ends_the_pull(monkeypatch):
    # Measured: after Cancel, Ollama kept writing the model file; the pull's connection stayed open until the GC.
    from localdeploy.control import _ollama
    from localdeploy.hub import downloads
    monkeypatch.setattr("localdeploy.hub.engines.ollama.OllamaEngine.detect", lambda self: {"installed": True, "running": True})

    closed = []

    def pull_stream(tag):
        try:
            while True:
                yield {"status": "pulling 889e", "digest": "sha256:889e", "total": 812, "completed": 10}
        finally:
            closed.append(True)  # the real one closes its HTTP connection here, and Ollama stops

    class Cancelled(Exception):
        pass

    class Job:
        calls = 0

        def check_cancel(self):
            self.calls += 1
            if self.calls > 1:
                raise Cancelled()

        def update(self, **fields):
            pass

    monkeypatch.setattr(_ollama, "pull_stream", pull_stream)
    with pytest.raises(Cancelled):
        downloads._pull_ollama(Job(), "qwen3.5:0.8b")  # noqa: SLF001
    assert closed == [True], "the pull ends with the job, not whenever the garbage collector runs"


def test_cancelling_get_and_run_pauses_its_download(monkeypatch):
    from localdeploy.hub import downloads

    paused = []
    monkeypatch.setattr(downloads, "get", lambda item_id: {"id": item_id, "status": "running", "progress": {}})
    monkeypatch.setattr(downloads, "pause", lambda item_id: paused.append(item_id))

    class Cancelled(Exception):
        pass

    class Job:
        message = ""

        def check_cancel(self):
            raise Cancelled()

    with pytest.raises(Cancelled):
        downloads.wait("dl-1", Job())
    assert paused == ["dl-1"], "the download stops with Get & run; Get & run again resumes it"


def test_start_anyway_lets_a_model_use_the_ram_reserve_down_to_a_floor(hub_config, monkeypatch):
    from localdeploy.hub import estimator

    monkeypatch.setattr(estimator, "estimate", lambda dep, machine=None: {"vram_mb": 0, "ram_mb": 512, "basis": "gguf"})
    # A busy machine: 5.4 GB of RAM is free, LocalDeploy keeps 6 GB free for other programs (a 135M model was refused).
    machine = {"vram_free_mb": 20000, "vram_reserve_mb": 1536, "ram_available_mb": 5500, "ram_reserve_mb": 6144}
    dep = config.get_deployment("small")
    refused = scheduler.plan(dep, current=[], machine=machine)
    assert not refused["fits"] and refused["use_reserve"], "only the reserve is in the way"
    assert "5.4 GB is free" in refused["reason"] and "Settings, Memory budget" in refused["reason"]
    assert "config.json" not in refused["reason"]
    assert scheduler.plan(dict(dep, use_reserve=True), current=[], machine=machine)["fits"], "Start anyway"
    tight = dict(machine, ram_available_mb=1200)
    assert not scheduler.plan(dict(dep, use_reserve=True), current=[], machine=tight)["fits"], "1 GB always stays free"
    assert not scheduler.plan(dep, current=[], machine=tight)["use_reserve"], "Start anyway would not help: not offered"


def test_llamacpp_reasoning_setting_sets_the_default_for_requests(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    help_text = "--jinja\n-rea,  --reasoning [on|off|auto]   Use reasoning/thinking in the chat\n--reasoning-budget N  budget\n"
    monkeypatch.setattr(llamacpp, "server_help", lambda e: help_text)
    dep = {"id": "d", "model": str(model), "kind": "chat", "settings": {"reasoning": "off"}}
    assert "--reasoning off" in " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert "--reasoning" not in " ".join(llamacpp.ENGINE.command({**dep, "settings": {}}, 8101))
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "--jinja\n--reasoning-budget N  budget\n")
    assert "--reasoning off" not in " ".join(llamacpp.ENGINE.command(dep, 8101)), "a build without the flag"


def test_llamacpp_footprint_is_its_own_process(monkeypatch, tmp_path):
    from localdeploy.hub.engines import llamacpp

    monkeypatch.setattr(system, "process_gpu_mb", lambda pid: 1922)
    monkeypatch.setattr(system, "process_rss_mb", lambda pid: 640)
    monkeypatch.setattr(llamacpp.ENGINE, "model_info", lambda dep: None)
    dep = {"id": "d", "model": str(tmp_path / "m.gguf"), "kind": "chat"}
    assert llamacpp.ENGINE.footprint(dep, {"pid": 7}) == {"vram_mb": 1922, "ram_mb": 640}
    wsl = dict(dep, settings={"runtime": "wsl"})
    assert llamacpp.ENGINE.footprint(wsl, {"pid": 7})["vram_mb"] is None, "not a Windows process: whole-GPU change instead"


def test_llamacpp_server_unloads_itself_after_localdeploys_idle_limit(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "m.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "--jinja\n--sleep-idle-seconds SECONDS   idle sleep\n")
    dep = {"id": "d", "model": str(model), "kind": "chat"}
    text = " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert "--sleep-idle-seconds 2100" in text, "30 idle minutes, then five more: only when LocalDeploy is not there"
    assert "--sleep-idle-seconds 900" in " ".join(llamacpp.ENGINE.command({**dep, "ttl_minutes": 10}, 8101))
    assert "--sleep-idle-seconds" not in " ".join(llamacpp.ENGINE.command({**dep, "ttl_minutes": 0}, 8101)), "stays loaded"
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "--jinja\n")
    assert "--sleep-idle-seconds" not in " ".join(llamacpp.ENGINE.command(dep, 8101)), "a build without the flag"

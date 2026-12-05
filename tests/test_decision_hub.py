"""Decision models in the hub: placement, the llama.cpp command, the scheduler, /v1/systemone for hub names,
Get & run, the quick check, the recommender and the MCP tool."""
from __future__ import annotations

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import api_server
from localdeploy.hub import config, decisions, getrun, proxy, quickcheck, recommender, scheduler
from localdeploy.hub.engines import llamacpp
from tests.test_hub import FakeEngine, hub_config, moe_gguf  # noqa: F401 - hub_config is a fixture

ANSWER = {"kind": {"type": "choice", "choice": "code", "probabilities": {"code": 0.997, "chat": 0.003}, "confidence": 0.97}}


# --- placement and estimates ------------------------------------------------------------------------------------------

def test_small_decision_models_go_on_the_cpu_and_big_ones_on_a_gpu_with_room():
    room = {"vram_total_mb": 32000, "vram_free_mb": 30000, "vram_reserve_mb": 1024}
    full = {"vram_total_mb": 32000, "vram_free_mb": 2000, "vram_reserve_mb": 1024}
    assert decisions.choose_device("auto", 0.85, 1_000_000_000, room) == "cpu"
    assert decisions.choose_device("auto", 4.5, 3_700_000_000, room) == "gpu"
    assert decisions.choose_device("auto", 4.5, 3_700_000_000, full) == "cpu", "no room on the GPU: the CPU, not a failure"
    assert decisions.choose_device("auto", 4.5, 3_700_000_000, {"vram_total_mb": 0}) == "cpu"
    assert decisions.choose_device("gpu", 0.85, 1, room) == "gpu", "an explicit choice wins"
    with pytest.raises(ValueError):
        decisions.choose_device("tpu", 1, 1, room)


def test_latency_estimate_matches_the_benchmark_it_comes_from():
    assert 500 <= decisions.latency_ms(0.85, "Q4_K_M", "cpu", 8) <= 700  # measured 0.61 s
    assert decisions.latency_ms(0.85, "Q8_0", "cpu", 8) > decisions.latency_ms(0.85, "Q4_K_M", "cpu", 8)
    assert decisions.latency_ms(0.85, "Q4_K_M", "cpu", 4) > decisions.latency_ms(0.85, "Q4_K_M", "cpu", 16)
    assert decisions.latency_ms(4.5, "Q4_K_M", "gpu") < 300  # measured 0.18 s
    assert decisions.latency_ms(None, "Q4_K_M", "cpu") is None


def test_threads_leave_room_for_the_language_model():
    assert decisions.default_threads(16) == 8 and decisions.default_threads(8) == 4 and decisions.default_threads(2) == 2


def test_quantized_files_are_named_like_the_published_ones(tmp_path):
    assert decisions.quantized_path(tmp_path / "vllm-d3-lite-BF16.gguf", "q4_k_m").name == "vllm-d3-lite-Q4_K_M.gguf"
    assert decisions.quant_of("vllm-d3-lite-Q8_0.gguf") == "Q8_0" and decisions.quant_of("d1-3B-BF16.gguf") == "BF16"


# --- the llama.cpp command ------------------------------------------------------------------------------------------

def test_a_cpu_decision_deployment_runs_on_the_cpu_only_with_its_thread_share(tmp_path, monkeypatch):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    model = moe_gguf(tmp_path / "d.gguf")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: "-fa --fit --jinja --cache-reuse --slot-save-path --metrics --device")
    dep = {"id": "router", "model": str(model), "kind": "decision", "settings": decisions.deployment_settings("cpu", threads=4)}
    cmd = llamacpp.ENGINE.command(dep, 8101)
    text = " ".join(cmd)
    assert "-ngl 0" in text and "--device none" in text and "-t 4" in text
    assert "-b 4096 -ub 4096" in text and "-np 1" in text and "-c 4096" in text, "the whole question is read in one batch"
    assert "--jinja" not in text and "--slot-save-path" not in text and "-ctk" not in text, "nothing chat-specific"
    gpu = llamacpp.ENGINE.command({**dep, "settings": decisions.deployment_settings("gpu")}, 8102)
    assert "-ngl 999" in " ".join(gpu) and "--device" not in gpu
    assert llamacpp.ENGINE.tune_candidates(dep, None) == []


# --- the scheduler: a CPU decision model runs beside a model that runs alone ---------------------------------------

@pytest.fixture()
def with_router(hub_config):  # noqa: F811
    config.upsert_deployment("router", {"engine": "fake", "model": "r.gguf", "kind": "decision", "size_gb": 1,
                                        "settings": decisions.deployment_settings("cpu", threads=4)})
    config.set_name("local/router", "router")
    return hub_config


def test_starting_an_exclusive_model_keeps_the_cpu_decision_model(with_router):
    scheduler.ensure_ready("small")
    scheduler.ensure_ready("router")
    big = dict(config.get_deployment("big"), exclusive=True)
    assert [r["dep_id"] for r in scheduler.plan(big)["evict"]] == ["small"]


def test_starting_the_cpu_decision_model_does_not_stop_an_exclusive_one(with_router):
    big = config.get_deployment("big")
    config.upsert_deployment("big", {**{k: v for k, v in big.items() if k != "id"}, "exclusive": True})
    scheduler.ensure_ready("big")
    assert scheduler.plan(config.get_deployment("router"))["evict"] == []
    gpu_router = dict(config.get_deployment("router"), settings=decisions.deployment_settings("gpu"))
    assert [r["dep_id"] for r in scheduler.plan(gpu_router)["evict"]] == ["big"], "on the GPU it is an ordinary model"


# --- /v1/systemone for hub names ----------------------------------------------------------------------------------

def test_systemone_answers_through_a_hub_decision_name(with_router, monkeypatch):
    sent = []

    def forward(dep_id, api, body):
        sent.append((dep_id, api, body))
        return JSONResponse({"model": "C:/Users/someone/models/vllm-d3-lite-Q8_0.gguf", "answers": ANSWER,
                             "usage": {"input_tokens": 231, "output_tokens": 0}})

    monkeypatch.setattr(proxy, "forward", forward)
    client = TestClient(api_server.app)
    body = {"state": "Fix the failing test", "questions": {"kind": {"type": "choice", "instructions": "What?",
                                                                    "criteria": {"code": "code", "chat": "chat"}}}}
    data = client.post("/v1/systemone", json={**body, "model": "local/router"}).json()
    assert data["answers"] == ANSWER and data["model"] == "local/router", "the file path is not passed on"
    assert data["usage"]["input_tokens"] == 231 and "latency_ms" in data
    assert sent[0][:2] == ("router", "decide")
    assert client.post("/v1/systemone", json=body).json()["model"] == "local/router", "the hub's decision name is the default"
    bad = client.post("/v1/systemone", json={"state": "x", "questions": {"q": {"type": "maybe"}}, "model": "local/router"})
    assert bad.status_code == 400 and len(sent) == 2, "a malformed question never reaches the model"


def test_chat_on_a_decision_name_is_refused_clearly(with_router, monkeypatch):
    monkeypatch.setattr(scheduler, "acquire", lambda *a, **k: pytest.fail("a decision model must not be started for chat"))
    response = TestClient(api_server.app).post("/v1/chat/completions", json={"model": "local/router", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 400 and "decision model" in response.json()["error"]["message"]


def test_the_proxy_does_not_name_the_model_to_llama_server(monkeypatch, tmp_path):
    captured = {}

    class Upstream:
        ok, status_code, headers, content = True, 200, {"content-type": "application/json"}, b'{"answers": {}}'

        def close(self):
            pass

    monkeypatch.setattr(config, "get_deployment", lambda d: {"id": d, "engine": "llamacpp", "kind": "decision", "model": "x.gguf"})
    monkeypatch.setattr(scheduler, "acquire", lambda *a, **k: {"port": 8131, "base_url": "http://127.0.0.1:8131"})
    monkeypatch.setattr(scheduler, "release", lambda *a, **k: None)
    monkeypatch.setattr(proxy.requests, "post", lambda url, json=None, **k: captured.update(url=url, body=json) or Upstream())
    proxy.forward("router", "decide", {"model": "local/router", "state": "s", "questions": {}})
    assert captured["url"].endswith("/v1/systemone") and "model" not in captured["body"]


# --- Get & run ----------------------------------------------------------------------------------------------------

def test_get_and_run_places_a_decision_model_and_names_it_local_router(with_router, monkeypatch, tmp_path):
    from localdeploy.hub import paths

    monkeypatch.setattr(paths, "models_dir", lambda: tmp_path)
    file = moe_gguf(tmp_path / "ggml-org" / "vllm-d3-lite-GGUF" / "vllm-d3-lite-Q8_0.gguf")
    assert file.exists()
    monkeypatch.setattr(getrun, "_ensure_llamacpp", lambda job, dep_id: None)
    monkeypatch.setattr(scheduler, "start", lambda dep_id, **k: {"status": "running"})
    monkeypatch.setattr(scheduler, "is_running", lambda dep_id: False)

    class Job:
        def update(self, **k):
            pass

        def log(self, text):
            pass

    result = getrun.get_and_run(Job(), "hf:ggml-org/vllm-d3-lite-GGUF/vllm-d3-lite-Q8_0.gguf", "llamacpp",
                                use_case="decision", check=False, device="cpu")
    dep = config.get_deployment(result["deployment"])
    assert result["device"] == "cpu" and dep["kind"] == "decision" and dep["settings"]["gpu_layers"] == 0
    assert dep["ttl_minutes"] == 0, "a CPU router stays loaded"
    assert "local/router" not in result["names"], "local/router is already taken in this config, so it is not replaced"
    with pytest.raises(ValueError):
        getrun.get_and_run(Job(), "ollama:qwen3:8b", "llamacpp", use_case="decision", quantize="Q4_K_M")


# --- quick check, recommender, MCP -----------------------------------------------------------------------------------

def test_quick_check_asks_a_decision_model_a_question(monkeypatch):
    dep = {"id": "router", "engine": "llamacpp", "kind": "decision", "model": "x.gguf"}
    monkeypatch.setattr(quickcheck.config, "get_deployment", lambda d: dep)
    monkeypatch.setattr(quickcheck.scheduler, "ensure_ready", lambda *a, **k: {"port": 8131, "base_url": "http://127.0.0.1:8131"})
    recorded = []
    monkeypatch.setattr(quickcheck.state, "record", lambda *a, **k: recorded.append(a))
    monkeypatch.setattr(quickcheck.state, "event", lambda *a, **k: None)

    class Response:
        ok, status_code = True, 200

        def json(self):
            return {"answers": ANSWER}

    monkeypatch.setattr(quickcheck.requests, "post", lambda url, json=None, **k: Response())
    out = quickcheck.run("router")
    assert out["passed"] and out["answer"]["choice"] == "code" and "decision_ms" in out
    assert recorded[0][2] == "quick_decision_ms"


def test_recommender_places_each_decision_model_and_estimates_its_answer_time(monkeypatch):
    monkeypatch.setattr(recommender, "hardware", lambda: {"gpu": "test"})
    monkeypatch.setattr(recommender, "_installed_refs", lambda: {})
    monkeypatch.setattr(recommender.estimator, "budget", lambda: {"vram_total_mb": 32000, "vram_free_mb": 30000, "vram_reserve_mb": 1024,
                                                                  "ram_available_mb": 48000, "ram_reserve_mb": 4096})
    monkeypatch.setattr(decisions, "default_threads", lambda cores=None: 8)
    result = recommender.recommend("decision", prefer="balanced", limit=5)
    picks = {p["model"]["id"].split(":", 1)[-1]: p for p in result["picks"]}
    assert picks["d3-lite"]["device"] == "cpu" and picks["d3-mini"]["device"] == "gpu"
    assert picks["d3-lite"]["get_and_run"]["quantize"] == "Q4_K_M" and picks["d3-lite"]["latency_ms"] < 1000
    assert result["picks"][0]["latency_ms"] <= 1500, "balanced: the most accurate one that answers within 1.5 s"
    speed = recommender.recommend("decision", prefer="speed", limit=5)["picks"]
    assert [p["latency_ms"] for p in speed] == sorted(p["latency_ms"] for p in speed)


def test_decision_is_a_use_case_everywhere():
    from localdeploy.hub import catalog

    assert "decision" in catalog.USE_CASES and getrun.NAME_FOR_USE_CASE["decision"] == "local/router"
    found = catalog.search("d3", source="curated", use_case="decision")["results"]
    assert {r["key"] for r in found} >= {"d3-lite", "d3-mini"}


def test_hugging_face_search_finds_decision_models_by_their_tag(monkeypatch, hub_config):  # noqa: F811
    from localdeploy.hub import catalog
    from localdeploy.hub.catalog import huggingface

    calls = []
    gguf_repo = {"id": "ggml-org/vllm-d3-lite-GGUF", "pipeline_tag": "image-text-to-text",
                 "tags": ["gguf", "decision-model", "license:apache-2.0"]}
    full_repo = {"id": "vllm-sr/d3-lite", "pipeline_tag": "zero-shot-classification", "tags": ["safetensors", "decision-model"]}

    def api(path, **params):
        calls.append((path, params))
        if path.startswith("models/"):
            return full_repo if path == "models/vllm-sr/d3-lite" else []
        if params.get("filter") == "decision-model":
            return [gguf_repo, full_repo]
        return [gguf_repo, {"id": "Qwen/Qwen3.5-9B", "pipeline_tag": "text-generation", "tags": []}]

    monkeypatch.setattr(huggingface, "_api", api)
    found = catalog.search("d3-decision-test", source="huggingface", use_case="decision")["results"]
    assert calls[0][1]["filter"] == "decision-model", "a decision search asks the Hub for the tag"
    assert [r["key"] for r in found] == ["ggml-org/vllm-d3-lite-GGUF", "vllm-sr/d3-lite"]
    assert all(r["use_cases"] == ["decision"] for r in found), "not a vision or chat model because of its pipeline tag"
    general = huggingface.search("d3-general-test", limit=5)
    assert "filter" not in calls[-1][1]
    assert {r["key"]: r["use_cases"] for r in general}["ggml-org/vllm-d3-lite-GGUF"] == ["decision"]
    detail = huggingface.detail("vllm-sr/d3-lite")
    assert [v["engine"] for v in detail["variants"]] == ["vllm"], "Afterimage does not serve decision checkpoints"


def test_mcp_decide_builds_a_choice_or_a_yes_no_question():
    pytest.importorskip("mcp")
    import asyncio

    from localdeploy.mcp_server import Gateway, build_server

    calls = []

    class Recording(Gateway):
        async def request(self, method, path, params=None, body=None, timeout=20):
            calls.append((method, path, body))
            return {"answers": ANSWER, "model": "local/router"}

    server = build_server(Recording("http://127.0.0.1:8000"), allow_changes=False)

    async def run():
        await server.call_tool("decide", {"state": "fix my test", "question": "What?", "options": {"code": "c", "chat": "h"}})
        await server.call_tool("decide", {"state": "fix my test", "question": "Is it urgent?", "model": "local/router"})

    asyncio.run(run())
    assert calls[0][:2] == ("POST", "/v1/systemone") and calls[0][2]["questions"]["answer"]["type"] == "choice"
    assert calls[1][2]["questions"]["answer"]["type"] == "noul" and calls[1][2]["model"] == "local/router"


def test_vllm_serves_decision_checkpoints_on_the_gpu_only(with_router, monkeypatch):
    from localdeploy.hub.engines import vllm

    assert "decision" in vllm.ENGINE.kinds and vllm.ENGINE.systemone_model, "vLLM hosts several models: it is told which"
    vllm_dep = {"id": "vd", "engine": "vllm", "kind": "decision", "settings": decisions.deployment_settings("cpu")}
    assert not decisions.on_cpu(vllm_dep), "a vLLM decision model holds GPU memory, so it is never a CPU companion"
    assert vllm.ENGINE.tune_candidates(vllm_dep, None) == []

"""The speed-ups registry: what applies to a deployment, switching techniques, draft models, engine flags, and the
tuner's quality gate for lossy changes."""
from __future__ import annotations

import pytest

from localdeploy.hub import config, speedups, state, tune
from localdeploy.hub.engines import llamacpp, vllm
from tests.test_hub import hub_config, moe_gguf  # noqa: F401 - fixture

HELP = ("-ctk TYPE allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl\n"
        "--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,ngram-simple,ngram-cache\n"
        "-md, --model-draft FNAME\n-ngld N\n--load-mode MODE\n-fa --fit --jinja --cache-reuse --slot-save-path --metrics")


@pytest.fixture()
def llama_dep(hub_config, tmp_path, monkeypatch):  # noqa: F811
    model = moe_gguf(tmp_path / "big-Q4_K_M.gguf")
    config.upsert_deployment("coder", {"engine": "llamacpp", "model": str(model), "kind": "chat"})
    monkeypatch.setattr(speedups, "_build_help", lambda engine, dep: HELP)
    monkeypatch.setattr(speedups, "find_draft", lambda dep, info: None)
    return "coder"


def _by_id(dep_id):
    return {t["id"]: t for t in speedups.list_for(dep_id)["techniques"]}


def test_each_technique_says_whether_it_applies_and_whether_it_is_on(llama_dep):
    t = _by_id(llama_dep)
    assert not t["mtp"]["available"] and "no MTP heads" in t["mtp"]["why_not"]
    assert t["ngram"]["available"] and not t["ngram"]["on"]
    assert t["kv_q8"]["on"] and t["kv_q8"]["source"] == "default" and not t["kv_q8"]["exact"]
    assert t["prompt_cache"]["on"] and t["flash_attn"]["on"]
    assert not t["draft"]["available"] and "same family" in t["draft"]["why_not"]
    assert t["kv_fp8"]["experimental"] and t["kv_fp8"]["available"]
    assert not t["kv_turboquant"]["available"], "this build lists no TurboQuant type"
    assert all(t[k]["evidence"][0]["url"].startswith("https://") for k in t)
    assert "vllm_prefix" not in t, "only the deployment's own engine's techniques"


def test_a_switch_writes_the_setting_and_overrides_the_tuner(llama_dep):
    def mutate(hub, _cfg):
        hub["deployments"]["coder"]["tuned"] = {"spec": "ngram-simple", "flash_attn": "on"}

    config.save_hub(mutate)
    assert _by_id(llama_dep)["ngram"]["source"] == "tuned"
    speedups.set_technique(llama_dep, "ngram", False)
    raw = config.hub_section()["deployments"]["coder"]
    assert raw["settings"]["spec"] is None and "spec" not in raw["tuned"] and raw["tuned"]["flash_attn"] == "on"
    speedups.set_technique(llama_dep, "kv_q4", True)
    assert _by_id(llama_dep)["kv_q4"]["on"] and not _by_id(llama_dep)["kv_q8"]["on"]
    with pytest.raises(ValueError, match="not available"):
        speedups.set_technique(llama_dep, "mtp", True)
    with pytest.raises(ValueError, match="does not apply"):
        speedups.set_technique(llama_dep, "vllm_prefix", True)


def test_the_tuner_tries_available_techniques_that_are_off_and_not_experimental_ones(llama_dep):
    dep = config.get_deployment(llama_dep)
    names = {c["id"]: c for c in llamacpp.ENGINE.tune_candidates(dep, llamacpp.ENGINE.model_info(dep))}
    assert names["ngram"]["settings"] == {"spec": "ngram-simple"} and not names["ngram"]["lossy"]
    assert names["kv_q4"]["lossy"] and "prompt_cache" not in names, "a technique that is on already is not tried again"
    assert names["kv_q8"]["settings"] == {"kv": "f16"}, "the full-precision KV cache is also measured"
    assert "kv_fp8" not in names and "dflash" not in names, "experimental ones only when asked"
    with_experimental = {c["id"] for c in speedups.candidates(dep, llamacpp.ENGINE.model_info(dep), llamacpp.ENGINE, experimental=True)}
    assert "kv_fp8" in with_experimental


def test_a_draft_model_of_the_same_family_is_found_and_passed_to_llama_server(llama_dep, monkeypatch, tmp_path):
    exe = tmp_path / "llama-server.exe"
    exe.write_text("")
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: exe)
    monkeypatch.setattr(llamacpp, "server_help", lambda e: HELP)
    dep = dict(config.get_deployment(llama_dep), settings={"spec": "draft-simple", "draft_model": str(tmp_path / "small.gguf")})
    cmd = " ".join(llamacpp.ENGINE.command(dep, 8101))
    assert "--spec-type draft-simple" in cmd and f"-md {tmp_path / 'small.gguf'}" in cmd and "-ngld 999" in cmd
    ngram = " ".join(llamacpp.ENGINE.command(dict(dep, settings={"spec": "ngram-simple", "draft_model": "x.gguf"}), 8101))
    assert "-md" not in ngram, "self-speculation needs no draft model"


def test_find_draft_picks_the_smallest_compatible_model(monkeypatch):
    from localdeploy.hub import gguf, library

    items = [
        {"format": "gguf", "path": "/m/qwen3-0.6b.gguf", "info": {"arch": "qwen3", "params_b": 0.6}},
        {"format": "gguf", "path": "/m/qwen3-1.7b.gguf", "info": {"arch": "qwen3", "params_b": 1.7}},
        {"format": "gguf", "path": "/m/llama-1b.gguf", "info": {"arch": "llama", "params_b": 1.0}},
        {"format": "gguf", "path": "/m/qwen3-14b.gguf", "info": {"arch": "qwen3", "params_b": 14.0}},
    ]
    vocab = {"qwen3-0.6b": 151936, "qwen3-1.7b": 151936, "llama-1b": 128256, "qwen3-14b": 151936}
    monkeypatch.setattr(library, "items", lambda: items)
    monkeypatch.setattr(gguf, "read_cached", lambda p: {"vocab_size": vocab[str(p).replace("\\", "/").split("/")[-1][:-5]]})
    target = {"arch": "qwen3moe", "params_b": 30.0, "vocab_size": 151936}
    assert speedups.find_draft({}, target).replace("\\", "/").endswith("qwen3-0.6b.gguf")
    assert speedups.find_draft({}, dict(target, vocab_size=1)) is None, "a different tokenizer cannot draft"
    assert speedups.find_draft({}, dict(target, params_b=4.0)) is None, "a draft must be much smaller"


def test_vllm_speculation_and_loading_flags(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(vllm, "find", lambda settings=None, wake=False: "/usr/bin/vllm")
    monkeypatch.setattr(vllm.sys, "platform", "linux")
    monkeypatch.setattr(vllm.system, "spawn", lambda cmd, log, env=None: captured.setdefault("cmd", cmd) and 123)
    monkeypatch.setattr(vllm.VllmEngine, "_gpu_fraction", lambda self, dep: 0.5)
    dep = {"id": "v", "engine": "vllm", "model": "org/model", "kind": "chat",
           "settings": {"speculative": {"method": "ngram", "num_speculative_tokens": 4}, "load_format": "runai_streamer", "kv": "auto"}}
    vllm.ENGINE.launch(dep, 8200)
    cmd = " ".join(captured["cmd"])
    assert '--speculative-config {"method": "ngram", "num_speculative_tokens": 4}' in cmd and "--load-format runai_streamer" in cmd
    assert "--kv-cache-dtype" not in cmd and "--enable-prefix-caching" in cmd


def test_turboquant_is_offered_only_by_builds_that_name_it():
    assert speedups.turboquant_type("allowed values: f16, q8_0, tq3_0, q4_0") == "tq3_0"
    assert speedups.turboquant_type(HELP) is None


# --- the tuner's quality gate ---------------------------------------------------------------------------------------------

def test_a_lossy_change_must_keep_quality_and_an_exact_one_only_speed(llama_dep, monkeypatch):
    class Job:
        def update(self, **k):
            pass

        def log(self, text):
            self.lines = getattr(self, "lines", []) + [text]

        def check_cancel(self):
            pass

    current = {"tuned": {}}
    monkeypatch.setattr(tune, "_restart", lambda dep_id, job: 1.0)
    monkeypatch.setattr(tune, "_vram", lambda dep_id: 1000)
    monkeypatch.setattr(tune, "_set_tuned", lambda dep_id, tuned: current.__setitem__("tuned", dict(tuned or {})))
    speed = {"ngram": 140.0, "q4_0": 160.0}
    monkeypatch.setattr(tune, "measure", lambda dep_id, agent=False: {
        "decode_tps": speed["ngram"] if current["tuned"].get("spec") == "ngram-simple" and current["tuned"].get("kv") != "q4_0"
        else speed["q4_0"] if current["tuned"].get("kv") == "q4_0" else 100.0, "prefill_tps": 1000.0, "agent_prefill_s": 0.2})
    monkeypatch.setattr(tune, "quality", lambda dep_id, count=6: 0.6 if current["tuned"].get("kv") == "q4_0" else 0.9)
    job = Job()
    result = tune.tune(job, llama_dep, only=["ngram", "kv_q4"])
    by = {r["name"]: r for r in result["results"]}
    assert by["N-gram self-speculation"]["kept"], "exact and 40% faster"
    assert not by["4-bit KV cache"]["kept"] and by["4-bit KV cache"]["quality_after"] == 0.6, "faster, but quality fell"
    assert result["kept"] == {"spec": "ngram-simple"}
    recorded = state.latest(llama_dep, "speedup:kv_q4")
    assert recorded and recorded["extra"]["kept"] is False and recorded["extra"]["quality_before"] == 0.9


# --- switching and loading --------------------------------------------------------------------------------------------

def test_vllm_sleeps_at_level_1_only_when_ram_can_hold_the_weights(monkeypatch):
    from localdeploy.hub import estimator

    monkeypatch.setattr(estimator, "budget", lambda: {"ram_available_mb": 40000, "ram_reserve_mb": 6000})
    run = {"vram_mb": 20000}
    assert vllm.ENGINE.sleep_level({"settings": {}}, run) == 1
    assert vllm.ENGINE.sleep_level({"settings": {}}, {"vram_mb": 40000}) == 2, "34 GB free cannot hold 40 GB of weights"
    assert vllm.ENGINE.sleep_level({"settings": {"sleep_level": 2}}, run) == 2, "an explicit level wins"


def test_the_page_cache_warmer_reads_recently_used_stopped_models_when_asked(hub_config, tmp_path, monkeypatch):  # noqa: F811
    from localdeploy.hub import estimator, prefetch, scheduler

    model = moe_gguf(tmp_path / "recent.gguf")
    config.upsert_deployment("recent", {"engine": "llamacpp", "model": str(model)})
    config.upsert_deployment("never", {"engine": "llamacpp", "model": str(moe_gguf(tmp_path / "never.gguf"))})
    monkeypatch.setattr(estimator, "budget", lambda: {"ram_available_mb": 40000})
    monkeypatch.setattr(prefetch, "_LAST", {})
    assert prefetch.tick(idle_s=3600) == [], "off unless turned on"

    def turn_on(hub, _cfg):
        hub["speedups"] = {"warm_page_cache": True}

    config.save_hub(turn_on)
    state.save_run("recent", engine="llamacpp", status="running", last_used=1000.0, ready_at=900.0)
    monkeypatch.setattr(scheduler.get_engine("llamacpp"), "stop", lambda dep, run: None)
    scheduler.stop("recent", "test")
    assert state.latest("recent", "last_used")["value"] == 1000.0, "the last use outlives the run record"
    assert prefetch.choose(now=50_000.0, running=set()) == [model], "only a model that was used, and is stopped"
    assert prefetch.tick(idle_s=10) == [], "never while requests are coming in"
    assert prefetch.warm(model, rate=10**12) == model.stat().st_size
    assert prefetch.choose(running=set()) == [], "not again within six hours"

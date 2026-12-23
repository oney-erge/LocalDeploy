"""Discover, the recommender, get-and-run planning, the download queue and the quick check (no network)."""
from __future__ import annotations

import pytest

from localdeploy.hub import downloads, getrun, quickcheck, recommender
from localdeploy.hub.catalog import USE_CASES, curated, ollama_library

SEARCH_HTML = """
<a href="/library/qwen3.8" class="group"> <h2 title="qwen3.8"><span>qwen3.8</span></h2>
<span title="Updated December 2, 2026">3h</span>
<span class="inline-flex bg-indigo-50 text-indigo-600">vision</span><span class="bg-indigo-50">tools</span>
<p class="mt-1">Qwen3.8 delivers gains in coding &amp; agents.</p>
<span title="8,006,314 downloads"><span>8M</span></span><span class="bg-[#ddf4ff] text-blue-600">27b</span> </a>
<a href="/library/nomic-embed-text" class="group"><h2><span>nomic-embed-text</span></h2>
<span class="bg-indigo-50">embedding</span><p>A high-performing open embedding model.</p>
<span title="60,000,000 downloads"><span>60M</span></span></a>
"""
TAGS_HTML = """
<a href="/library/qwen3:14b" class="md:hidden"><span>qwen3:14b</span><span> bdbd181c33f2 · 9.3GB · 40K context window · Text input · 1 year ago</span></a>
<a href="/library/qwen3:0.6b" class="md:hidden"><span>qwen3:0.6b</span><span> 7df6b6e09427 · 523MB · 40K context window · Text, Image input</span></a>
"""


def test_ollama_pages_parse_into_cards_and_tags():
    items = ollama_library.parse_search(SEARCH_HTML)
    assert [i["name"] for i in items] == ["qwen3.8", "nomic-embed-text"]
    first = items[0]
    assert first["capabilities"] == ["vision", "tools"] and first["downloads"] == 8006314 and first["params_b"] == 27.0
    assert first["description"].endswith("coding & agents.")
    card = ollama_library._to_card(first)  # noqa: SLF001
    assert "coding" in card["use_cases"] and "vision" in card["use_cases"]
    assert ollama_library._to_card(items[1])["use_cases"] == ["embed"]  # noqa: SLF001
    tags = {t["tag"]: t for t in ollama_library.parse_tags(TAGS_HTML, "qwen3")}
    assert tags["qwen3:14b"]["size_bytes"] == 9_300_000_000 and tags["qwen3:14b"]["context"] == 40960
    assert tags["qwen3:0.6b"]["size_bytes"] == 523_000_000 and "image" in tags["qwen3:0.6b"]["inputs"]


def test_curated_list_is_well_formed():
    engines = {"ollama", "llamacpp", "strata", "vllm", "afterimage"}
    for entry in curated.entries():
        assert set(entry["use_cases"]) <= set(USE_CASES), entry["id"]
        assert entry["variants"] and all(v["engine"] in engines and v["ref"] for v in entry["variants"]), entry["id"]
    for use_case in USE_CASES:
        assert curated.for_use_case(use_case), f"nothing curated for {use_case}"


def _machine(monkeypatch, vram_gb: int, ram_gb: int, gpu: str):
    monkeypatch.setattr(recommender, "hardware", lambda: {
        "gpu": gpu, "vram_mb": vram_gb * 1024, "ram_mb": ram_gb * 1024,
        "bandwidth_gbs": {"5090": 1792}.get(gpu.split()[-1], 272), "cpu_cores": 8, "wsl": False})
    monkeypatch.setattr(recommender, "_installed_refs", lambda: {})


def test_recommender_ranks_what_fits_this_machine(monkeypatch):
    _machine(monkeypatch, 32, 64, "NVIDIA GeForce RTX 5090")
    picks = recommender.recommend("coding", online=False)["picks"]
    assert all(p["reason"] for p in picks) and len(picks) == 3
    assert all(p["engine"] != "strata" for p in picks), "60 GB plus the system reserve exceeds 64 GB"

    _machine(monkeypatch, 8, 16, "NVIDIA GeForce RTX 4060")
    picks = recommender.recommend("coding", online=False)["picks"]
    refs = [p["variant"]["ref"] for p in picks]
    assert "strata:qwen/IQ3_S" not in refs, "Strata needs 60 GB of RAM"
    assert all(p["estimate"]["vram_mb"] <= 8 * 1024 for p in picks if p["estimate"]["placement"] == "gpu")


def test_recommender_accounts_for_free_memory(monkeypatch):
    from localdeploy.strata import cli

    monkeypatch.setattr(cli, "find_strata", lambda: "strata")
    hw = {"gpu": "RTX 5090", "vram_mb": 32768, "ram_mb": 65536, "vram_available_mb": 20000,
          "ram_available_mb": 30000, "vram_reserve_mb": 1536, "ram_reserve_mb": 6144,
          "unified_memory": False, "bandwidth_gbs": 1792}
    card = next(c for c in curated.entries() if any(v["engine"] == "strata" for v in c["variants"]))
    variant = next(v for v in card["variants"] if v["engine"] == "strata")
    assert recommender._evaluate(card, variant, "coding", hw, {}, exact=False) is None


def _busy_laptop(monkeypatch, vram_free: int = 3000, ram_free: int = 30000):
    """An 8 GB laptop card and 40 GB of RAM, part of both taken by other programs."""
    from localdeploy import machine

    monkeypatch.setattr(recommender, "hardware", lambda: {
        "gpu": "NVIDIA GeForce RTX 3080 Laptop GPU", "vram_mb": 8192, "ram_mb": 40352, "bandwidth_gbs": 384, "cpu_cores": 8,
        "wsl": False, "unified_memory": False, "vram_available_mb": vram_free, "ram_available_mb": ram_free,
        "vram_reserve_mb": 1536, "ram_reserve_mb": 6144, "ollama_installed": True})
    monkeypatch.setattr(recommender, "_installed_refs", lambda: {})
    monkeypatch.setattr(machine, "gpu_processes", lambda at_least_mb=0: [
        {"pid": 11, "name": "python (ComfyUI)", "vram_mb": 4100}, {"pid": 12, "name": "blender", "vram_mb": 900}])
    monkeypatch.setattr(machine, "ram_programs", lambda at_least_mb=512, without=(): [
        {"name": "chrome", "ram_mb": 9000, "pids": [21]}, {"name": "Code", "ram_mb": 1500, "pids": [22]}])


@pytest.mark.parametrize("use_case", list(USE_CASES))
def test_every_use_case_answers_while_other_programs_hold_the_memory(monkeypatch, use_case):
    """With ComfyUI open, coding, vision, long and fast once answered with an empty list on a machine that runs a dozen
    models for each of them."""
    _busy_laptop(monkeypatch, vram_free=2900, ram_free=7600)
    result = recommender.recommend(use_case, online=False)
    assert result["picks"] and result["considered"]
    for pick in result["picks"]:
        if pick["fits_now"]:
            assert pick["freeing"] is None
        else:
            assert pick["freeing"]["held_by"] and "than is free now (" in pick["reason"]


def test_a_pick_that_needs_memory_names_the_programs_that_hold_it(monkeypatch):
    _busy_laptop(monkeypatch, vram_free=1600)
    picks = recommender.recommend("coding", online=False)["picks"]
    blocked = next(p for p in picks if not p["fits_now"] and p["freeing"]["vram_mb"])
    assert blocked["freeing"]["held_by"][0] == {"name": "python (ComfyUI)", "memory": "GPU", "mb": 4100}
    assert "python (ComfyUI) holds 4.0 GB of GPU memory" in blocked["reason"]


def test_a_model_that_fits_now_comes_before_one_that_needs_memory_freed(monkeypatch):
    _busy_laptop(monkeypatch)
    picks = recommender.recommend("chat", online=False, limit=6)["picks"]
    usable = [p for p in picks if (p["measured_tps"] or p["predicted_tps"]) >= recommender.MIN_TPS["chat"]]
    order = [p["fits_now"] for p in usable]
    assert order == sorted(order, reverse=True) and True in order
    assert len({p["model"]["id"] for p in picks}) == len(picks), "a model is listed once"


def test_a_better_model_is_offered_when_closing_a_program_would_make_room(monkeypatch):
    _busy_laptop(monkeypatch)
    result = recommender.recommend("chat", online=False, limit=1)
    better = result["better_if_freed"]
    assert result["picks"][0]["fits_now"] and better and not better["fits_now"]
    assert better["score"] > result["picks"][0]["score"]
    _busy_laptop(monkeypatch, vram_free=8192, ram_free=40352)
    free = recommender.recommend("chat", online=False, limit=1)
    assert free["better_if_freed"] is None and free["picks"][0]["fits_now"]
    _busy_laptop(monkeypatch, vram_free=1600)  # nothing fast enough fits now: the first pick already says what to close
    first = recommender.recommend("coding", online=False, limit=1)
    assert not first["picks"][0]["fits_now"] and first["better_if_freed"] is None


def test_pick_best_says_what_to_close_instead_of_downloading_what_cannot_start(monkeypatch):
    _busy_laptop(monkeypatch, vram_free=600, ram_free=6200)
    with pytest.raises(RuntimeError, match=r"needs .* than is free now \(python \(ComfyUI\) holds"):
        getrun.pick_best(None, "coding")


def test_a_refused_start_names_the_program_that_holds_the_memory(monkeypatch):
    from localdeploy import machine
    from localdeploy.hub import estimator, scheduler

    monkeypatch.setattr(estimator, "estimate", lambda dep, **kwargs: {"basis": "measured", "vram_mb": 6000, "ram_mb": 500})
    monkeypatch.setattr(machine, "gpu_processes", lambda at_least_mb=0: [{"pid": 11, "name": "blender", "vram_mb": 3000}])
    budget = {"vram_total_mb": 8192, "vram_free_mb": 5000, "vram_reserve_mb": 1024, "ram_available_mb": 20000, "ram_reserve_mb": 4096}
    decision = scheduler.plan({"id": "a", "engine": "vllm", "model": "m"}, current=[], machine=budget)
    assert not decision["fits"] and "blender holds 2.9 GB of GPU memory: close it to make room" in decision["reason"]


def test_a_laptop_card_does_not_borrow_the_desktop_cards_measurement(monkeypatch):
    card = {"measured_tps": {"RTX 5090": 186}}
    desktop, laptop, ti = ({"gpu": f"NVIDIA GeForce {name}"} for name in ("RTX 5090", "RTX 5090 Laptop GPU", "RTX 5090 Ti"))
    assert recommender._measured_tps({"ref": "x"}, card, desktop) == (186.0, "reference")
    assert recommender._measured_tps({"ref": "x"}, card, laptop) == (None, None) == recommender._measured_tps({"ref": "x"}, card, ti)


def test_recommender_counts_memory_held_by_models_it_can_unload(monkeypatch):
    from localdeploy.hub import scheduler

    machine = {"vram_free_mb": 12000, "ram_available_mb": 30000}
    monkeypatch.setattr(scheduler, "residents", lambda max_age=0.0: [{"vram_mb": 18000, "ram_mb": 500}])
    vram, ram = recommender._available_with_unloadable(machine, 32768, 65536)
    assert vram == 30000 and ram == 30500, "an idle model LocalDeploy can stop must not hide the best model"
    monkeypatch.setattr(scheduler, "residents", lambda max_age=0.0: [{"vram_mb": 30000, "ram_mb": 0}])
    assert recommender._available_with_unloadable(machine, 32768, 65536)[0] == 32768, "never more than the GPU has"

    def broken(max_age=0.0):
        raise RuntimeError("state unavailable")

    monkeypatch.setattr(scheduler, "residents", broken)
    assert recommender._available_with_unloadable(machine, 32768, 65536) == (12000, 30000)


def test_recommender_accounts_for_disk_and_engine_readiness(monkeypatch):
    monkeypatch.setattr(recommender, "_measured_tps", lambda *args: (None, None))
    hw = {"gpu": "GPU", "vram_mb": 8192, "ram_mb": 32768, "bandwidth_gbs": 400,
          "ollama_installed": False, "ollama_disk_free": 100, "model_disk_free": 10**10}
    card = {"name": "Example", "params_b": 1, "rank": {"chat": 1}}
    variant = {"ref": "example:latest", "engine": "ollama", "size_bytes": 1000}
    assert recommender._evaluate(card, variant, "chat", hw, {}, exact=False) is None
    hw["ollama_disk_free"] = 10**10
    pick = recommender._evaluate(card, variant, "chat", hw, {}, exact=False)
    assert pick and pick["needs_ollama"]
    assert "requires Ollama, which is not installed" in recommender._reason(pick, hw, "chat")


def test_get_and_run_preserves_name_if_start_fails(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from localdeploy.hub import config, scheduler

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: True)
    monkeypatch.setattr(scheduler, "is_running", lambda dep: False)
    monkeypatch.setattr(scheduler, "start", Mock(side_effect=RuntimeError("start failed")))
    config.upsert_deployment("existing", {"engine": "ollama", "model": "old", "kind": "chat"})
    config.set_name("local/chat", "existing")
    with pytest.raises(RuntimeError, match="start failed"):
        getrun.get_and_run(Mock(), "new", "ollama", name="local/chat", check=False)
    assert config.names()["local/chat"] == "existing"


def test_get_and_run_uses_the_context_the_fit_check_assumed(monkeypatch, tmp_path):
    from pathlib import Path
    from unittest.mock import Mock
    from localdeploy.hub import config, gguf, scheduler

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(getrun, "plan", lambda ref, engine, use_case: {
        "download": None, "deployment": {"engine": "llamacpp", "model": ref, "kind": "chat"}})
    monkeypatch.setattr(getrun, "_ensure_llamacpp", lambda job, dep_id: None)
    monkeypatch.setattr(scheduler, "is_running", lambda dep: True)
    trained = {"Qwen3.5-0.8B-Q4_K_M.gguf": 262144, "Small-Q4_K_M.gguf": 8192}
    monkeypatch.setattr(gguf, "read_cached", lambda p: {"context_length": trained[Path(p).name]})
    # Without a context llama.cpp took all 262K and used 3.9 GB of GPU memory where Check fit showed 1.5 GB (at 16K).
    chat = getrun.get_and_run(Mock(), "hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf", "llamacpp", "chat",
                              name="local/chat", check=False)
    assert config.deployments()[chat["deployment"]]["context"] == recommender.CONTEXT["chat"]
    assert chat["names"] == ["local/chat"], "the chosen name is also the use case's name: once"
    small = getrun.get_and_run(Mock(), "hf:x/Small-GGUF/Small-Q4_K_M.gguf", "llamacpp", "coding", check=False)
    assert config.deployments()[small["deployment"]]["context"] == 8192, "never more than the model was trained for"
    config.upsert_deployment(chat["deployment"], {**config.deployments()[chat["deployment"]], "context": 4096})
    getrun.get_and_run(Mock(), "hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf", "llamacpp", "chat", check=False)
    assert config.deployments()[chat["deployment"]]["context"] == 4096, "a context set on the deployment stays"


def test_recommender_rejects_unknown_use_cases():
    with pytest.raises(ValueError):
        recommender.recommend("painting", online=False)


def test_speed_prediction_respects_bandwidth_and_mtp():
    info = {"tensor_bytes": 17 * 10**9, "expert_bytes": 0, "experts": 0, "experts_used": 0, "mtp_layers": 1}
    hw = {"bandwidth_gbs": 1792}
    gpu = {"placement": "gpu", "gpu_layer_share": 1.0}
    plain = recommender.predict_tps(dict(info, mtp_layers=0), gpu, hw, "llamacpp")
    assert 50 < plain < 90  # measured 78-81 tok/s for Qwen3.8 27B on an RTX 5090 without drafting
    assert recommender.predict_tps(info, gpu, hw, "llamacpp") == pytest.approx(plain * recommender.MTP_SPEEDUP, rel=0.01)
    hybrid = recommender.predict_tps(dict(info, mtp_layers=0), {"placement": "partial", "gpu_layer_share": 0.5}, hw, "llamacpp")
    assert hybrid < plain / 3, "layers read from RAM are far slower"
    assert recommender.predict_tps(info, {"placement": "partial", "gpu_layer_share": 0.5}, hw, "llamacpp") == hybrid, \
        "MTP's gain was only measured with the whole model on the GPU"
    cpu = recommender.predict_tps(info, {"placement": "cpu"}, {"bandwidth_gbs": 0}, "llamacpp")
    assert cpu is not None and 1 < cpu < 4, "a 17 GB dense model on the CPU reads RAM at about 60 GB/s"


def test_recommender_on_apple_silicon(monkeypatch):
    from localdeploy.control import hardware as hw_module

    monkeypatch.setattr(hw_module, "detect_hardware", lambda: {
        "gpus": [{"name": "Apple M2 Pro GPU (Metal)", "vram_total_mb": None, "unified_memory": True, "bandwidth_gbs": 200}],
        "system": {"ram_total_mb": 32768, "physical_cores": 10}})
    monkeypatch.setattr(recommender.estimator, "budget", lambda: {
        "vram_free_mb": None, "ram_available_mb": 32768, "vram_reserve_mb": 1536, "ram_reserve_mb": 6144})
    hw = recommender.hardware()
    assert hw["unified_memory"] and hw["bandwidth_gbs"] == 200 and hw["vram_mb"] == int(32768 * recommender.UNIFIED_GPU_SHARE)
    monkeypatch.setattr(recommender, "_installed_refs", lambda: {})
    picks = recommender.recommend("chat", online=False)["picks"]
    assert picks and picks[0]["estimate"]["placement"] == "gpu"
    assert "unified memory" in picks[0]["reason"]
    for p in picks:
        assert p["estimate"]["vram_mb"] + p["estimate"]["ram_mb"] <= 32768 - 6144, "both parts come out of RAM"


def test_recommender_without_a_gpu(monkeypatch):
    monkeypatch.setattr(recommender, "hardware", lambda: {
        "gpu": None, "vram_mb": 0, "ram_mb": 48 * 1024, "bandwidth_gbs": 0, "cpu_cores": 16, "wsl": False})
    monkeypatch.setattr(recommender, "_installed_refs", lambda: {})
    picks = recommender.recommend("chat", online=False)["picks"]
    assert picks, "a machine where nothing is fast enough still gets an answer"
    assert all(p["estimate"]["placement"] == "cpu" and p["predicted_tps"] for p in picks)
    speeds = [p["predicted_tps"] for p in picks]
    assert speeds[0] >= max(speeds) / 2, "the top pick is not a model far slower than the others"
    for p in picks:
        if p["predicted_tps"] < recommender.MIN_TPS["chat"]:
            assert "slower than" in p["reason"]
    fast = recommender.recommend("fast", online=False)["picks"]
    # a 1.3 GB Qwen3.5 2B (llama.cpp) reaches about 33 tok/s on this CPU; the larger fast helpers do not
    for p in fast:
        assert ("slower than" in p["reason"]) == (p["predicted_tps"] < recommender.MIN_TPS["fast"])
    assert fast[0]["predicted_tps"] == max(p["predicted_tps"] for p in fast), "on a CPU, speed decides"


def test_get_and_run_plans_each_source(monkeypatch):
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: tag == "qwen3:8b")
    assert getrun.plan("qwen3:8b", "ollama")["download"] is None
    pulled = getrun.plan("qwen3:14b", "llamacpp")
    assert pulled["download"] == {"kind": "ollama", "ref": "qwen3:14b", "spec": {}}
    assert pulled["deployment"]["model"] == "ollama:qwen3:14b"
    from localdeploy.hub import browse

    monkeypatch.setattr(browse, "repo_files", lambda repo: {"quants": [{"files": [{"path": "m-Q4_K_M.gguf", "size": 1, "sha256": "x"}]}], "projectors": []})
    hf = getrun.plan("hf:org/repo/m-Q4_K_M.gguf", "llamacpp", "embed")
    assert hf["download"]["kind"] == "hf" and hf["deployment"] == {"engine": "llamacpp", "model": "hf:org/repo/m-Q4_K_M.gguf", "kind": "embed"}
    assert getrun.plan("Qwen/Qwen3-0.6B", "vllm")["download"]["kind"] == "hf-repo"
    assert getrun.plan("strata:qwen/IQ3_S", "strata")["strata_entry"]["model"] == "IQ3_S"


def test_download_queue_deduplicates_and_pauses():
    first = downloads.enqueue("ollama", "qwen3:0.6b")
    again = downloads.enqueue("ollama", "qwen3:0.6b")
    assert first["id"] == again["id"] and first["status"] == "queued"
    assert downloads.pause(first["id"])["status"] == "paused"
    assert downloads.resume(first["id"])["status"] == "queued"
    assert downloads.cancel(first["id"])["status"] == "cancelled"
    assert downloads.enqueue("ollama", "qwen3:0.6b")["id"] != first["id"], "a cancelled download can be queued again"


def test_quick_check_samples_one_test_per_category():
    tests = quickcheck._quality_tests()  # noqa: SLF001
    assert len(tests) == 5 and len({t.category for t in tests}) == 5


def test_repo_files_lists_models_not_their_helper_files(monkeypatch):
    from localdeploy.hub import browse

    tree = [
        {"type": "file", "path": "mtp-Qwen3.8-27B-Q4_0.gguf", "size": 1_400_000_000},
        {"type": "file", "path": "mmproj-F16.gguf", "size": 900_000_000},
        {"type": "file", "path": "Qwen3.8-27B-Q4_0.gguf", "size": 16_100_000_000},
    ]

    class Reply:
        def raise_for_status(self):
            return None

        def json(self):
            return tree

    monkeypatch.setattr(browse, "_check_online", lambda: None)
    monkeypatch.setattr(browse.internet.requests, "get", lambda *a, **k: Reply())
    listing = browse.repo_files("unsloth/Qwen3.8-27B-GGUF")
    assert [q["name"] for q in listing["quants"]] == ["Qwen3.8-27B-Q4_0"]  # the MTP head is not a quant to run
    assert [p["path"] for p in listing["projectors"]] == ["mmproj-F16.gguf"]


def test_preferring_speed_picks_the_faster_model_not_the_largest():
    # Both run fully on the GPU; past 60 tok/s every model used to score the same speed, so quality chose the 22.6 GB one.
    big = {"card": {"rank": {"chat": 1}, "params_b": 35}, "placement": {"placement": "gpu"}, "measured_tps": 64.0,
           "predicted_tps": None, "installed": False}
    small = {"card": {"rank": {"chat": 6}, "params_b": 0.6}, "placement": {"placement": "gpu"}, "measured_tps": 343.0,
             "predicted_tps": None, "installed": False}
    score = recommender._score  # noqa: SLF001
    assert score(small, "chat", "speed") > score(big, "chat", "speed")
    assert score(big, "chat", "balanced") > score(small, "chat", "balanced"), "balanced still prefers quality once fast enough"


def test_mtp_speedup_applies_to_dense_models_not_mixtures_of_experts():
    gpu = {"placement": "gpu", "gpu_layer_share": 1.0}
    hw = {"bandwidth_gbs": 1792}
    # Qwen3.6 35B-A3B as its header reads: 21.7 GB, 20 GB of it in 256 experts of which 8 answer each token.
    moe = {"tensor_bytes": 21.7e9, "expert_bytes": 20.0e9, "experts": 256, "experts_used": 8, "mtp_layers": 1}
    with_mtp = recommender.predict_tps(moe, gpu, hw, "llamacpp")
    without = recommender.predict_tps(dict(moe, mtp_layers=0), gpu, hw, "llamacpp")
    assert with_mtp == without and with_mtp < 300, "530 tok/s was predicted with the dense gain; about 230 without it"
    dense = {"tensor_bytes": 16.8e9, "expert_bytes": 0, "experts": 0, "experts_used": 0, "mtp_layers": 1}
    assert recommender.predict_tps(dense, gpu, hw, "llamacpp") > recommender.predict_tps(dict(dense, mtp_layers=0), gpu, hw, "llamacpp")


def test_pick_counts_the_vision_projector_llamacpp_loads_with_a_chat_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALDEPLOY_MODELS_DIR", str(tmp_path))
    folder = tmp_path / "unsloth" / "Qwen3.5-2B-GGUF"
    folder.mkdir(parents=True)
    (folder / "Qwen3.5-2B-Q4_K_M.gguf").write_bytes(b"0")
    ref = "hf:unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf"
    assert recommender._projector_mb(ref, online=False) == 0
    (folder / "mmproj-BF16.gguf").write_bytes(b"0" * (2 * 1048576))
    assert recommender._projector_mb(ref, online=False) == 2 + 256, "as the estimator counts it once on disk"
    assert recommender._projector_mb("hf:unsloth/Other-GGUF/model.gguf", online=False) == 0, "not on disk and offline"
    assert recommender._projector_mb("ollama:qwen3.5:2b", online=False) == 0


def test_get_and_run_keeps_start_anyway_and_the_reasoning_default_on_the_deployment(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from localdeploy.hub import config, gguf, scheduler

    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(getrun, "plan", lambda ref, engine, use_case: {
        "download": None, "deployment": {"engine": "llamacpp", "model": ref, "kind": "chat"}})
    monkeypatch.setattr(getrun, "_ensure_llamacpp", lambda job, dep_id: None)
    monkeypatch.setattr(gguf, "read_cached", lambda p: {"context_length": 262144})
    monkeypatch.setattr(scheduler, "is_running", lambda dep: False)

    def refuse(dep_id, job=None, reason=""):
        if not config.deployments()[dep_id].get("use_reserve"):
            raise scheduler.NoRoom("Not enough memory. RAM: ...", use_reserve=True)

    monkeypatch.setattr(scheduler, "start", refuse)
    ref = "hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf"
    job = Mock()
    with pytest.raises(scheduler.NoRoom):
        getrun.get_and_run(job, ref, "llamacpp", "chat", check=False, reasoning="off")
    job.update.assert_any_call(metrics={"use_reserve": True})
    result = getrun.get_and_run(Mock(), ref, "llamacpp", "chat", check=False, use_reserve=True, reasoning="off")
    dep = config.deployments()[result["deployment"]]
    assert dep["use_reserve"] is True and dep["settings"]["reasoning"] == "off"


def test_search_puts_models_named_like_the_query_first(monkeypatch):
    from localdeploy.hub import catalog

    class Source:
        def __init__(self, cards):
            self.cards = cards

        def search(self, query, limit=30):
            return self.cards

    curated_card = {"name": "Qwen3.8 27B", "key": "qwen3.8-27b", "description": "llama.cpp crafts with MTP"}
    llama = {"name": "llama3.2", "key": "llama3.2"}
    monkeypatch.setattr(catalog, "sources", lambda: {"curated": Source([curated_card]), "ollama": Source([llama])})
    assert [r["name"] for r in catalog.search("llama")["results"]] == ["llama3.2", "Qwen3.8 27B"]

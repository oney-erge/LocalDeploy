"""Sliding-window GGUF estimates using small, synthetic metadata. No model download or runtime needed."""
import pytest

from localdeploy.hub import estimator, gguf


def header(arch="gpt-oss", layers=24, **attention):
    values = {"head_count": 64, "head_count_kv": 8, "key_length": 64, "value_length": 64,
              "sliding_window": 128, **attention}
    meta = {"general.architecture": arch, f"{arch}.block_count": layers,
            **{f"{arch}.attention.{k}": v for k, v in values.items()}}
    return gguf.summarize({"meta": meta, "tensors": []})


def estimate(info, context=32768, engine="llamacpp", kind="chat", **settings):
    return estimator.estimate_remote(info, context, "f16", machine={"vram_total_mb": 24000},
                                     engine=engine, kind=kind, settings=settings)


def test_gpt_oss_alternates_by_default_and_keeps_requested_context():
    result = estimate(header())
    cache = result["kv_cache"]
    assert result["context"] == 32768 and result["kv_type"] == "f16"
    assert cache["source"] == "gpt-oss" and cache["sliding_layers"] == cache["full_layers"] == 12
    # 128 window + 512 physical batch, rounded to 768 cells. Twelve layers keep all 32K.
    assert cache["window_tokens"] == 768 and cache["full_mb"] == 1536
    assert result["kv_mb"] == 786
    assert estimate(header(), context=512)["kv_mb"] == 24


@pytest.mark.parametrize("context, expected", [(8192, 112), (32768, 418), (131072, 1642)])
def test_gpt_oss_q8_cache_display_rounds_to_nearest_mib(context, expected):
    result = estimator.estimate_remote(header(), context, machine={"vram_total_mb": 24000}, engine="llamacpp")
    assert result["kv_type"] == "q8_0" and result["kv_mb"] == expected


def test_explicit_mask_counts_kv_heads_and_distinct_window_dimensions():
    info = header("gemma4", 4, head_count_kv=[8, 4, 0, 2], sliding_window_pattern=[True, False, True, True],
                  key_length_swa=32, value_length_swa=32)
    assert info["kv_elems_per_token"] == 4 * 128 + 10 * 64
    result = estimate(info)
    cache = result["kv_cache"]
    assert cache["source"] == "gguf" and cache["sliding_layers"] == 2 and cache["full_layers"] == 1
    assert result["kv_mb"] == round((4 * 128 * 32768 + 10 * 64 * 768) * 2 / estimator.MB)


@pytest.mark.parametrize("period, sliding", [(0, 6), (1, 0), (2, 3), (3, 4)])
def test_period_overrides_architecture_default(period, sliding):
    result = estimate(header(layers=6, sliding_window_pattern=period))
    assert result["kv_cache"]["sliding_layers"] == sliding


@pytest.mark.parametrize("model", [
    header("gemma3"), header("unknown", sliding_window_pattern=2), header(sliding_window=0),
    header(sliding_window_pattern=[True]), header(sliding_window_pattern=[2] * 24),
    header(sliding_window_pattern="2"), header(sliding_window_pattern=-1), header(kv_lora_rank=512),
])
def test_ambiguous_layout_uses_full_cache(model):
    result = estimate(model)
    assert result["kv_cache"]["source"] == "fallback"
    assert result["kv_mb"] == result["kv_cache"]["full_mb"]


@pytest.mark.parametrize("settings", [
    {"engine": "ollama"}, {"engine": None}, {"flavor": "ik_llama.cpp"}, {"extra_args": ["--swa-full"]},
    {"extra_args": ["-np", "auto"]}, {"extra_args": ["-ub"]}, {"extra_args": ["--override-kv", "private"]},
])
def test_runtime_fallback_is_explicit_and_does_not_leak_arguments(settings):
    result = estimate(header(), **settings)
    assert result["kv_cache"]["mode"] == "full" and result["kv_cache"]["source"] == "fallback"
    assert result["kv_mb"] == 1536 and "private" not in str(result)


def test_physical_batch_and_parallel_streams_follow_launcher():
    info = header()
    separate = estimate(info, parallel=2, batch=1024, ubatch=2048)
    assert separate["kv_cache"]["ubatch"] == 1024
    assert separate["kv_cache"]["window_tokens"] == 2 * 1280
    unified = estimate(info, extra_args=["--kv-unified", "-np", "2", "--ubatch-size=1024"])
    assert unified["kv_cache"]["window_tokens"] == 1280
    # A standalone ubatch in settings does not cause the launcher to send -ub without -b.
    assert estimate(info, ubatch=2048)["kv_cache"]["ubatch"] == 512
    assert estimate(info, kind="embed")["kv_cache"]["ubatch"] == 8192
    assert estimate(info, context=4096, kind="embed")["kv_cache"]["ubatch"] == 4096


def test_replanning_for_less_free_vram_keeps_the_cache_layout(monkeypatch):
    from localdeploy.hub import scheduler
    from localdeploy.hub.engines import get

    info = dict(header(), tensor_bytes=11 * 1024**3)
    dep = {"id": "test-swa", "engine": "llamacpp", "context": 32768, "model": "example.gguf"}
    monkeypatch.setattr(get("llamacpp"), "model_info", lambda dep: info)
    monkeypatch.setattr(estimator, "_measured", lambda dep: None)
    machine = {"vram_total_mb": 16384, "vram_free_mb": 8192, "vram_reserve_mb": 1024,
               "ram_available_mb": 16384, "ram_total_mb": 32768, "ram_reserve_mb": 1024}
    plan = scheduler.plan(dep, current=[], machine=machine)
    assert plan["estimate"]["kv_mb"] == plan["degraded"]["kv_mb"] == 418
    assert plan["degraded"]["placement"] == "partial"


@pytest.mark.parametrize("free_mb, fits, placement", [(16384, True, None), (8192, True, "partial"), (1024, True, "cpu")])
def test_a_model_that_ran_on_the_gpu_can_still_run_beside_other_programs(monkeypatch, free_mb, fits, placement):
    """Its measured size is for a start with enough memory; a busy GPU refused it although the CPU had room."""
    from localdeploy.hub import scheduler
    from localdeploy.hub.engines import get

    dep = {"id": "seen", "engine": "llamacpp", "context": 32768, "model": "example.gguf"}
    monkeypatch.setattr(get("llamacpp"), "model_info", lambda dep: dict(header(), tensor_bytes=11 * 1024**3))
    monkeypatch.setattr(estimator, "_measured", lambda dep: {"basis": "measured", "vram_mb": 12000, "ram_mb": 500})
    machine = {"vram_total_mb": 16384, "vram_free_mb": free_mb, "vram_reserve_mb": 1024,
               "ram_available_mb": 32768, "ram_total_mb": 65536, "ram_reserve_mb": 1024}
    plan = scheduler.plan(dep, current=[], machine=machine)
    assert plan["fits"] is fits and plan["estimate"]["vram_mb"] == 12000, plan["reason"]
    assert (plan.get("degraded") or {}).get("placement") == placement


@pytest.mark.parametrize("free_mb, settings, expected", [
    (1361, {}, "-ngl 0 --device none --fit off"),        # a full GPU: nothing goes there
    (8192, {}, "--fit on --fit-target 1024"),            # part of it fits: the reserve stays free
    (16384, {}, "--fit on"),                             # it fits: llama.cpp's own margin
    (8192, {"gpu_layers": 7}, "-ngl 7 --fit off"),       # its owner chose
])
def test_a_start_places_the_model_as_planned(monkeypatch, tmp_path, free_mb, settings, expected):
    """llama.cpp given a free hand took 1 GB of the last 1.3 GB on a GPU another program was using."""
    from localdeploy.hub import config, scheduler, state
    from localdeploy.hub.engines import EngineError, get, llamacpp

    engine = get("llamacpp")
    dep = {"id": "d", "engine": "llamacpp", "kind": "chat", "context": 32768, "model": "example.gguf", "settings": settings}
    machine = {"vram_total_mb": 16384, "vram_free_mb": free_mb, "vram_reserve_mb": 1024,
               "ram_available_mb": 32768, "ram_total_mb": 65536, "ram_reserve_mb": 1024}
    monkeypatch.setattr(config, "deployments", lambda include_disabled_profiles=False: {"d": dep})
    monkeypatch.setattr(engine, "detect", lambda: {"installed": True})
    monkeypatch.setattr(engine, "model_present", lambda dep: True)
    monkeypatch.setattr(engine, "model_info", lambda dep: dict(header(), tensor_bytes=11 * 1024**3))
    monkeypatch.setattr(engine, "resolve_model", lambda dep: {"model": tmp_path / "example.gguf", "mmproj": None})
    monkeypatch.setattr(estimator, "_measured", lambda dep: None)
    monkeypatch.setattr(estimator, "budget", lambda: dict(machine))
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: tmp_path / "llama-server")
    monkeypatch.setattr(llamacpp, "server_help", lambda exe: "--fit [on|off]\n--fit-target MiB\n--device <dev>\n")
    commands = []

    def launch(dep, port, job=None):
        commands.append(" ".join(engine.command(dep, port)))
        raise EngineError("far enough")

    monkeypatch.setattr(engine, "launch", launch)
    with pytest.raises(EngineError, match="far enough"):
        scheduler.start("d")
    placed = commands[0][commands[0].index("-ctv q8_0") + len("-ctv q8_0 "):]
    assert placed.startswith(expected) and ("--fit-target" in placed) == ("--fit-target" in expected), commands[0]
    assert state.get_run("d") is None and dep["settings"] == settings, "only this start is changed, not the deployment"


def test_fixed_placement_cannot_be_replanned_into_less_vram(monkeypatch):
    from localdeploy.hub import scheduler
    from localdeploy.hub.engines import get

    dep = {"id": "pinned", "engine": "llamacpp", "model": "example.gguf", "context": 32768,
           "settings": {"gpu_layers": 7, "n_cpu_moe": 21}}
    machine = {"vram_total_mb": 16384, "vram_free_mb": 1361, "vram_reserve_mb": 1024,
               "ram_available_mb": 32768, "ram_total_mb": 65536, "ram_reserve_mb": 1024}
    info = dict(header(), tensor_bytes=11 * 1024**3, expert_bytes=8 * 1024**3)
    monkeypatch.setattr(get("llamacpp"), "model_info", lambda dep: info)
    plan = scheduler.plan(dep, current=[], machine=machine)
    assert not plan["fits"] and "VRAM" in plan["reason"] and "degraded" not in plan


def test_standard_header_keeps_existing_cache_size():
    result = estimate(header("llama", sliding_window=0))
    assert result["kv_mb"] == 1536 and result["kv_cache"]["source"] == "default"


def test_remote_cache_precision_uses_runtime_defaults(monkeypatch):
    machine = {"vram_total_mb": 24000}
    monkeypatch.setattr("localdeploy.hub.ollama_settings.effective_kv", lambda: "q4_0")
    assert estimator.estimate_remote(header(), machine=machine, engine="ollama")["kv_type"] == "q4_0"
    assert estimator.estimate_remote(header(), machine=machine, engine="llamacpp", kind="decision")["kv_type"] == "f16"
    assert estimator.estimate_remote(header(), machine=machine, engine="llamacpp", settings={"kv": "bf16"})["kv_type"] == "bf16"


@pytest.mark.parametrize("overrides, expected, precision", [
    ({}, 131072, "q8_0"),
    ({"context": 32768}, 32768, "q8_0"),
    ({"settings": {"default_context": 16384}}, 16384, "q8_0"),
    ({"kind": "decision", "kv": "q8_0"}, 4096, "f16"),
    ({"kind": "embed"}, 8192, "q8_0"),
])
def test_llama_placement_matches_launch_defaults(monkeypatch, overrides, expected, precision):
    from localdeploy.hub.engines import llamacpp

    engine = llamacpp.ENGINE
    dep = {"id": "test-ctx", "engine": "llamacpp", "model": "example.gguf", **overrides}
    info = dict(header(), context_length=131072, tensor_bytes=4 * 1024**3)
    machine = {"vram_total_mb": 16384, "vram_free_mb": 16384}
    monkeypatch.setattr(engine, "model_info", lambda dep: info)
    monkeypatch.setattr(estimator, "_measured", lambda dep: None)
    monkeypatch.setattr(estimator, "budget", lambda: machine)
    result = estimator.estimate(dep, machine=machine)
    assert (result["context"], result["kv_type"]) == (expected, precision)
    if not overrides:
        assert result["kv_mb"] == 1642

    settings = engine._settings(dep)
    context = dep.get("context") or settings.get("default_context")
    original = estimator.place
    calls = []

    def checked_place(info, ctx, kv_type, *args, **kwargs):
        calls.append((ctx, kv_type))
        return original(info, ctx, kv_type, *args, **kwargs)

    monkeypatch.setattr(estimator, "place", checked_place)
    monkeypatch.setattr(llamacpp.sys, "platform", "win32")
    monkeypatch.setattr(llamacpp.system, "gpu_memory", lambda: {"free_mb": 16384})
    engine._explicit_placement(dep, settings, context, lambda _: True)
    engine._auto_load_mode(dep, settings, context)
    assert calls == [(expected, precision)] * 2

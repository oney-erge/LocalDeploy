"""Recommendation and Discover should budget the same cache for the selected runtime."""
import pytest

from localdeploy.hub import estimator, ollama_settings, recommender


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("engine, flash, cache, expected_mib", [
    ("ollama", "0", "q4_0", 512),  # Without flash attention Ollama uses f16.
    ("ollama", "1", "q4_0", 144),
    ("ollama", "1", "q8_0", 272),
    ("llamacpp", "1", "q4_0", 272),  # An Ollama blob can also be run in llama.cpp.
])
def test_recommendation_uses_runtime_kv_type(monkeypatch, exact, engine, flash, cache, expected_mib):
    monkeypatch.setattr(ollama_settings, "current", lambda: {
        "OLLAMA_FLASH_ATTENTION": flash, "OLLAMA_KV_CACHE_TYPE": cache,
    })
    info = {"tensor_bytes": 1024**3, "kv_elems_per_token": 16384, "layers": 16}
    monkeypatch.setattr(recommender, "_header_for", lambda ref: info)
    monkeypatch.setattr(recommender, "_approx_info", lambda *args: info)
    monkeypatch.setattr(recommender, "_projector", lambda *args: None)
    monkeypatch.setattr(recommender, "_measured_tps", lambda *args: (None, None))
    variant = {"ref": "ollama:example:latest", "engine": engine, "size_bytes": info["tensor_bytes"], "context": 16384}
    hw = {"vram_mb": 8192, "ram_mb": 16384, "bandwidth_gbs": 400}
    pick = recommender._evaluate({}, variant, "chat", hw, {}, exact=exact)
    discover = estimator.estimate_remote(info, 16384, machine={"vram_total_mb": 8192}, engine=engine)
    assert pick["placement"]["kv_mb"] == discover["kv_mb"] == expected_mib

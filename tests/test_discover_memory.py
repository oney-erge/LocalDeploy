"""The Discover comparison uses one header and one hardware snapshot."""
from unittest.mock import Mock

import pytest

from localdeploy.control import hub
from localdeploy.hub import catalog

MACHINE = {"vram_total_mb": 8192, "ram_total_mb": 32768, "vram_reserve_mb": 1536, "ram_reserve_mb": 6144}
REF = "hf:example/repo/model.gguf"


@pytest.mark.parametrize("limit,requested,expected", [
    (131072, 32768, [8192, 32768, 131072]),
    (65536, None, [8192, 16384, 32768]),
    (4096, None, [4096]),
    (0, 4096, [4096]),
    (32768, 12288, [8192, 12288, 32768]),
])
def test_compare_supported_contexts(monkeypatch, limit, requested, expected):
    info = {"arch": "llama", "layers": 32, "context_length": limit, "tensor_bytes": 4685 * 1024**2,
            "kv_elems_per_token": 131072, "vocab_size": 128256, "embedding_length": 4096}
    header = Mock(return_value=info)
    budget = Mock(return_value=MACHINE)
    monkeypatch.setattr(hub.recommender, "header_for", header)
    monkeypatch.setattr(hub.estimator, "budget", budget)
    response = hub.discover_estimate(REF, context=requested)
    assert response["success"], response
    header.assert_called_once_with(REF)
    budget.assert_called_once_with()
    rows = response["estimates"]
    assert [row["context"] for row in rows] == expected
    assert response["estimate"] in rows
    assert response["estimate"]["context"] == (requested or min(16384, limit))
    assert all(r["full_gpu_vram_mb"] == r["weights_mb"] + r["kv_mb"] + r["overhead_mb"] for r in rows)
    if limit == 131072:
        assert rows[0]["placement"] == "gpu" and rows[1]["placement"] == "partial"
        assert [r["kv_mb"] for r in rows] == [1088, 4352, 17408]


MB = 1024**2
MOE = {"layers": 4, "tensor_bytes": 8000 * MB, "expert_bytes": 6000 * MB,
       "layer_bytes": [2000 * MB] * 4, "expert_layer_bytes": [n * MB for n in (1300, 1700, 1100, 1900)]}


def test_expert_comparisons_use_both_budgets_and_one_header(monkeypatch):
    header = Mock(return_value=MOE)
    monkeypatch.setattr(hub.recommender, "header_for", header)
    monkeypatch.setattr(hub.estimator, "budget", lambda: MACHINE)
    rows = hub.discover_estimate(REF)["estimate"]["expert_options"]
    header.assert_called_once_with(REF)
    assert [r["cpu_moe_layers"] for r in rows] == [0, 2, 4]
    assert [r["verdict"] for r in rows] == ["wont_fit", "fits", "fits"]
    assert rows[0]["vram_mb"] - rows[2]["vram_mb"] == 6000
    assert "expert_options" not in hub.discover_estimate(REF, engine="ollama")["estimate"]
    assert not hub.estimator.expert_options(MOE, 8192, {"unified_memory": True}, "chat")
    assert not hub.estimator.expert_options(dict(MOE, split_count=2), 8192, MACHINE, "chat")
    small = dict(MACHINE, ram_total_mb=8000)
    assert hub.estimator.expert_options(MOE, 8192, small, "chat")[-1]["verdict"] == "wont_fit"


def test_gpu_suffix_overlaps_cpu_expert_prefix_only_once():
    def estimate(**settings):
        return hub.estimator.estimate_remote(MOE, 8192, engine="llamacpp", machine=MACHINE, settings=settings)

    partial = estimate(gpu_layers=2)
    assert partial == estimate(gpu_layers=2, n_cpu_moe=0)
    assert partial["vram_mb"] == estimate(gpu_layers=2, n_cpu_moe=2)["vram_mb"]
    more = estimate(gpu_layers=2, n_cpu_moe=3)
    assert more["vram_mb"] == partial["vram_mb"] - 1100
    assert more["ram_mb"] == partial["ram_mb"] + 1100
    assert estimate(gpu_layers=2, extra_args=["-ncmoe", "3"]) == more
    assert estimate(gpu_layers=2, extra_args=["--cpu-moe"]) == estimate(gpu_layers=2, n_cpu_moe=4)
    assert estimate(gpu_layers=0, n_cpu_moe=2)["vram_mb"] == 0
    assert estimate(gpu_layers=99)["verdict"] == "wont_fit"
    assert estimate()["cpu_moe_layers"] == 2


def test_bad_context_and_missing_header(monkeypatch):
    header = Mock(return_value=None)
    monkeypatch.setattr(hub.recommender, "header_for", header)
    assert not hub.discover_estimate(REF, context=-1)["success"]
    header.assert_not_called()
    assert "No GGUF header" in hub.discover_estimate(REF)["error"]


def test_refresh_old_header_only_when_online(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "cache_dir", lambda: tmp_path)
    monkeypatch.setattr(catalog, "offline_mode", lambda: False)
    key = "header:" + REF
    old = {"arch": "gpt-oss"}
    new = {**old, "swa": {"window": 128}}
    catalog.cached(key, 3600, lambda: old)
    monkeypatch.setattr(catalog, "offline_mode", lambda: True)
    fetch = Mock(return_value=new)
    assert catalog.cached(key, 3600, fetch, version=2) == old
    fetch.assert_not_called()
    monkeypatch.setattr(catalog, "offline_mode", lambda: False)
    for _ in range(2):
        assert catalog.cached(key, 3600, fetch, version=2) == new
    fetch.assert_called_once_with()

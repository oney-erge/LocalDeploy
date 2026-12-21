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
    monkeypatch.setattr(hub.recommender, "_header_for", header)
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


def test_bad_context_and_missing_header(monkeypatch):
    header = Mock(return_value=None)
    monkeypatch.setattr(hub.recommender, "_header_for", header)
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

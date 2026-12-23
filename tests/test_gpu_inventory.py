from __future__ import annotations

import json

from localdeploy import machine
from localdeploy.machine import inventory as hardware


def _gpu(name: str, vendor: str, backend: str, total: int, free: int) -> dict:
    return hardware._gpu(name, vendor, backend, total, free, source="test")


def test_parse_rocm_smi_inventory() -> None:
    payload = {
        "card0": {
            "Card Series": "AMD Radeon RX 7900 XTX",
            "VRAM Total Memory (B)": 24 * 1024**3,
            "VRAM Total Used Memory (B)": 2 * 1024**3,
            "Driver version": "6.2",
        }
    }
    rows = hardware._parse_amd_json(payload, "rocm-smi")
    assert len(rows) == 1
    assert rows[0]["vendor"] == "AMD"
    assert rows[0]["backend"] == "ROCm"
    assert rows[0]["vram_total_mb"] == 24 * 1024
    assert rows[0]["vram_free_mb"] == 22 * 1024


def test_windows_intel_arc_from_wmi_when_dxgi_lists_nothing(monkeypatch) -> None:
    payload = {
        "Name": "Intel(R) Arc(TM) A770 Graphics",
        "AdapterRAM": 16 * 1024**3,
        "DriverVersion": "32.0.101",
    }
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware.windows, "adapters", lambda: [])
    monkeypatch.setattr(hardware.tools, "find", lambda name: "powershell.exe")
    monkeypatch.setattr(hardware.tools, "output", lambda *args, **kwargs: json.dumps(payload))
    rows = hardware._query_windows_adapters({})
    assert rows[0]["vendor"] == "Intel"
    assert rows[0]["backend"] == "SYCL"
    assert rows[0]["unified_memory"] is False
    assert rows[0]["vram_estimated"] is True


def _windows(monkeypatch, adapters: list, in_use: dict) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware, "_query_nvidia", lambda: [])
    monkeypatch.setattr(hardware, "_query_amd_cli", lambda: [])
    monkeypatch.setattr(hardware.windows, "adapters", lambda: adapters)
    monkeypatch.setattr(hardware.windows, "adapter_memory", lambda: in_use)


def test_a_radeon_card_on_windows_has_its_full_and_its_free_memory(monkeypatch) -> None:
    _windows(monkeypatch, [{"name": "AMD Radeon RX 7900 XTX", "vendor": "AMD", "dedicated_mb": 24510, "driver": "32.0", "luid": "luid_a"}],
             {"luid_a": 3000})
    gpu = hardware.detect_hardware()["gpus"][0]
    assert (gpu["vram_total_mb"], gpu["vram_free_mb"], gpu["vram_estimated"]) == (24510, 21510, False)
    assert hardware.gpu_memory() == {"total_mb": 24510, "used_mb": 3000, "free_mb": 21510}


def test_unknown_free_memory_is_not_passed_off_as_free(monkeypatch) -> None:
    _windows(monkeypatch, [{"name": "AMD Radeon RX 7900 XTX", "vendor": "AMD", "dedicated_mb": 24510, "driver": "32.0", "luid": "luid_a"}], {})
    assert hardware.gpu_memory() is None


def test_integrated_graphics_never_outrank_a_card_with_its_own_memory(monkeypatch) -> None:
    """An Intel laptop with an RTX card: 20 GB of free RAM behind the Intel graphics is not a better GPU than 8 GB."""
    rtx = _gpu("NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA", "CUDA", 8188, 7600)
    for name, vendor in (("Intel(R) Iris(R) Xe Graphics", "Intel"), ("AMD Radeon(TM) Graphics", "AMD")):
        _windows(monkeypatch, [{"name": name, "vendor": vendor, "dedicated_mb": 512, "driver": "1", "luid": "luid_i"}], {})
        monkeypatch.setattr(hardware, "_query_nvidia", lambda: [dict(rtx)])
        monkeypatch.setattr(hardware, "_cpu_and_memory", lambda: {"ram_total_mb": 32000, "ram_available_mb": 20000})
        machine.forget()
        found = hardware.detect_hardware()
        assert found["gpu_summary"]["best_pool_free_mb"] == 7600, name
        assert next(g for g in found["gpus"] if g["name"] == name)["unified_memory"] is True
        assert hardware.gpu_memory()["free_mb"] == 7600
        assert hardware.estimate_gpu_placement(14, found["gpus"])["supported"] is False, "14 GB does not fit an 8 GB card"


def test_a_full_card_has_no_room(monkeypatch) -> None:
    assert hardware.estimate_gpu_placement(1, [_gpu("RTX", "NVIDIA", "CUDA", 8192, 0)])["supported"] is False


def test_same_name_cards_are_preserved_and_compatible_memory_is_summed() -> None:
    rows = [
        _gpu("RTX 4090", "NVIDIA", "CUDA", 24_000, 22_000),
        _gpu("RTX 4090", "NVIDIA", "CUDA", 24_000, 21_000),
    ]
    deduped = hardware._dedupe_gpus(rows)
    summary = hardware.summarize_gpus(deduped)
    assert len(deduped) == 2
    assert summary["best_pool_free_mb"] == 43_000


def test_mixed_vendor_memory_is_not_summed() -> None:
    summary = hardware.summarize_gpus(
        [
            _gpu("NVIDIA", "NVIDIA", "CUDA", 12_000, 10_000),
            _gpu("AMD", "AMD", "ROCm", 16_000, 14_000),
        ]
    )
    assert summary["best_pool_free_mb"] == 14_000
    assert len(summary["compatible_groups"]) == 2


def test_multi_gpu_placement_uses_only_compatible_pool() -> None:
    rows = [
        _gpu("A", "NVIDIA", "CUDA", 8_192, 8_192),
        _gpu("B", "NVIDIA", "CUDA", 8_192, 8_192),
        _gpu("C", "AMD", "ROCm", 8_192, 8_192),
    ]
    placement = hardware.estimate_gpu_placement(12, rows)
    assert placement["mode"] == "multi_gpu_split"
    assert placement["vendor"] == "NVIDIA"
    assert placement["gpu_indexes"] == [0, 1]
    assert sum(item["memory_mb"] for item in placement["allocations"]) == 12 * 1024

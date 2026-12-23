"""The GPUs, CPU and RAM of this machine, and multi-GPU placement estimates.

Best-effort on purpose: NVML, DXGI and sysfs give live numbers, vendor programs
fill the gaps, and every public function degrades to partial data. Nothing here
makes server startup depend on a particular driver stack.
"""
from __future__ import annotations

import json
import os
import platform
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import nvml, tools, windows
from .memory import LIVE_SECONDS, STATIC_SECONDS, remember

_VENDOR_IDS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _bytes_to_mb(value: Any) -> Optional[int]:
    number = _to_int(value)
    return int(number / (1024 * 1024)) if number is not None and number >= 0 else None


def _memory_to_mb(value: Any, key: str = "") -> Optional[int]:
    """Parse bytes, MiB/GiB strings, or numeric values whose key declares units."""
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(gib|gb|mib|mb|bytes?|b)?", text, re.I)
    if not match:
        return None
    amount = float(match.group(1))
    unit = (match.group(2) or "").lower()
    key_lower = key.lower()
    if unit in {"gib", "gb"} or "gib" in key_lower or " gb" in key_lower:
        return int(amount * 1024)
    if unit in {"mib", "mb"} or "mib" in key_lower or " mb" in key_lower:
        return int(amount)
    if unit in {"byte", "bytes", "b"} or "(b)" in key_lower or "bytes" in key_lower:
        return int(amount / (1024 * 1024))
    # Vendor JSON APIs commonly emit raw bytes as large integers.
    return int(amount / (1024 * 1024)) if amount > 16_777_216 else int(amount)


def _windows_cpu_name() -> Optional[str]:
    # platform.processor() on Windows is the raw "AMD64 Family 25 Model 80 Stepping 0,
    # AuthenticAMD" identifier; the registry holds the marketing name.
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
    except (ImportError, OSError):
        return None
    return " ".join(str(value).split()) or None


def _macos_cpu_name() -> Optional[str]:
    exe = tools.find("sysctl")
    output = tools.output([exe, "-n", "machdep.cpu.brand_string"], timeout=5) if exe else None
    return (output or "").strip() or None


def _cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip() or None
    except OSError:
        pass
    system = platform.system()
    named = _windows_cpu_name() if system == "Windows" else _macos_cpu_name() if system == "Darwin" else None
    if named:
        return named
    proc = (platform.processor() or "").strip()
    return proc or (platform.machine() or "").strip() or None


def _cpu_and_memory() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cpu_model": remember("cpu-model", STATIC_SECONDS, _cpu_model),
        "logical_cores": os.cpu_count(),
        "physical_cores": None,
        "ram_total_mb": None,
        "ram_available_mb": None,
        "cpu_percent": None,
        "psutil_available": False,
        "ram_probe_message": "RAM details are unavailable because the system probe failed.",
    }
    try:
        import psutil

        info["psutil_available"] = True
        info["ram_probe_message"] = None
        info["physical_cores"] = remember("physical-cores", STATIC_SECONDS, lambda: psutil.cpu_count(logical=False))
        if info["logical_cores"] is None:
            info["logical_cores"] = psutil.cpu_count(logical=True)
        vm = psutil.virtual_memory()
        info["ram_total_mb"] = int(vm.total / (1024 * 1024))
        info["ram_available_mb"] = int(vm.available / (1024 * 1024))
        # Non-blocking (interval=None): compares against the last call rather than
        # sleeping, so this never adds latency to a hardware probe. The first call
        # in a process's lifetime returns 0.0 - meaningful readings need a second.
        info["cpu_percent"] = psutil.cpu_percent(interval=None)
    except Exception:
        pass
    return info


def _gpu(
    name: Optional[str],
    vendor: str,
    backend: str,
    total: Optional[int],
    free: Optional[int] = None,
    used: Optional[int] = None,
    driver: Optional[str] = None,
    *,
    unified: bool = False,
    source: str,
    estimated: bool = False,
    utilization_pct: Optional[float] = None,
    bandwidth_gbs: Optional[int] = None,
) -> Dict[str, Any]:
    if free is None and total is not None and used is not None:
        free = max(0, total - used)
    if used is None and total is not None and free is not None:
        used = max(0, total - free)
    return {
        "name": name or f"{vendor} GPU",
        "vendor": vendor,
        "backend": backend,
        "vram_total_mb": total,
        "vram_free_mb": free,
        "vram_used_mb": used,
        "driver_version": driver,
        "unified_memory": unified,
        "memory_source": source,
        "vram_estimated": estimated,
        # Compute (SM) utilization, not memory bandwidth - NVIDIA only today.
        # None on sources that can't report it.
        "utilization_pct": utilization_pct,
        # Peak memory bandwidth, which bounds decode speed. None where the driver does not report it.
        "bandwidth_gbs": bandwidth_gbs,
    }


def _query_nvidia() -> List[Dict[str, Any]]:
    return [
        _gpu(gpu["name"], "NVIDIA", "CUDA", gpu["total_mb"], gpu["free_mb"], gpu["used_mb"], gpu["driver"], source=gpu["source"],
             utilization_pct=float(gpu["utilization_pct"]) if gpu["utilization_pct"] is not None else None,
             bandwidth_gbs=gpu.get("bandwidth_gbs"))
        for gpu in nvml.nvidia_gpus()
    ]


def _find_value(item: Dict[str, Any], needles: Iterable[str]) -> Tuple[Optional[Any], str]:
    for key, value in item.items():
        normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
        if any(re.sub(r"[^a-z0-9]", "", needle.lower()) in normalized for needle in needles):
            return value, str(key)
    return None, ""


def _device_dicts(value: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(value, dict):
        keys = " ".join(str(k).lower() for k in value)
        if any(marker in keys for marker in ("vram", "memory total", "asic", "product name", "device name")):
            yield value
        for child in value.values():
            yield from _device_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _device_dicts(child)


def _parse_amd_json(payload: Any, source: str) -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    for item in _device_dicts(payload):
        total, total_key = _find_value(item, ("vram total memory", "total vram", "vram size", "memory total"))
        used, used_key = _find_value(item, ("vram total used", "used vram", "memory used"))
        name, _ = _find_value(item, ("card series", "product name", "device name", "asic name", "market name"))
        driver, _ = _find_value(item, ("driver version",))
        total_mb = _memory_to_mb(total, total_key)
        used_mb = _memory_to_mb(used, used_key)
        if total_mb is None and not name:
            continue
        gpus.append(
            _gpu(str(name) if name else None, "AMD", "ROCm", total_mb, used=used_mb, driver=str(driver) if driver else None, source=source)
        )
    return _dedupe_gpus(gpus)


def _query_amd_cli() -> List[Dict[str, Any]]:
    commands: List[Tuple[str, List[str]]] = []
    rocm = tools.find("rocm-smi")
    amd = tools.find("amd-smi")
    if rocm:
        commands.append(("rocm-smi", [rocm, "--showmeminfo", "vram", "--showproductname", "--showdriverversion", "--json"]))
    if amd:
        commands.append(("amd-smi", [amd, "static", "--asic", "--vram", "--driver", "--json"]))
    for source, command in commands:
        output = remember(f"amd:{source}", LIVE_SECONDS, lambda command=command: tools.output(command))
        if not output:
            continue
        try:
            parsed = _parse_amd_json(json.loads(output), source)
        except (TypeError, ValueError):
            parsed = []
        if parsed:
            return parsed
    return []


def _sysfs_gpu_name(card: Path, vendor: str) -> str:
    try:
        address = card.resolve().name
    except OSError:
        address = ""
    lspci = tools.find("lspci")
    output = remember(f"lspci:{address}", STATIC_SECONDS, lambda: tools.output([lspci, "-s", address])) if lspci and address else None
    if output:
        name = output.strip().split(": ", 1)[-1].strip()
        if name:
            return name
    return f"{vendor} GPU ({card.name})"


def _read_int(path: Path) -> Optional[int]:
    try:
        return int(path.read_text(encoding="ascii").strip(), 0)
    except (OSError, ValueError):
        return None


def _query_linux_sysfs() -> List[Dict[str, Any]]:
    root = Path("/sys/class/drm")
    if platform.system() != "Linux" or not root.is_dir():
        return []
    gpus: List[Dict[str, Any]] = []
    for card in sorted(root.glob("card[0-9]*")):
        device = card / "device"
        vendor_id = (device / "vendor").read_text(encoding="ascii").strip().lower() if (device / "vendor").is_file() else ""
        vendor = _VENDOR_IDS.get(vendor_id)
        if vendor not in {"AMD", "Intel", "NVIDIA"}:
            continue
        total_bytes = None
        used_bytes = None
        for filename in ("mem_info_vram_total", "lmem_total_bytes"):
            total_bytes = _read_int(device / filename)
            if total_bytes is not None:
                break
        for filename in ("mem_info_vram_used", "lmem_used_bytes"):
            used_bytes = _read_int(device / filename)
            if used_bytes is not None:
                break
        backend = {"AMD": "Vulkan", "Intel": "SYCL", "NVIDIA": "CUDA"}[vendor]
        gpus.append(
            _gpu(
                _sysfs_gpu_name(device, vendor),
                vendor,
                backend,
                _bytes_to_mb(total_bytes),
                used=_bytes_to_mb(used_bytes),
                source="linux-sysfs",
            )
        )
    return gpus


def _vendor_from_name(name: str) -> Optional[str]:
    lowered = name.lower()
    if "nvidia" in lowered:
        return "NVIDIA"
    if "amd" in lowered or "radeon" in lowered or "ati " in lowered:
        return "AMD"
    if "intel" in lowered or re.search(r"\barc\s+[ab]\d", lowered):
        return "Intel"
    if "apple" in lowered:
        return "Apple"
    return None


def _looks_integrated(name: str, vendor: str) -> bool:
    lowered = re.sub(r"\((?:r|tm)\)", "", name.lower())
    if vendor == "Intel":
        return not bool(re.search(r"\barc\s+(?:pro\s+)?[ab]\d", lowered))
    if vendor == "AMD":
        return "radeon graphics" in lowered and not bool(re.search(r"\brx\s*\d|\bpro\s+w\d|instinct", lowered))
    return False


def _windows_adapters() -> List[Dict[str, Any]]:
    """The graphics adapters Windows knows: {name, vendor, dedicated_mb, driver, luid}. DXGI first; the older WMI class,
    which needs PowerShell and caps memory at 4 GB, only where DXGI lists nothing."""
    try:
        found = windows.adapters()
    except (OSError, AttributeError, ValueError):
        found = []
    if found:
        return found
    shell = tools.find("powershell") or tools.find("pwsh")
    output = tools.output([shell, "-NoProfile", "-NonInteractive", "-Command",
                           "Get-CimInstance Win32_VideoController | "
                           "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"], timeout=15) if shell else None
    try:
        payload = json.loads(output or "[]")
    except ValueError:
        return []
    return [
        {"name": str(item.get("Name") or "").strip(), "vendor": None, "dedicated_mb": _bytes_to_mb(item.get("AdapterRAM")),
         "driver": str(item.get("DriverVersion") or "") or None, "luid": None}
        for item in (payload if isinstance(payload, list) else [payload]) if isinstance(item, dict)
    ]


def _query_windows_adapters(system: Dict[str, Any]) -> List[Dict[str, Any]]:
    if platform.system() != "Windows":
        return []
    in_use: Optional[Dict[str, int]] = None
    gpus: List[Dict[str, Any]] = []
    for item in remember("windows-adapters", STATIC_SECONDS, _windows_adapters):
        name = item["name"]
        vendor = item["vendor"] or _vendor_from_name(name)
        if not vendor or "microsoft basic" in name.lower() or "remote display" in name.lower():
            continue
        unified = _looks_integrated(name, vendor)
        used = None
        if not unified and vendor != "NVIDIA" and item["luid"]:  # NVML answers for NVIDIA, with the driver's own total
            if in_use is None:
                try:
                    in_use = windows.adapter_memory()
                except (OSError, AttributeError, ValueError):
                    in_use = {}
            used = in_use.get(item["luid"])
        gpu = _gpu(
            name,
            vendor,
            {"NVIDIA": "CUDA", "AMD": "Vulkan", "Intel": "SYCL"}.get(vendor, "Vulkan"),
            None if unified else item["dedicated_mb"],
            used=used,
            driver=item["driver"],
            unified=unified,
            source="windows",
            estimated=not unified and item["dedicated_mb"] is not None and used is None,
        )
        gpu["adapter_id"] = item["luid"]
        if unified:
            gpu["shared_memory_total_mb"] = system.get("ram_total_mb")
            gpu["shared_memory_available_mb"] = system.get("ram_available_mb")
        gpus.append(gpu)
    return gpus


def _query_macos_displays() -> List[Dict[str, Any]]:
    if platform.system() != "Darwin":
        return []
    profiler = tools.find("system_profiler")
    output = remember("macos-displays", STATIC_SECONDS,
                      lambda: tools.output([profiler, "SPDisplaysDataType", "-json"], timeout=20)) if profiler else None
    if not output:
        return []
    try:
        rows = json.loads(output).get("SPDisplaysDataType", [])
    except (AttributeError, ValueError):
        return []
    gpus: List[Dict[str, Any]] = []
    for item in rows:
        name = str(item.get("sppci_model") or item.get("_name") or "").strip()
        vendor = _vendor_from_name(name)
        if not vendor or vendor == "Apple":
            continue
        memory = item.get("spdisplays_vram") or item.get("spdisplays_vram_shared")
        total = _memory_to_mb(memory, "vram")
        gpus.append(_gpu(name, vendor, "Metal", total, source="system-profiler"))
    return gpus


# Published peak figures by chip, most specific first: macOS does not report them. Not measured here.
_APPLE_BANDWIDTH_GBS = {
    "m4 max": 546, "m4 pro": 273, "m4": 120, "m3 ultra": 819, "m3 max": 400, "m3 pro": 150, "m3": 100,
    "m2 ultra": 800, "m2 max": 400, "m2 pro": 200, "m2": 100, "m1 ultra": 800, "m1 max": 400, "m1 pro": 200, "m1": 68,
}


def _detect_apple_gpu(system: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    chip = remember("apple-chip", STATIC_SECONDS, _macos_cpu_name)
    gpu = _gpu(
        f"{chip} GPU (Metal)" if chip else "Apple Silicon GPU (Metal)",
        "Apple",
        "Metal",
        None,
        unified=True,
        source="unified-system-memory",
        bandwidth_gbs=next((figure for key, figure in _APPLE_BANDWIDTH_GBS.items() if key in (chip or "").lower()), 100),
    )
    gpu["shared_memory_total_mb"] = system.get("ram_total_mb")
    gpu["shared_memory_available_mb"] = system.get("ram_available_mb")
    return gpu


def _name_key(gpu: Dict[str, Any]) -> str:
    name = re.sub(r"[^a-z0-9]", "", str(gpu.get("name") or "").lower())
    return f"{gpu.get('vendor')}:{name}"


def _dedupe_gpus(gpus: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for candidate in gpus:
        # Two same-name records from the same probe are two physical cards.
        # A same-name record from another probe is duplicate telemetry for one
        # of those cards and should only fill missing fields.
        match = next(
            (
                item
                for item in out
                if _name_key(item) == _name_key(candidate)
                and item.get("memory_source") != candidate.get("memory_source")
            ),
            None,
        )
        if match is None:
            out.append(candidate)
            continue
        # Prefer live vendor telemetry, but fill any fields it omitted.
        for key, value in candidate.items():
            if match.get(key) is None and value is not None:
                match[key] = value
    return out


def _available_mb(gpu: Dict[str, Any]) -> Optional[int]:
    """Memory a model could use on this GPU now: free if known (0 is known), else total, else its share of RAM."""
    for key in ("vram_free_mb", "vram_total_mb", "shared_memory_available_mb", "shared_memory_total_mb"):
        if gpu.get(key) is not None:
            return int(gpu[key])
    return None


def summarize_gpus(gpus: List[Dict[str, Any]]) -> Dict[str, Any]:
    """GPUs grouped into pools a model can be split over. The first pool is the one models run on: GPUs with memory of
    their own come before an integrated GPU that borrows RAM, however much RAM is free. Ranked by free memory alone, a
    laptop's Intel graphics with 20 GB of free RAM beat its 8 GB RTX card, and a 14 GB model "fit on one GPU"."""
    groups: Dict[str, Dict[str, Any]] = {}
    for index, gpu in enumerate(gpus):
        shared = bool(gpu.get("unified_memory"))
        key = f"{gpu.get('vendor')}:{gpu.get('backend')}" + (":shared" if shared else "")
        group = groups.setdefault(
            key,
            {
                "key": key,
                "vendor": gpu.get("vendor"),
                "backend": gpu.get("backend"),
                "gpu_indexes": [],
                "gpu_count": 0,
                "shared_memory": shared,
                "vram_total_mb": 0,
                "vram_free_mb": 0,
                "memory_known": True,
            },
        )
        group["gpu_indexes"].append(index)
        group["gpu_count"] += 1
        total = gpu.get("vram_total_mb")
        free = gpu.get("vram_free_mb")
        if gpu.get("unified_memory"):
            total = gpu.get("shared_memory_total_mb")
            free = gpu.get("shared_memory_available_mb")
        if total is None:
            group["memory_known"] = False
        else:
            group["vram_total_mb"] += int(total)
        if free is None:
            if total is None:
                group["memory_known"] = False
            else:
                group["vram_free_mb"] += int(total)
        else:
            group["vram_free_mb"] += int(free)
    compatible = sorted(
        groups.values(),
        key=lambda item: (not item["shared_memory"], item["vram_free_mb"], item["vram_total_mb"]),
        reverse=True,
    )
    best = compatible[0] if compatible else None
    return {
        "gpu_count": len(gpus),
        "multi_gpu": len(gpus) > 1,
        "compatible_groups": compatible,
        "best_pool_key": best.get("key") if best else None,
        "best_pool_total_mb": best.get("vram_total_mb") if best and best.get("memory_known") else None,
        "best_pool_free_mb": best.get("vram_free_mb") if best and best.get("memory_known") else None,
        "single_gpu_max_total_mb": max((g.get("vram_total_mb") or 0 for g in gpus), default=0) or None,
        "single_gpu_max_free_mb": max((g.get("vram_free_mb") or g.get("vram_total_mb") or 0 for g in gpus), default=0) or None,
    }


def estimate_gpu_placement(required_gb: float, gpus: List[Dict[str, Any]]) -> Dict[str, Any]:
    required_mb = max(0, int(required_gb * 1024))
    discrete = any(not gpu.get("unified_memory") for gpu in gpus)
    candidates = [(index, gpu, available) for index, gpu in enumerate(gpus)
                  if (available := _available_mb(gpu)) is not None and not (discrete and gpu.get("unified_memory"))]
    candidates.sort(key=lambda item: item[2], reverse=True)
    for index, gpu, available in candidates:
        if int(available) >= required_mb:
            return {
                "mode": "single_gpu",
                "supported": True,
                "required_mb": required_mb,
                "available_mb": int(available),
                "gpu_indexes": [index],
                "allocations": [{"gpu_index": index, "name": gpu.get("name"), "memory_mb": required_mb}],
                "utilization_pct": round(required_mb / max(1, int(available)) * 100, 1),
                "note": "The model fits on one GPU; no tensor split is required.",
            }

    summary = summarize_gpus(gpus)
    for group in summary["compatible_groups"]:
        if not group.get("memory_known") or group.get("gpu_count", 0) < 2:
            continue
        available = int(group.get("vram_free_mb") or 0)
        if available < required_mb:
            continue
        remaining = required_mb
        allocations = []
        for index in group["gpu_indexes"]:
            gpu = gpus[index]
            capacity = _available_mb(gpu) or 0
            assigned = min(capacity, remaining)
            if assigned:
                allocations.append({"gpu_index": index, "name": gpu.get("name"), "memory_mb": assigned})
                remaining -= assigned
            if remaining <= 0:
                break
        return {
            "mode": "multi_gpu_split",
            "supported": True,
            "required_mb": required_mb,
            "available_mb": available,
            "gpu_indexes": list(group["gpu_indexes"]),
            "allocations": allocations,
            "utilization_pct": round(required_mb / max(1, available) * 100, 1),
            "backend": group.get("backend"),
            "vendor": group.get("vendor"),
            "note": (
                "The estimate requires a split across compatible GPUs. Ollama may distribute layers "
                "automatically; verify the actual placement after loading because interconnect and model "
                "architecture affect whether the split is practical."
            ),
        }

    best_pool = summary.get("best_pool_free_mb")
    return {
        "mode": "cpu_offload",
        "supported": False,
        "required_mb": required_mb,
        "available_mb": best_pool,
        "gpu_indexes": [],
        "allocations": [],
        "utilization_pct": round(required_mb / best_pool * 100, 1) if best_pool else None,
        "note": "No compatible GPU pool has enough memory; partial or full CPU offload is required.",
    }


def detect_hardware() -> Dict[str, Any]:
    """Detect all GPUs plus CPU/RAM. Always returns a well-formed response."""
    system = _cpu_and_memory()
    gpus: List[Dict[str, Any]] = []
    gpus.extend(_query_nvidia() or [])
    gpus.extend(_query_amd_cli() or [])
    gpus.extend(_query_linux_sysfs() or [])
    gpus.extend(_query_windows_adapters(system) or [])
    gpus.extend(_query_macos_displays() or [])
    apple = _detect_apple_gpu(system)
    if apple:
        gpus.append(apple)
    gpus = _dedupe_gpus(gpus)
    # The GPUs models run on come first, so "the GPU" is gpus[0] for every reader.
    gpus = [gpu for pool in summarize_gpus(gpus)["compatible_groups"]
            for gpu in sorted((gpus[index] for index in pool["gpu_indexes"]), key=lambda gpu: -(_available_mb(gpu) or 0))]
    summary = summarize_gpus(gpus)

    if not gpus:
        message = "No supported GPU telemetry was detected. CPU-only inference remains available."
    elif summary["multi_gpu"]:
        message = (
            f"Detected {summary['gpu_count']} GPUs. Fit checks use the largest compatible VRAM pool; "
            "mixed vendors/backends are not added together."
        )
    elif gpus[0].get("unified_memory"):
        message = "Unified memory GPU detected; fit checks use the shared available system-memory pool."
    else:
        message = None
    return {
        "success": True,
        "gpu_available": bool(gpus),
        "gpus": gpus,
        "gpu_summary": summary,
        "system": system,
        "message": message,
    }


def ram_memory() -> Optional[Dict[str, int]]:
    """Total and available RAM in MB."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return {"total_mb": int(memory.total / 1048576), "available_mb": int(memory.available / 1048576)}
    except Exception:  # noqa: BLE001 - psutil cannot read this system
        return None


def gpu_memory() -> Optional[Dict[str, int]]:
    """Total, used and free memory of the GPUs models run on, in MB: admission, fit checks and the monitor use this one
    figure. None without a GPU that has memory of its own, or when the system cannot
    say how much of it is free."""
    found = detect_hardware()
    pools = found["gpu_summary"]["compatible_groups"]
    if not pools or pools[0]["shared_memory"]:
        return None
    pool = [found["gpus"][index] for index in pools[0]["gpu_indexes"]]
    if any(gpu.get("vram_total_mb") is None or gpu.get("vram_free_mb") is None for gpu in pool):
        return None
    total, free = (sum(int(gpu[key]) for gpu in pool) for key in ("vram_total_mb", "vram_free_mb"))
    return {"total_mb": total, "used_mb": sum(int(gpu.get("vram_used_mb") or 0) for gpu in pool), "free_mb": free}

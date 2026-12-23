"""NVIDIA GPUs through NVML, the library nvidia-smi itself uses: a reading takes 0.04 ms and starts no process.
Where the library cannot be loaded, nvidia-smi answers instead, at most once every few seconds."""
from __future__ import annotations

import ctypes
import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional

from . import tools
from .memory import LIVE_SECONDS, STATIC_SECONDS, remember

_MB = 1048576
_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF
_MEMORY_CLOCK = 2
_lock = threading.Lock()
_library: Any = None


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _MemoryV2(ctypes.Structure):
    """Reports the driver's own reserve apart from ``used``, as nvidia-smi does."""
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Process(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gpu_instance", ctypes.c_uint),
                ("compute_instance", ctypes.c_uint)]


class Unavailable(RuntimeError):
    pass


def _candidates() -> List[str]:
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        return [os.path.join(root, "System32", "nvml.dll"), "nvml.dll"]
    if sys.platform.startswith("linux"):
        return ["libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1"]
    return []


def _load() -> Any:
    global _library
    with _lock:
        if _library is None:
            for name in _candidates():
                try:
                    library = ctypes.CDLL(name)
                    if library.nvmlInit_v2() == 0:
                        _library = library
                        break
                except (OSError, AttributeError):
                    continue
        if _library is None:
            raise Unavailable("NVML is not available")
        return _library


def _reset() -> None:
    """Start again on the next call: after a driver update NVML answers only errors until it is initialised again."""
    global _library
    with _lock:
        _library = None


def _check(code: int) -> None:
    if code != 0:
        raise Unavailable(f"NVML error {code}")


def _number(function: Any, handle: Any, *before: Any) -> Optional[int]:
    value = ctypes.c_uint()
    return int(value.value) if function(handle, *before, ctypes.byref(value)) == 0 else None


def _handles(nvml: Any) -> List[Any]:
    count = ctypes.c_uint()
    _check(nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)))
    out = []
    for index in range(count.value):
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == 0:
            out.append(handle)
    return out


def _memory(nvml: Any, handle: Any) -> Any:
    try:
        reading = _MemoryV2()
        reading.version = ctypes.sizeof(_MemoryV2) | (2 << 24)
        if nvml.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(reading)) == 0:
            return reading
    except AttributeError:  # a driver older than 510
        pass
    older = _Memory()
    _check(nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(older)))
    return older


def _bandwidth_gbs(nvml: Any, handle: Any) -> Optional[int]:
    """Peak memory bandwidth from the card's own bus width and memory clock (two transfers per clock, as GDDR and HBM
    report it): 1,008 for an RTX 4090, 384 for a laptop RTX 3080 that a table of names would count as a desktop card."""
    try:
        bits, mhz = _number(nvml.nvmlDeviceGetMemoryBusWidth, handle), _number(nvml.nvmlDeviceGetMaxClockInfo, handle, _MEMORY_CLOCK)
    except AttributeError:  # an older driver
        return None
    return round(bits / 8 * mhz * 2 / 1000) if bits and mhz else None


def _read_nvml() -> List[Dict[str, Any]]:
    nvml = _load()
    driver = ctypes.create_string_buffer(96)
    nvml.nvmlSystemGetDriverVersion(driver, 96)
    gpus = []
    for handle in _handles(nvml):
        name = ctypes.create_string_buffer(128)
        _check(nvml.nvmlDeviceGetName(handle, name, 128))
        memory = _memory(nvml, handle)
        load = _Utilization()
        busy = int(load.gpu) if nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(load)) == 0 else None
        power = _number(nvml.nvmlDeviceGetPowerUsage, handle)
        limit = _number(nvml.nvmlDeviceGetEnforcedPowerLimit, handle)
        gpus.append({
            "name": name.value.decode("utf-8", "replace"), "driver": driver.value.decode("utf-8", "replace") or None,
            "total_mb": int(memory.total // _MB), "used_mb": int(memory.used // _MB), "free_mb": int(memory.free // _MB),
            "utilization_pct": busy, "temp_c": _number(nvml.nvmlDeviceGetTemperature, handle, 0),
            "power_w": round(power / 1000, 1) if power is not None else None,
            "power_limit_w": round(limit / 1000, 1) if limit is not None else None,
            "bandwidth_gbs": _bandwidth_gbs(nvml, handle), "source": "nvml",
        })
    return gpus


_SMI_FIELDS = "name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit"


def _parse_smi(text: str) -> List[Dict[str, Any]]:
    def number(value: str) -> Optional[float]:
        try:
            return float(value)
        except ValueError:
            return None

    gpus = []
    for line in text.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 9 or number(parts[2]) is None:
            continue
        total, used, free, busy = (int(v) if v is not None else None for v in map(number, parts[2:6]))
        gpus.append({"name": parts[0], "driver": parts[1], "total_mb": total, "used_mb": used, "free_mb": free,
                     "utilization_pct": busy, "temp_c": number(parts[6]), "power_w": number(parts[7]),
                     "power_limit_w": number(parts[8]), "bandwidth_gbs": None, "source": "nvidia-smi"})
    return gpus


def _read_smi() -> List[Dict[str, Any]]:
    exe = tools.find("nvidia-smi")
    text = tools.output([exe, f"--query-gpu={_SMI_FIELDS}", "--format=csv,noheader,nounits"]) if exe else None
    return _parse_smi(text or "")


def nvidia_gpus() -> List[Dict[str, Any]]:
    """Every NVIDIA GPU with its live memory, load, temperature and power; empty without one."""
    try:
        return _read_nvml()
    except Unavailable:
        _reset()
    except (OSError, AttributeError, ValueError):
        _reset()
    return [dict(gpu) for gpu in remember("nvidia-smi", LIVE_SECONDS, _read_smi)]


def cuda_major() -> Optional[int]:
    """The newest CUDA version the driver supports, which decides the llama.cpp build."""
    def read() -> Optional[int]:
        try:
            version = ctypes.c_int()
            _check(_load().nvmlSystemGetCudaDriverVersion_v2(ctypes.byref(version)))
            return version.value // 1000
        except (Unavailable, OSError, AttributeError):
            exe = tools.find("nvidia-smi")
            match = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.\d+", (tools.output([exe]) if exe else None) or "")
            return int(match.group(1)) if match else None

    return remember("cuda-major", STATIC_SECONDS, read)


def processes() -> Dict[int, Dict[str, Any]]:
    """{pid: {"vram_mb": MB or None, "compute": bool}} for every process on an NVIDIA GPU. Windows hides the memory per
    process here (None); see windows.process_memory. Empty when NVML is not available."""
    found: Dict[int, Dict[str, Any]] = {}
    try:
        nvml = _load()
        for handle in _handles(nvml):
            for kind in ("Graphics", "Compute"):
                function = getattr(nvml, f"nvmlDeviceGet{kind}RunningProcesses_v3", None)
                if function is None:
                    continue
                count = ctypes.c_uint(0)
                function(handle, ctypes.byref(count), None)
                count = ctypes.c_uint(count.value + 16)  # a process may start between the two calls
                rows = (_Process * count.value)()
                if function(handle, ctypes.byref(count), rows) != 0:
                    continue
                for row in rows[:count.value]:
                    known = found.setdefault(int(row.pid), {"vram_mb": None, "compute": False, "graphics": False})
                    known["compute" if kind == "Compute" else "graphics"] = True
                    if row.used != _NOT_AVAILABLE:
                        known["vram_mb"] = max(known["vram_mb"] or 0, int(row.used // _MB))
    except (Unavailable, OSError, AttributeError):
        return found
    return found

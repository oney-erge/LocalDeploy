"""Windows' own graphics facts: adapters from DXGI, and the memory each adapter and each process uses from the
performance counters Task Manager reads. Neither starts a process. DXGI also reports the full memory of cards above
4 GB, which the older Win32_VideoController figure caps."""
from __future__ import annotations

import ctypes
import re
import struct
import sys
import threading
from typing import Any, Dict, List, Tuple

_MB = 1048576
_VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel"}
_SOFTWARE_ADAPTER = 2
_PDH_FMT_LARGE = 0x400
_pdh_lock = threading.Lock()


class _Guid(ctypes.Structure):
    _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort), ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]


class _Luid(ctypes.Structure):
    _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_long)]


class _AdapterDescription(ctypes.Structure):
    _fields_ = [("description", ctypes.c_wchar * 128), ("vendor", ctypes.c_uint), ("device", ctypes.c_uint),
                ("subsystem", ctypes.c_uint), ("revision", ctypes.c_uint), ("dedicated_video", ctypes.c_size_t),
                ("dedicated_system", ctypes.c_size_t), ("shared_system", ctypes.c_size_t), ("luid", _Luid),
                ("flags", ctypes.c_uint)]


_IID_FACTORY1 = _Guid(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
_IID_DEVICE = _Guid(0x54EC77FA, 0x1377, 0x44E6, (ctypes.c_ubyte * 8)(0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C))


def _call(obj: Any, index: int, types: Tuple[Any, ...], *args: Any) -> int:
    """Call one method of a COM object by its place in the interface."""
    table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(table[index])(obj, *args)


def process_ram() -> List[Tuple[int, str, int]]:
    """(pid, program, RAM in MB) for every process, in one call of about 10 ms. Opening each process for the same
    figure took 5 s with 460 of them, most of it on those Windows protects."""
    if sys.platform != "win32":
        return []
    query = ctypes.WinDLL("ntdll").NtQuerySystemInformation
    room = 1 << 20
    while True:
        buffer, needed = ctypes.create_string_buffer(room), ctypes.c_ulong()
        status = query(5, buffer, room, ctypes.byref(needed)) & 0xFFFFFFFF
        if status != 0xC0000004:  # the buffer was large enough
            break
        room = needed.value + 65536
    if status != 0:
        return []
    raw, base, at, rows = buffer.raw, ctypes.addressof(buffer), 0, []
    while True:  # SYSTEM_PROCESS_INFORMATION, 64-bit: each entry says where the next one starts
        following, = struct.unpack_from("<I", raw, at)
        length, = struct.unpack_from("<H", raw, at + 56)
        text, pid, working_set = (struct.unpack_from("<Q", raw, at + offset)[0] for offset in (64, 80, 144))
        if length:
            rows.append((pid, raw[text - base:text - base + length].decode("utf-16-le", "replace"), working_set // _MB))
        if not following:
            return rows
        at += following


def adapters() -> List[Dict[str, Any]]:
    """Every physical graphics adapter: name, vendor, dedicated memory, driver and the id the counters use."""
    if sys.platform != "win32":
        return []
    factory = ctypes.c_void_p()
    if ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(_IID_FACTORY1), ctypes.byref(factory)) != 0:
        return []
    found, index = [], 0
    try:
        while True:
            adapter = ctypes.c_void_p()
            if _call(factory, 12, (ctypes.c_uint, ctypes.c_void_p), index, ctypes.byref(adapter)) != 0:
                break
            index += 1
            try:
                about = _AdapterDescription()
                if _call(adapter, 10, (ctypes.c_void_p,), ctypes.byref(about)) != 0 or about.flags & _SOFTWARE_ADAPTER:
                    continue
                version = ctypes.c_longlong()
                known = _call(adapter, 9, (ctypes.c_void_p, ctypes.c_void_p), ctypes.byref(_IID_DEVICE), ctypes.byref(version)) == 0
                driver = ".".join(str((version.value >> shift) & 0xFFFF) for shift in (48, 32, 16, 0)) if known else None
                found.append({"name": about.description.strip(), "vendor": _VENDORS.get(about.vendor), "driver": driver,
                              "dedicated_mb": int(about.dedicated_video // _MB),
                              "luid": f"luid_0x{about.luid.high & 0xFFFFFFFF:08X}_0x{about.luid.low:08X}".lower()})
            finally:
                _call(adapter, 2, ())
    finally:
        _call(factory, 2, ())
    return found


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("large", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


def _counter(path: str) -> Dict[str, int]:
    """{instance: bytes} of one performance counter, by its English name whatever the system's language."""
    if sys.platform != "win32":
        return {}
    pdh = ctypes.WinDLL("pdh")
    query, counter = ctypes.c_void_p(), ctypes.c_void_p()
    with _pdh_lock:
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
            return {}
        try:
            if pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(counter)) != 0 or pdh.PdhCollectQueryData(query) != 0:
                return {}
            size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
            pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
            if not size.value:
                return {}
            buffer = ctypes.create_string_buffer(size.value)
            if pdh.PdhGetFormattedCounterArrayW(counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer) != 0:
                return {}
            items = ctypes.cast(buffer, ctypes.POINTER(_Item))
            out: Dict[str, int] = {}
            for i in range(count.value):
                name = str(items[i].name).lower()
                out[name] = out.get(name, 0) + int(items[i].value.large)
            return out
        finally:
            pdh.PdhCloseQuery(query)


def adapter_memory() -> Dict[str, int]:
    """{adapter id: MB of its own memory in use}."""
    out: Dict[str, int] = {}
    for name, size in _counter(r"\GPU Adapter Memory(*)\Dedicated Usage").items():
        match = re.match(r"(luid_0x[0-9a-f]+_0x[0-9a-f]+)", name)
        if match:
            out[match.group(1)] = out.get(match.group(1), 0) + size
    return {luid: size // _MB for luid, size in out.items()}


def process_memory() -> Dict[int, Dict[str, int]]:
    """{pid: {adapter id: MB of that adapter's own memory it holds}}, for every process."""
    out: Dict[int, Dict[str, int]] = {}
    for name, size in _counter(r"\GPU Process Memory(*)\Dedicated Usage").items():
        match = re.match(r"pid_(\d+)_(luid_0x[0-9a-f]+_0x[0-9a-f]+)", name)
        if match and size > 0:
            held = out.setdefault(int(match.group(1)), {})
            held[match.group(2)] = held.get(match.group(2), 0) + size
    return {pid: {luid: size // _MB for luid, size in held.items()} for pid, held in out.items()}

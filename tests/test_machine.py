"""The machine package: one owner of hardware and local-port facts, live where that is cheap."""
from __future__ import annotations

import re
import socket
import threading
import time
from pathlib import Path

import pytest
import requests

from localdeploy import machine
from localdeploy.machine import loopback, memory, nvml, processes, windows

ROOT = Path(__file__).resolve().parent.parent


def test_only_the_machine_package_probes_the_machine():
    """Six modules once started nvidia-smi themselves: every page paid for its own probe, and they could disagree.
    Read machine facts from localdeploy.machine; add a new source there."""
    probes = re.compile(r"""["'](?:nvidia-smi|rocm-smi|amd-smi|lspci|system_profiler)["']|Win32_VideoController|nvmlInit|Get-Counter"""
                        r"""|virtual_memory\(|create_connection\(|connect_ex\(""")
    offenders = [
        f"{path.relative_to(ROOT).as_posix()}:{number}"
        for path in sorted((ROOT / "localdeploy").rglob("*.py")) if path.parent.name != "machine"
        for number, line in enumerate(path.read_text("utf-8").splitlines(), 1) if probes.search(line)
    ]
    assert offenders == []


def test_a_closed_local_port_answers_at_once(closed_port):
    started = time.perf_counter()
    assert machine.accepts(closed_port) is False
    assert time.perf_counter() - started < 0.25, "Windows used to take 2 s, or the whole timeout"
    with pytest.raises(requests.ConnectionError):
        loopback.get(f"http://127.0.0.1:{closed_port}/api/ps")


def test_an_open_local_port_is_found_by_name_and_address():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert machine.accepts(port)
        assert loopback.url_listens(f"http://localhost:{port}/v1")


def test_a_busy_program_is_not_taken_for_a_stopped_one():
    """With its queue full Windows refuses a connection exactly like a closed port. Of 32 requests at once to a server
    that lets 5 wait, 26 were answered with "Nothing listens"."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        waiting = []
        try:
            for _ in range(8):  # nobody takes them
                waiting.append(socket.socket())
                waiting[-1].setblocking(False)
                waiting[-1].connect_ex(("127.0.0.1", port))
            time.sleep(0.05)
            assert not machine.accepts(port, timeout=0.2)
            assert loopback.url_listens(f"http://127.0.0.1:{port}/v1")
        finally:
            for sock in waiting:
                sock.close()


def test_callers_that_arrive_together_share_one_slow_read():
    reads, gate = [], threading.Barrier(6)

    def slow():
        reads.append(1)
        time.sleep(0.05)
        return "value"

    def ask():
        gate.wait()
        assert machine.remember("test-key", 60, slow) == "value"

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(reads) == 1


def test_a_remembered_reading_expires_and_a_failure_is_not_remembered(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(memory.time, "monotonic", lambda: clock[0])
    values = iter([1, 2])
    assert machine.remember("k", 3, lambda: next(values)) == 1
    clock[0] = 102.0
    assert machine.remember("k", 3, lambda: next(values)) == 1
    clock[0] = 103.5
    assert machine.remember("k", 3, lambda: next(values)) == 2

    def broken():
        raise OSError("probe failed")

    with pytest.raises(OSError):
        machine.remember("other", 3, broken)
    assert machine.remember("other", 3, lambda: "works now") == "works now"


SMI = "NVIDIA GeForce RTX 4090, 580.1, 24564, 2000, 22100, 7, 41, 32.10, 450.00\n"


def test_nvidia_smi_answers_when_nvml_cannot_be_loaded(monkeypatch):
    def unavailable():
        raise nvml.Unavailable("no library")

    calls = []
    monkeypatch.setattr(nvml, "_load", unavailable)
    monkeypatch.setattr(nvml.tools, "find", lambda name: "nvidia-smi")
    monkeypatch.setattr(nvml.tools, "output", lambda command, timeout=10: calls.append(command) or SMI)
    gpu = machine.nvidia_gpus()[0]
    assert (gpu["name"], gpu["total_mb"], gpu["free_mb"], gpu["utilization_pct"], gpu["source"]) == (
        "NVIDIA GeForce RTX 4090", 24564, 22100, 7, "nvidia-smi")
    machine.nvidia_gpus()
    assert len(calls) == 1, "a program is started at most once every few seconds"


def test_nvidia_smi_fields_a_card_does_not_report_are_unknown():
    gpu = nvml._parse_smi("Tesla M10, 580.1, 8192, 10, 8000, [N/A], 40, [N/A], [N/A]\n")[0]
    assert gpu["utilization_pct"] is None and gpu["power_w"] is None and gpu["free_mb"] == 8000


def test_process_memory_comes_from_windows_counters(monkeypatch):
    monkeypatch.setattr(windows, "_counter", lambda path: {
        "pid_77_luid_0x00000000_0x0000a1_phys_0": 2015363072, "pid_77_luid_0x00000000_0x0000b2_phys_0": 1048576,
        "pid_8_luid_0x00000000_0x0000a1_phys_0": 0, "not a process": 5})
    monkeypatch.setattr(processes.sys, "platform", "win32")
    assert machine.process_gpu_mb(77) == 1923, "every adapter the process uses"
    assert machine.process_gpu_mb(8) is None and machine.process_gpu_mb(None) is None


def test_process_memory_comes_from_nvml_elsewhere(monkeypatch):
    monkeypatch.setattr(nvml, "processes", lambda: {4242: {"vram_mb": 1520, "compute": True, "graphics": False}})
    monkeypatch.setattr(processes.sys, "platform", "linux")
    assert machine.process_gpu_mb(4242) == 1520 and machine.process_gpu_mb(5) is None


def test_a_script_is_named_after_its_folder(monkeypatch):
    import psutil

    class Process:
        def __init__(self, pid):
            self.pid = pid

        def name(self):
            return {1: "python.exe", 2: "blender.exe"}[self.pid]

        def cwd(self):
            return str(Path("apps") / "ComfyUI")

    monkeypatch.setattr(psutil, "Process", Process)
    assert processes.program_name(1) == "python (ComfyUI)"
    assert processes.program_name(2) == "blender"
    assert processes.program_name(3) == "process 3"


def test_the_programs_holding_ram_are_grouped_by_name(monkeypatch):
    monkeypatch.setattr(processes, "_ram_by_pid", lambda: [
        (1, "chrome.exe", 700), (2, "chrome.exe", 500), (3, "MsMpEng.exe", 1100), (4, "note.exe", 40), (5, "llama-server.exe", 8000)])
    monkeypatch.setattr(processes, "_part_of_the_system", lambda pid: pid == 3)
    rows = processes.ram_programs(512, without={5})
    assert [(row["name"], row["ram_mb"]) for row in rows] == [("chrome", 1200)], "not the antivirus, nor our own server"


@pytest.mark.skipif(processes.sys.platform != "win32", reason="reads Windows' process table")
def test_windows_reports_every_process_in_one_call():
    import os

    import psutil

    rows = {pid: mb for pid, _name, mb in windows.process_ram()}
    own = psutil.Process(os.getpid()).memory_info().rss // 1048576
    assert len(rows) > 20 and abs(rows[os.getpid()] - own) <= max(20, own // 5)


def test_bandwidth_comes_from_the_cards_own_bus_and_clock(monkeypatch):
    class Library:
        nvmlDeviceGetMemoryBusWidth = nvmlDeviceGetMaxClockInfo = staticmethod(lambda *args: 0)

    for bits, mhz, expected in ((384, 10501, 1008), (256, 6001, 384), (512, 14001, 1792)):  # 4090, 3080 Laptop, 5090
        figures = iter((bits, mhz))
        monkeypatch.setattr(nvml, "_number", lambda *args, figures=figures: next(figures))
        assert nvml._bandwidth_gbs(Library, None) == expected


def test_a_repeated_reading_starts_no_program(monkeypatch):
    """The Home page polls: at one nvidia-smi or PowerShell per request, 30 seconds of it started 28 processes."""
    from localdeploy.machine import tools

    machine.detect_hardware()
    started = []
    monkeypatch.setattr(tools.subprocess, "run", lambda command, **kwargs: started.append(command))
    for _ in range(3):
        machine.detect_hardware()
    assert started == []

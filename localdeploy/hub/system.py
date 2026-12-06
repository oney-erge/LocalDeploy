"""Every operation that changes the machine outside LocalDeploy's own files goes through here:
starting and stopping processes, writing user environment variables, probing ports and the GPU.

Tests replace ``ALLOW_CHANGES`` with False (see tests/conftest.py), so no test can start a server,
stop a process or edit the registry on the developer's machine.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ALLOW_CHANGES = True
CHANGES: List[str] = []  # what would have happened, recorded when changes are not allowed


class ChangeRefused(RuntimeError):
    pass


def _guard(action: str) -> None:
    CHANGES.append(action)
    if not ALLOW_CHANGES:
        raise ChangeRefused(f"refused in this environment: {action}")


def spawn(cmd: Sequence[str], log_path: Path, env: Optional[Dict[str, str]] = None, cwd: Optional[Path] = None) -> int:
    """Start a detached background process whose output goes to ``log_path``. Returns its PID."""
    _guard(f"spawn {' '.join(map(str, cmd))[:300]}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "ab", buffering=0)
    handle.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, cmd))}\n".encode("utf-8", "replace"))
    kwargs: Dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(  # noqa: S603 - the command is built by an engine plug-in from known parts
        [str(c) for c in cmd],
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env={**os.environ, **(env or {})},
        cwd=str(cwd) if cwd else None,
        **kwargs,
    )
    return proc.pid


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:  # noqa: BLE001
        return False


def _private_bytes(proc) -> int:
    """Physical memory the process holds now (working set). Windows "private bytes" is the commit charge,
    which llama.cpp reserves without touching, so it overstates real RAM use many times over."""
    return int(proc.memory_info().rss)


def process_rss_mb(pid: Optional[int]) -> Optional[int]:
    """Resident memory of a process and its children, in MB."""
    if not pid:
        return None
    try:
        import psutil

        proc = psutil.Process(int(pid))
        total = _private_bytes(proc)
        for child in proc.children(recursive=True):
            try:
                total += _private_bytes(child)
            except Exception:  # noqa: BLE001
                continue
        return int(total / 1048576)
    except Exception:  # noqa: BLE001
        return None


def kill_tree(pid: int, timeout: float = 15.0) -> bool:
    """Stop one process and its children, by PID only. Returns True when it is gone."""
    _guard(f"kill pid {pid}")
    try:
        import psutil

        proc = psutil.Process(int(pid))
    except Exception:  # noqa: BLE001
        return True
    procs = [proc] + proc.children(recursive=True)
    for p in procs:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    _, alive = psutil.wait_procs(alive, timeout=5)
    return not alive


def run(cmd: Sequence[str], timeout: float = 60, env: Optional[Dict[str, str]] = None, change: bool = False) -> subprocess.CompletedProcess:
    """Run a command and capture its output. ``change=True`` marks commands that alter the machine."""
    if change:
        _guard(f"run {' '.join(map(str, cmd))[:300]}")
    kwargs: Dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(  # noqa: S603
        [str(c) for c in cmd], capture_output=True, text=True, timeout=timeout,
        env={**os.environ, **(env or {})}, encoding="utf-8", errors="replace", **kwargs,
    )


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, int(port))) == 0


def find_free_port(start: int, end: int, taken: Sequence[int] = ()) -> int:
    for port in range(start, end + 1):
        if port not in taken and not port_in_use(port):
            return port
    raise RuntimeError(f"No free port between {start} and {end}.")


def gpu_memory() -> Optional[Dict[str, int]]:
    """Total/used/free VRAM of the first NVIDIA GPU in MB, or None without one."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = run([exe, "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"], timeout=10)
        total, used, free = (int(x.strip()) for x in out.stdout.strip().splitlines()[0].split(","))
        return {"total_mb": total, "used_mb": used, "free_mb": free}
    except Exception:  # noqa: BLE001
        return None


def process_gpu_mb(pid: Optional[int]) -> Optional[int]:
    """GPU memory one process holds, in MB, where the system reports it per process: Windows' GPU performance counters
    (nvidia-smi says N/A for every process under WDDM), nvidia-smi elsewhere. None when it is not known.

    A start used to be measured as the change in the GPU's total use, which counts whatever other programs allocated or
    freed meanwhile: on a shared GPU a 0.6B model measured 0.9 GB where it held 1.9 GB, and a 0.8B one 4.4 GB."""
    if not pid:
        return None
    try:
        if sys.platform == "win32":
            out = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                       f"(Get-Counter '\\GPU Process Memory(pid_{int(pid)}_*)\\Dedicated Usage' -ErrorAction Stop).CounterSamples"
                       " | Measure-Object -Property CookedValue -Sum | ForEach-Object { [long]$_.Sum }"], timeout=20)
            value = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else ""
            return int(int(value) / 1048576) if value.isdigit() else None
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        out = run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], timeout=10)
        used = [int(parts[1]) for parts in (line.split(",") for line in out.stdout.splitlines())
                if len(parts) == 2 and parts[0].strip() == str(int(pid)) and parts[1].strip().isdigit()]
        return sum(used) if used else None
    except Exception:  # noqa: BLE001 - the whole-GPU change is the fallback
        return None


def unified_memory() -> bool:
    """The GPU shares system RAM (Apple Silicon)."""
    import platform

    return sys.platform == "darwin" and platform.machine().lower() == "arm64"


def ram_memory() -> Optional[Dict[str, int]]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"total_mb": int(vm.total / 1048576), "available_mb": int(vm.available / 1048576)}
    except Exception:  # noqa: BLE001
        return None


def disk_free_gb(path: Path) -> Optional[float]:
    try:
        probe = Path(path)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return round(shutil.disk_usage(probe).free / 1e9, 1)
    except Exception:  # noqa: BLE001
        return None


# --- user environment (Windows registry HKCU\Environment; other systems: not persisted) ---------

def get_user_env(name: str) -> Optional[str]:
    if sys.platform != "win32":
        return os.environ.get(name)
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value)
    except OSError:
        return None


def set_user_env(name: str, value: Optional[str]) -> None:
    """Persist (or remove, with None) a user environment variable so apps started later see it."""
    _guard(f"set user env {name}")
    if sys.platform != "win32":
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        return
    import ctypes
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as key:
        if value is None:
            try:
                winreg.DeleteValue(key, name)
            except OSError:
                pass
        else:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, str(value))
    # Tell running programs (Explorer) that the environment changed, like setx does.
    try:
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, None)
    except Exception:  # noqa: BLE001
        pass


def wsl_available() -> bool:
    return sys.platform == "win32" and shutil.which("wsl.exe") is not None

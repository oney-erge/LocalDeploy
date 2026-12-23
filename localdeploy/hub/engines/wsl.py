"""Running Linux-only engines (Afterimage, vLLM) inside WSL2 from Windows.

Commands are written to a script file and run with ``bash <file>``, which avoids quoting through
wsl.exe. A long-running server records its Linux PID in a file so it can be stopped exactly.
Servers that bind 127.0.0.1 inside WSL are reachable from Windows on the same port.

Any command sent to WSL starts its virtual machine, which takes gigabytes of RAM. So a page, a scan or a start-up only
``look``s: it asks a distribution that is already running, and otherwise repeats what it saw last time. Only something
a person asked for (installing, starting a model, Look in WSL) starts WSL.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...machine import tools
from ...machine.memory import forget as read_again, remember
from .. import paths, system

DEFAULT_DISTRO = os.getenv("LOCALDEPLOY_WSL_DISTRO", "")
NOT_LOOKED = "WSL is off, so LocalDeploy has not looked inside it. Looking starts WSL, which takes memory."
_FOUND: Dict[Tuple[str, str], Optional[str]] = {}  # what this process found in a running distribution
_HAS_BASH: Dict[str, bool] = {}


def to_wsl_path(path: Path) -> str:
    text = str(Path(path).resolve())
    match = re.match(r"^([A-Za-z]):\\(.*)$", text)
    if not match:
        return text.replace("\\", "/")
    return f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}"


def _distros() -> List[str]:
    """The installed distributions, the default one first. Read from the registry: wsl.exe need not run."""
    if sys.platform != "win32":
        return []
    import winreg

    root = r"Software\Microsoft\Windows\CurrentVersion\Lxss"
    names: List[str] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, root) as key:
            default = winreg.QueryValueEx(key, "DefaultDistribution")[0]
            ids = [winreg.EnumKey(key, i) for i in range(winreg.QueryInfoKey(key)[0])]
        for item in sorted(ids, key=lambda i: i != default):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"{root}\{item}") as key:
                    names.append(str(winreg.QueryValueEx(key, "DistributionName")[0]))
            except OSError:
                continue  # an entry that is not a distribution
    except OSError:
        pass  # WSL without any distribution
    return names


def _configured(settings: Optional[Dict[str, Any]]) -> str:
    return str((settings or {}).get("wsl_distro") or DEFAULT_DISTRO or "")


def distro(settings: Optional[Dict[str, Any]] = None) -> str:
    """The configured distribution, or else the first installed one not known to lack bash, which every script needs.
    (Docker Desktop's own distribution has none, and is the default on a PC where Docker came first.)"""
    return _configured(settings) or next((name for name in _distros() if _HAS_BASH.get(name, True)), "")


def awake(settings: Optional[Dict[str, Any]] = None) -> bool:
    """Whether the distribution runs already. Listing the running ones does not start any."""
    if not system.wsl_available():
        return False
    listed = remember("wsl:running", 5, lambda: tools.output(["wsl.exe", "--list", "--running", "--quiet"]) or "")
    return bool(distro(settings)) and distro(settings) in listed.replace("\x00", "").split()


def _ready(settings: Optional[Dict[str, Any]], wake: bool) -> bool:
    """Settle on a distribution that can run scripts. Without ``wake``, only among those already running."""
    while distro(settings):
        if not wake and not awake(settings):
            return False
        name = distro(settings)
        if _configured(settings) or _HAS_BASH.get(name):
            return True
        try:
            probe = system.run(["wsl.exe", "-d", name, "--", "sh", "-c", "command -v bash"], timeout=60)
            _HAS_BASH[name] = probe.returncode == 0
        except (OSError, subprocess.SubprocessError):  # a distribution that does not answer cannot be used either
            _HAS_BASH[name] = False
    return False


def _base(settings: Optional[Dict[str, Any]], user: Optional[str] = None) -> List[str]:
    cmd = ["wsl.exe"]
    if distro(settings):
        cmd += ["-d", distro(settings)]
    if user or (settings or {}).get("wsl_user"):
        cmd += ["-u", str(user or settings.get("wsl_user"))]  # type: ignore[union-attr]
    return cmd


def _script(name: str, body: str) -> Path:
    folder = paths.data_dir() / "wsl"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.sh"
    path.write_text("set -e\n" + body + "\n", encoding="utf-8", newline="\n")
    return path


def run(name: str, body: str, settings: Optional[Dict[str, Any]] = None, timeout: float = 120, change: bool = False,
        user: Optional[str] = None) -> Dict[str, Any]:
    """Run a bash snippet in WSL, starting WSL when it is off, and return {code, out}. To show what is there, ``look``."""
    if not system.wsl_available():
        return {"code": 127, "out": "WSL is not available on this machine."}
    script = _script(name, body)
    try:
        if not _ready(settings, wake=True):
            return {"code": 127, "out": "WSL has no Linux distribution to run this in. Install one with: wsl --install"}
        out = system.run(_base(settings, user) + ["--", "bash", to_wsl_path(script)], timeout=timeout, change=change)
    except Exception as exc:  # noqa: BLE001
        return {"code": 1, "out": str(exc)}
    finally:
        read_again("wsl:running")
    return {"code": out.returncode, "out": ((out.stdout or "") + (out.stderr or "")).replace("\x00", "")}


def spawn(name: str, command: List[str], log_path: Path, settings: Optional[Dict[str, Any]] = None,
          env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Start a long-running Linux process. Returns the Windows PID of wsl.exe and the Linux PID file."""
    pidfile = f"/tmp/localdeploy-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.pid"
    exports = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in (env or {}).items())
    body = f"{exports}echo $$ > {pidfile}\nexec {' '.join(shlex.quote(str(c)) for c in command)}"
    script = _script(f"serve-{name}", body)
    pid = system.spawn(_base(settings) + ["--", "bash", to_wsl_path(script)], log_path)
    return {"pid": pid, "pidfile": pidfile}


def stop(name: str, pidfile: Optional[str], windows_pid: Optional[int], settings: Optional[Dict[str, Any]] = None) -> None:
    if pidfile:
        run(f"stop-{name}", f"if [ -f {pidfile} ]; then kill $(cat {pidfile}) 2>/dev/null || true; sleep 3; "
            f"kill -9 $(cat {pidfile}) 2>/dev/null || true; rm -f {pidfile}; fi", settings, timeout=60, change=True)
    if windows_pid and system.pid_alive(windows_pid):
        system.kill_tree(int(windows_pid))


def _seen(name: str, where: str) -> Path:
    return paths.data_dir() / "wsl" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', f'{name}-{where}')}.seen.json"


def look(name: str, body: str, settings: Optional[Dict[str, Any]] = None, timeout: float = 120,
         wake: bool = False) -> Dict[str, Any]:
    """{code, out} of a read-only question. While the distribution is off this is the answer of the last look, and
    ``code`` is None when nobody has looked yet. ``wake`` is for something a person asked for."""
    if not system.wsl_available():
        return {"code": 127, "out": ""}
    if not wake and not _ready(settings, wake=False):
        for where in [_configured(settings)] if _configured(settings) else _distros():
            try:
                return dict(json.loads(_seen(name, where).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return {"code": None if distro(settings) else 127, "out": ""}
    result = run(name, body, settings, timeout)
    if result["code"] == 0:
        _seen(name, distro(settings)).write_text(json.dumps(result), encoding="utf-8")
    return result


def find(name: str, candidates: List[str], settings: Optional[Dict[str, Any]] = None, wake: bool = False) -> Dict[str, Any]:
    """{path, looked}: the first candidate path (``~`` allowed) or command that exists inside WSL. ``looked`` is False
    when WSL is off and nobody has looked yet, which is not the same as "not installed"."""
    if (name, distro(settings)) not in _FOUND:
        answer = _which(name, candidates, settings, wake)
        if answer["code"] is None:
            return {"path": None, "looked": False}
        line = answer["out"].strip().splitlines()[-1] if answer["code"] == 0 and answer["out"].strip() else ""
        if not wake and not awake(settings):
            return {"path": line or None, "looked": True}  # from an earlier look: ask again once WSL runs
        _FOUND[(name, distro(settings))] = line or None
    return {"path": _FOUND[(name, distro(settings))], "looked": True}


def forget() -> None:
    """After an install: look again."""
    _FOUND.clear()
    _HAS_BASH.clear()


def _which(name: str, candidates: List[str], settings: Optional[Dict[str, Any]], wake: bool) -> Dict[str, Any]:
    tests = " ".join(shlex.quote(c) for c in candidates)
    body = (f"for c in {tests}; do p=${{c/#\\~/$HOME}}; if [ -x \"$p\" ]; then echo \"$p\"; exit 0; fi; "
            f"if command -v \"$c\" >/dev/null 2>&1; then command -v \"$c\"; exit 0; fi; done; exit 0")
    return look(f"which-{name}", body, settings, timeout=60, wake=wake)

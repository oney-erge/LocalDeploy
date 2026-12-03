"""Running Linux-only engines (Afterimage, vLLM) inside WSL2 from Windows.

Commands are written to a script file and run with ``bash <file>``, which avoids quoting through
wsl.exe. A long-running server records its Linux PID in a file so it can be stopped exactly.
Servers that bind 127.0.0.1 inside WSL are reachable from Windows on the same port.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import paths, system

DEFAULT_DISTRO = os.getenv("LOCALDEPLOY_WSL_DISTRO", "")


def to_wsl_path(path: Path) -> str:
    text = str(Path(path).resolve())
    match = re.match(r"^([A-Za-z]):\\(.*)$", text)
    if not match:
        return text.replace("\\", "/")
    return f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}"


def distro(settings: Optional[Dict[str, Any]] = None) -> str:
    return str((settings or {}).get("wsl_distro") or DEFAULT_DISTRO or "")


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
    """Run a bash snippet in WSL and return {code, out}."""
    if not system.wsl_available():
        return {"code": 127, "out": "WSL is not available on this machine."}
    script = _script(name, body)
    try:
        out = system.run(_base(settings, user) + ["--", "bash", to_wsl_path(script)], timeout=timeout, change=change)
    except Exception as exc:  # noqa: BLE001
        return {"code": 1, "out": str(exc)}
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


def which(candidates: List[str], settings: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """First candidate path (``~`` allowed) or command that exists inside WSL."""
    tests = " ".join(shlex.quote(c) for c in candidates)
    body = (f"for c in {tests}; do p=${{c/#\\~/$HOME}}; if [ -x \"$p\" ]; then echo \"$p\"; exit 0; fi; "
            f"if command -v \"$c\" >/dev/null 2>&1; then command -v \"$c\"; exit 0; fi; done; exit 1")
    result = run("which", body.replace("set -e", ""), settings, timeout=60)
    line = result["out"].strip().splitlines()[-1] if result["code"] == 0 and result["out"].strip() else ""
    return line or None

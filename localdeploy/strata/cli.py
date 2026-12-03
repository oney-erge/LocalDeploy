"""Locate and drive the ``strata`` command line (the only supported way to manage Strata).

LocalDeploy never reaches into Strata's internals: it calls the documented CLI
(`launch --plan/--status/--stop`, `update`) and the model installer's
``--output jsonl`` mode, and parses their JSON.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

WINDOWS = sys.platform == "win32"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def data_root() -> Path:
    """Strata's per-user folder (``STRATA_DATA_DIR`` overrides, as in Strata's installer)."""
    override = os.getenv("STRATA_DATA_DIR")
    if override:
        return Path(override)
    if WINDOWS:
        return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Strata"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "strata"


def find_strata() -> Optional[Path]:
    """The ``strata`` launcher: STRATA_BIN, then PATH, then the installer's own folder."""
    explicit = os.getenv("STRATA_BIN")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    on_path = shutil.which("strata")
    if on_path:
        return Path(on_path)
    names = ("strata.cmd", "strata.exe") if WINDOWS else ("strata",)
    for base in (data_root() / "terminal" / "current" / "bin", Path.home() / ".local" / "bin"):
        for name in names:
            candidate = base / name
            if candidate.is_file():
                return candidate
    return None


def terminal_dir() -> Optional[Path]:
    """The installed Terminal folder (holds the bundled Python and the model installer)."""
    exe = find_strata()
    if exe is None:
        return None
    for candidate in (exe.parent.parent, data_root() / "terminal" / "current"):
        if (candidate / "setup.py").is_file():
            return candidate
    return None


def clean_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra or {})
    return env


def run(args: Sequence[str], timeout: float = 120, extra_env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
    """Run ``strata <args>`` and return (exit_code, stdout, stderr). Never raises for a missing binary."""
    exe = find_strata()
    if exe is None:
        return 127, "", "Strata is not installed (strata command not found)."
    try:
        done = subprocess.run(
            [str(exe), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=clean_env(extra_env), stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"`strata {' '.join(args)}` timed out after {timeout:g}s."
    except OSError as exc:
        return 126, "", str(exc)
    return done.returncode, done.stdout or "", done.stderr or ""


def parse_json_output(text: str) -> Optional[Dict[str, Any]]:
    """Strata prints one JSON object (sometimes after warning lines)."""
    for line in reversed([ln.strip() for ln in (text or "").splitlines() if ln.strip()]):
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return None


def version() -> Optional[Dict[str, str]]:
    """{'app': '0.2.24', 'build': '0.1.72'} from ``strata --version``."""
    code, out, _ = run(["--version"], timeout=60)
    match = re.search(r"strata\s+([\d.]+)\s+\(build\s+([\d.]+)", out)
    return {"app": match.group(1), "build": match.group(2)} if code == 0 and match else None


def launch_json(args: Sequence[str], timeout: float = 180) -> Dict[str, Any]:
    """Run ``strata launch <args> --output json`` and return its object (or an error object)."""
    code, out, err = run(["launch", *args, "--output", "json"], timeout=timeout)
    payload = parse_json_output(out)
    if payload is None:
        return {"ok": False, "error": {"code": code, "message": (err or out).strip()[-600:] or "no output from strata"}}
    return payload


def running_launches() -> List[Dict[str, Any]]:
    payload = launch_json(["--status"], timeout=60)
    return list(payload.get("running") or []) if payload.get("ok") else []


def engines() -> List[Dict[str, Any]]:
    """Installed engine packages (``strata components engines --json``, read-only)."""
    code, out, _ = run(["components", "engines", "--json"], timeout=60)
    payload = parse_json_output(out) if code == 0 else None
    found: List[Dict[str, Any]] = []
    for family in (payload or {}).get("families") or []:
        found += [e for e in family.get("engines") or [] if isinstance(e, dict)]
    return found


def active_engine() -> Optional[Dict[str, Any]]:
    return next((e for e in engines() if e.get("active")), None)


def spawn_logged(argv: Sequence[str], log_path: Path, cwd: Optional[Path] = None, extra_env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
    """Start a long-running command with output going to a file (no pipe to fill up, survives us)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "ab")
    try:
        return subprocess.Popen(
            list(argv), stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
            cwd=str(cwd) if cwd else None, env=clean_env(extra_env), creationflags=_NO_WINDOW | _NEW_GROUP,
        )
    finally:
        handle.close()  # the child keeps its own duplicate of the handle


def launch_command(launch_args: Sequence[str]) -> List[str]:
    exe = find_strata()
    if exe is None:
        raise FileNotFoundError("Strata is not installed (strata command not found).")
    return [str(exe), "launch", *launch_args]

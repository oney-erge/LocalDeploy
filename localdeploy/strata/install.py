"""Install the Strata Terminal (the ``strata`` command) with a checksum-verified installer.

The installer script is downloaded into its own fresh folder, its SHA-256 is checked against
the release's published SHA256SUMS.txt, and only then is it run. Strata's installer itself
verifies the Terminal archive and the signed update feed, installs under the user's folder
(no administrator rights) and adds ``strata`` to the user PATH. This is an explicit,
user-initiated download; ``OFFLINE=true`` blocks it.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict


from .. import internet
from ..utils import offline_mode
from . import cli
from ..jobs import Job

RELEASE_URL = "https://github.com/Niko1221/Strata/releases/latest/download"


def _fetch(url: str, dest: Path) -> None:
    with internet.get(url, timeout=(15, 60), stream=True) as response:
        response.raise_for_status()
        with open(dest, "wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)


def install_terminal(job: Job) -> Dict[str, Any]:
    existing = cli.find_strata()
    if existing:
        job.log(f"Strata is already installed at {existing}.")
        return {"installed": True, "already": True, "path": str(existing), "version": cli.version()}
    if offline_mode():
        raise RuntimeError("OFFLINE=true: LocalDeploy will not download Strata. Install it yourself, then restart.")
    windows = sys.platform == "win32"
    script_name = "install.ps1" if windows else "install.sh"
    work = Path(tempfile.mkdtemp(prefix="strata-installer-"))
    job.update(phase="download", message="Downloading the installer…", percent=10.0)
    _fetch(f"{RELEASE_URL}/SHA256SUMS.txt", work / "SHA256SUMS.txt")
    _fetch(f"{RELEASE_URL}/{script_name}", work / script_name)
    expected = None
    for line in (work / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == script_name:
            expected = parts[0].lower()
    actual = hashlib.sha256((work / script_name).read_bytes()).hexdigest()
    if not expected or expected != actual:
        raise RuntimeError(f"Checksum mismatch for {script_name} (expected {expected}, got {actual}); not running it.")
    job.log(f"{script_name} checksum verified ({actual[:12]}…).")
    job.update(phase="install", message="Running Strata's installer…", percent=40.0)
    command = (["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(work / script_name)] if windows
               else ["sh", str(work / script_name)])
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                          cwd=str(work), stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in (done.stdout + done.stderr).splitlines():
        if line.strip():
            job.log(line.strip()[:200])
    path = cli.find_strata()
    if done.returncode != 0 or path is None:
        raise RuntimeError(f"Strata's installer failed (exit {done.returncode}).")
    return {"installed": True, "already": False, "path": str(path), "version": cli.version()}

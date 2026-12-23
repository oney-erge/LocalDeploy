#!/usr/bin/env python3
"""Checks an installed LocalDeploy the way its user meets it: started with a token while another program holds port 8000,
then used from a second terminal that was told neither the port nor the token.

    python -m build --wheel && python -m venv venv && venv/bin/pip install dist/*.whl
    python scripts/wheel_check.py venv/bin/python

Fails when a command does not answer, when a second start opens a second gateway, or when anything is written into the
package's own folder. Everything it creates is in a temporary folder. Takes about half a minute; standard library only.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

COMMANDS = [["status"], ["names"], ["library"], ["downloads"], ["doctor"], ["recommend", "decision"]]


def installed_files(python: str) -> tuple[Path, set[str]]:
    code = "import localdeploy, pathlib; print(pathlib.Path(localdeploy.__file__).resolve().parent.parent)"
    folder = Path(subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, check=True).stdout.strip())
    return folder, {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p.suffix != ".pyc"}


def main() -> int:
    python = str(Path(sys.argv[1]).absolute())
    folder, before = installed_files(python)
    assert folder.name == "site-packages", f"{folder} is a source checkout, not an install"
    # A home on Windows may keep the log open a moment after the gateway ends.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp, socket.socket() as other:
        try:
            other.bind(("127.0.0.1", 8000))
            other.listen()
        except OSError:
            pass  # another program holds it already, which is the case to check
        env = {k: v for k, v in os.environ.items() if k not in ("API_PORT", "API_HOST", "API_TOKEN", "LOCALDEPLOY_URL", "CONFIG_PATH")}
        env.update({"LOCALDEPLOY_HOME": f"{temp}/home", "LOCALDEPLOY_DATA_DIR": f"{temp}/data"})

        def run(*command: str) -> subprocess.CompletedProcess:
            return subprocess.run([python, "-m", "localdeploy", *command], cwd=temp, env=env, capture_output=True, timeout=120)

        log = open(Path(temp) / "gateway.log", "wb")
        started = time.time()
        gateway = subprocess.Popen([python, "-m", "localdeploy", "--no-browser"], cwd=temp, env={**env, "API_TOKEN": "wheel-check"},
                                   stdout=log, stderr=log)
        try:
            address = Path(temp) / "data" / "gateway.json"
            while run("status").returncode:
                if gateway.poll() is not None or time.time() - started > 90:
                    print((Path(temp) / "gateway.log").read_text("utf-8", "replace")[-3000:])
                    raise SystemExit("FAIL: the gateway did not start")
            print(f"started at {json.loads(address.read_text('utf-8'))['url']} after {time.time() - started:.1f} s")
            for command in COMMANDS:
                text, data = run(*command), run(*command, "--json")
                for done in (text, data):
                    if done.returncode or not done.stdout.strip():
                        raise SystemExit(f"FAIL {command}: exit {done.returncode}\n{done.stderr.decode('utf-8', 'replace')[-2000:]}")
                json.loads(data.stdout.decode("utf-8"))
                print("ok  localdeploy", " ".join(command))
            again = run("--no-browser")
            if again.returncode or b"already running" not in again.stdout:
                raise SystemExit(f"FAIL: a second start opened a second gateway\n{again.stdout.decode('utf-8', 'replace')}")
            print("ok  a second start points at the running one")
        finally:
            gateway.terminate()
            gateway.wait(30)
            log.close()
        gone = run("status")
        # An older LocalDeploy may hold port 8000 on a developer's machine; it does not know these commands.
        if gone.returncode != 1 or not (b"not running" in gone.stderr or b"another version" in gone.stderr):
            raise SystemExit(f"FAIL: after it stopped, status said {gone.stdout + gone.stderr!r}")
        print("ok  a stopped gateway is reported as not running")
    new = sorted(installed_files(python)[1] - before)
    if new:
        raise SystemExit(f"FAIL: written into the package folder {folder}: {new}")
    print("ok  nothing was written into the package folder\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

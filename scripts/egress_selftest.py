#!/usr/bin/env python3
"""Verifiable offline self-test.

Runs the typical UI/control-plane actions with OFFLINE=true while a socket guard
blocks every connection to a non-loopback address. If the app tries to phone
home, the guard records it and the test fails. LocalDeploy has no telemetry, so
this should always pass.

Usage:  python scripts/egress_selftest.py
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["OFFLINE"] = "true"
os.environ.setdefault("CONFIG_PATH", str(ROOT / "config.example.json"))

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}
_blocked: list = []
_real_connect = socket.socket.connect


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if str(host) not in _LOOPBACK:
        _blocked.append(address)
        raise OSError(f"egress blocked to {address} (offline self-test)")
    return _real_connect(self, address)


socket.socket.connect = _guarded_connect  # type: ignore[assignment]


def _raise_if_error(result: dict) -> dict:
    if not result.get("success"):
        raise RuntimeError(result.get("error") or "failed")
    return result


def _hub_offline_checks() -> list:
    import tempfile
    from pathlib import Path

    from localdeploy.hub import browse, catalog, download, recommender
    from localdeploy.hub.engines import llamacpp
    from localdeploy.strata import discover

    def refused(label, call):
        try:
            call()
        except Exception as exc:  # noqa: BLE001 - every refusal is an exception that names OFFLINE
            return f"{label}: {'refused' if 'OFFLINE' in str(exc) else 'FAIL (' + str(exc)[:120] + ')'}"
        return f"{label}: answered from local data"

    out = [
        refused("hub catalog search", lambda: catalog.search("qwen", source="huggingface")),
        refused("hub recommend", lambda: recommender.recommend("coding")),
        refused("hugging face search", lambda: browse.search("qwen")),
        refused("download", lambda: download.fetch("https://huggingface.co/x/y/resolve/main/z.gguf",
                                                     Path(tempfile.gettempdir()) / "ld-egress-selftest.gguf")),
        refused("llama.cpp install", llamacpp._github_releases),
        refused("strata inspect", lambda: _raise_if_error(discover.inspect("hf:org/repo"))),
    ]
    return out


def main() -> int:
    # Import after the guard is installed.
    from localdeploy.control import fit, hardware, registry, updates
    from localdeploy.control.fit import FitRequest
    from localdeploy.control.registry import CheckUpdatesRequest

    # Local-only actions: must not touch the internet.
    hardware.detect_hardware()
    fit.fit_check(FitRequest(profile="gemma3_4b_ollama_safe", free_vram_mb=8192))

    # The internet-egress actions; in offline mode both must be skipped (no socket).
    result = registry.check_updates(CheckUpdatesRequest(queries=["gemma"]))
    update_result = updates.update_check()

    online = result.get("online")
    update_checked = update_result.get("checked")
    print(f"check-updates online flag: {online}")
    print(f"update-check checked flag: {update_checked}")
    print(f"non-loopback egress attempts: {_blocked or 'none'}")

    # The model hub's internet actions: catalog search, recommendations (remote GGUF headers), Hugging Face search,
    # downloads, the llama.cpp installer and the Strata catalog. Offline, each answers from its cache or says it is
    # switched off; none may open a socket.
    hub_refusals = _hub_offline_checks()
    for line in hub_refusals:
        print(line)

    ok = (not _blocked) and (online is False) and (update_checked is False) and all("FAIL" not in line for line in hub_refusals)
    print("OFFLINE_SELFTEST_PASS" if ok else "OFFLINE_SELFTEST_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

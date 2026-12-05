#!/usr/bin/env python3
"""Who holds LocalDeploy's port. The launchers ask before they start a server, so they never point a new user at
another program, or at a LocalDeploy from another folder, and never stop either.

    python scripts/port_owner.py <host> <port>

Prints ``this`` (this folder's LocalDeploy answers), ``localdeploy:<config path>`` (another LocalDeploy), ``other``
(something else holds the port) or nothing (the port is free). Run from the repository folder.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import urllib.request


def this_config() -> str:
    configured = os.environ.get("CONFIG_PATH")
    if not configured and os.path.isfile(".env"):
        with open(".env", encoding="utf-8-sig") as env:
            for line in env:
                key, _, value = line.strip().partition("=")
                if key.strip() == "CONFIG_PATH" and value.strip():
                    configured = value.strip().strip("'\"")
    return os.path.realpath(configured or "config.json")


def owner(host: str, port: int) -> str:
    host = host.strip("[]")
    try:
        with urllib.request.urlopen(f"http://{'[' + host + ']' if ':' in host else host}:{port}/health", timeout=3) as reply:
            health = json.loads(reply.read())
    except Exception:  # noqa: BLE001 - no answer, or not JSON: is anything listening at all?
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as probe:
            probe.settimeout(1)
            return "other" if probe.connect_ex((host, port)) == 0 else ""
    theirs = health.get("config_path") if isinstance(health, dict) and health.get("server") == "ok" else None
    if not theirs:
        return "other"
    return "this" if os.path.realpath(theirs) == this_config() else f"localdeploy:{theirs}"


if __name__ == "__main__":
    print(owner(sys.argv[1], int(sys.argv[2])))

"""Pytest fixtures and environment setup for LocalDeploy tests.

These tests run against the in-process FastAPI app and the pure-Python
guardrail code. They do not require a running Ollama or llama.cpp server.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Project-relative env setup must happen before api_server is imported.
# (load_dotenv inside api_server does not override variables that already
# exist, so pinning them here also shields the suite from whatever a
# developer's machine-local .env happens to contain.)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("CONFIG_PATH", str(PROJECT_ROOT / "config.example.json"))
os.environ.setdefault("DEFAULT_MODEL_PROFILE", "gemma3_4b_ollama_safe")
os.environ.setdefault("REQUIRE_GPU_ONLY", "false")
os.environ.setdefault("ENABLE_LLAMA_CPP", "false")
os.environ.setdefault("ENABLE_CORS", "false")
os.environ.setdefault("ENABLE_WEB_UI", "true")
os.environ.setdefault("API_TOKEN", "")
os.environ.setdefault("OFFLINE", "false")
os.environ.setdefault("GLOBAL_MAX_IMAGES", "8")
os.environ.setdefault("GLOBAL_MAX_IMAGE_MB", "10")

# Make the project importable regardless of how pytest is invoked.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_from_this_machine(monkeypatch, tmp_path):
    """No test may reach the real Strata install or its running server, Kilo's config, Strata's run defaults,
    or the Windows keep-awake state. Without this, a route test such as /models/free would stop a real
    Strata deployment on the developer's machine. Tests that need Strata patch these again with fakes."""
    from localdeploy.strata import cli, longrun

    monkeypatch.setattr(cli, "find_strata", lambda: None)
    monkeypatch.setattr(cli, "running_launches", lambda: [])
    monkeypatch.setattr(longrun, "run_defaults_path", lambda: tmp_path / "strata-run-defaults.json")
    monkeypatch.setattr(longrun, "keep_awake", lambda on=True: False)
    monkeypatch.setenv("KILO_CONFIG_PATH", str(tmp_path / "kilo.jsonc"))


@pytest.fixture
def closed_port():
    """A port where nothing listens for as long as the test runs. It stays taken: a port that is let go can belong to
    another program a moment later."""
    import socket

    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        yield holder.getsockname()[1]


@pytest.fixture(autouse=True)
def _a_faked_answer_is_a_running_program(monkeypatch):
    """LocalDeploy asks a local port whether anything listens before it sends a request there. A test that replaces
    ``requests.get`` or ``requests.post`` stands in for that program, so its address counts as listening."""
    import requests

    from localdeploy.machine import loopback

    real, listens = (requests.get, requests.post), loopback.url_accepts
    monkeypatch.setattr(loopback, "url_accepts", lambda url: (requests.get, requests.post) != real or listens(url))


@pytest.fixture(autouse=True)
def _isolate_hub(monkeypatch, tmp_path):
    """The hub must never start or stop processes, edit the registry, call WSL, read this machine's model stores,
    or write LocalDeploy's own .env/opencode.json during tests. Hardware is a fixed fake machine."""
    from localdeploy.hub import system
    from localdeploy.hub.engines import afterimage, llamacpp, ollama, vllm

    monkeypatch.setattr(system, "ALLOW_CHANGES", False)
    # Route tests such as /models/free would otherwise unload (or pull) models in this machine's real Ollama.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LOCALDEPLOY_DATA_DIR", str(tmp_path / "ld-data"))
    monkeypatch.setenv("LOCALDEPLOY_HUB_LOGS", str(tmp_path / "ld-logs"))
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama-models"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "opencode"))
    monkeypatch.setenv("CONTINUE_CONFIG_PATH", str(tmp_path / "continue" / "config.yaml"))
    monkeypatch.setenv("LOCALDEPLOY_HOME", str(tmp_path / "app"))
    (tmp_path / "app").mkdir(exist_ok=True)
    monkeypatch.setattr(afterimage, "find", lambda settings=None, wake=False: None)
    monkeypatch.setattr(vllm, "find", lambda settings=None, wake=False: None)
    monkeypatch.setattr(llamacpp, "find_server", lambda binary=None: None)
    monkeypatch.setattr(ollama.OllamaEngine, "running", lambda self: [])
    monkeypatch.setattr(ollama.OllamaEngine, "detect", lambda self: {"installed": False})
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 2000, "free_mb": 30000})
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 64000, "available_mb": 40000})
    monkeypatch.setattr(system, "get_user_env", lambda name: None)
    from localdeploy import machine
    from localdeploy.hub import scheduler

    monkeypatch.setattr(machine, "gpu_processes", lambda at_least_mb=0: [])
    monkeypatch.setattr(machine, "ram_programs", lambda at_least_mb=512, without=(): [])

    machine.forget()
    scheduler.invalidate()

"""Claude Code and Codex started with local models: the command and the generated script must start them the same way."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from localdeploy.hub import clients, config, sessions

STUB = """import json, os, sys
wanted = ("ANTHROPIC_", "CLAUDE_CODE_MAX", "CLAUDE_CODE_DISABLE_NON", "LOCALDEPLOY_TOKEN")
json.dump({"args": sys.argv[1:], "env": {k: v for k, v in os.environ.items() if k.startswith(wanted)}}, open(os.environ["STUB_OUT"], "w"))
"""


@pytest.fixture
def agent(monkeypatch, tmp_path):
    """A stand-in ``claude`` and ``codex`` that write down how they were started; returns a reader of that."""
    programs = tmp_path / "bin"
    programs.mkdir()
    (programs / "stub.py").write_text(STUB, encoding="utf-8")
    for name in ("claude", "codex"):
        if os.name == "nt":
            (programs / f"{name}.cmd").write_text(f'@"{sys.executable}" "%~dp0stub.py" %*\n', encoding="utf-8")
        else:
            (programs / name).write_text(f'#!/bin/sh\nexec "{sys.executable}" "{programs}/stub.py" "$@"\n', encoding="utf-8")
            (programs / name).chmod(0o755)
    for key in [k for k in os.environ if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))]:
        monkeypatch.delenv(key)  # the tests may run inside an agent
    out = tmp_path / "started.json"
    monkeypatch.setenv("STUB_OUT", str(out))
    monkeypatch.setenv("PATH", str(programs) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "config.json"))
    config.upsert_deployment("big", {"engine": "llamacpp", "model": "big", "kind": "chat", "context": 65536})
    config.upsert_deployment("small", {"engine": "llamacpp", "model": "small", "kind": "chat", "context": 8192})
    config.set_name("local/coder", "big")
    config.set_name("local/fast", "small")

    def started():
        found = json.loads(out.read_text(encoding="utf-8"))
        out.unlink()
        return found
    return started


@pytest.mark.parametrize("token", [None, "s3cret"])
@pytest.mark.parametrize("app_id", list(sessions.APPS))
def test_the_command_and_the_script_start_an_agent_the_same_way(agent, monkeypatch, app_id, token):
    if token:
        monkeypatch.setenv("API_TOKEN", token)
    session = clients.configure(app_id)
    prompt = ["exec", "Reply with OK, please"]
    command, env = sessions.start(app_id, clients.gateway_url(), session, token, prompt)
    assert subprocess.run(command, env=env, timeout=60).returncode == 0
    direct = agent()
    shell = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"] if os.name == "nt" else ["sh"]
    assert subprocess.run([*shell, session["path"], *prompt], timeout=60).returncode == 0
    assert agent() == direct

    assert direct["args"][-2:] == prompt
    if app_id == "claude-code":
        assert direct["args"] == prompt
        assert direct["env"] == {
            "ANTHROPIC_BASE_URL": clients.gateway_url(), "ANTHROPIC_AUTH_TOKEN": token or "localdeploy", "ANTHROPIC_MODEL": "local/coder",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "local/coder", "ANTHROPIC_DEFAULT_SONNET_MODEL": "local/coder",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "local/fast", "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "65536",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    else:
        settings = direct["args"][1:-2:2]
        assert {"model=local/coder", "model_provider=localdeploy", "model_context_window=65536", "features.apps=false",
                f"model_providers.localdeploy.base_url={clients.gateway_url()}/v1"} <= set(settings)
        assert ("model_providers.localdeploy.env_key=LOCALDEPLOY_TOKEN" in settings) == bool(token)
        assert direct["env"] == ({"LOCALDEPLOY_TOKEN": token} if token else {})
    assert not token or token not in open(session["path"], encoding="utf-8").read(), "the script reads the token when it runs"


def test_a_window_too_small_for_an_agent_is_said_before_it_starts(agent):
    assert "note" not in clients.configure("codex")
    note = clients.configure("codex", "local/fast")["note"]
    assert "8,192 tokens" in note and "`localdeploy get small --engine llamacpp --context 32768`" in note
    with pytest.raises(ValueError, match="local/none.*local/coder"):
        clients.configure("claude-code", "local/none")


@pytest.mark.parametrize("app_id", list(sessions.APPS))
def test_an_agent_that_came_with_its_vs_code_extension_is_found(monkeypatch, tmp_path, app_id):
    monkeypatch.setattr(sessions.shutil, "which", lambda name: None)
    monkeypatch.setattr(sessions.Path, "home", lambda: tmp_path)
    assert sessions.program(app_id) is None
    with pytest.raises(FileNotFoundError, match="is not installed"):
        sessions.start(app_id, "http://127.0.0.1:8000", {"model": "m", "small_model": "m", "context": 1}, None, [])
    folder = tmp_path / sessions.APPS[app_id].bundled.replace("*", "1")
    folder.mkdir(parents=True)
    exe = folder / (sessions.APPS[app_id].program + (".exe" if os.name == "nt" else ""))
    exe.touch()
    assert sessions.program(app_id) == exe

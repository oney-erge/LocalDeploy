"""Looking inside WSL: a page, a scan or a start-up never starts its virtual machine; a person's action may."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

import localdeploy
from localdeploy.hub import scheduler, system
from localdeploy.hub.engines import EngineError, afterimage, vllm, wsl


class Wsl:
    """A stand-in for wsl.exe with Docker's own distribution (no bash) as the default and Ubuntu beside it. Any command
    sent to a distribution turns it on."""

    def __init__(self) -> None:
        self.running, self.started = set(), []
        self.programs = {"vllm": "/home/me/vllm/bin/vllm"}

    def output(self, command, timeout=10):
        assert command == ["wsl.exe", "--list", "--running", "--quiet"], command
        return "\x00".join("\r\n".join(self.running)) if self.running else None

    def run(self, cmd, timeout=60, env=None, change=False):
        name = cmd[cmd.index("-d") + 1]
        if name not in self.running:
            self.running.add(name)
            self.started.append(name)
        if "sh" in cmd:
            return subprocess.CompletedProcess(cmd, 0 if name == "Ubuntu" else 127, stdout="", stderr="")
        assert name == "Ubuntu", "a script was sent to a distribution without bash"
        script = Path(cmd[-1][5].upper() + ":" + cmd[-1][6:]) if cmd[-1].startswith("/mnt/") else Path(cmd[-1])
        body = script.read_text(encoding="utf-8")
        path = next((p for program, p in self.programs.items() if f"/{program}" in body and "for c in" in body), "")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{path}\n" if "for c in" in body else "[]\n", stderr="")


@pytest.fixture
def ubuntu(monkeypatch):
    fake = Wsl()
    monkeypatch.setattr(wsl.sys, "platform", "win32")
    monkeypatch.setattr(system, "wsl_available", lambda: True)
    monkeypatch.setattr(system, "run", fake.run)
    monkeypatch.setattr(wsl.tools, "output", fake.output)
    monkeypatch.setattr(wsl, "_distros", lambda: ["docker-desktop", "Ubuntu"])
    for module, name in ((vllm, "vllm"), (afterimage, "afterimage")):
        monkeypatch.setattr(module, "find", lambda settings=None, wake=False, name=name, module=module:
                            wsl.find(name, module.CANDIDATES, settings, wake)["path"])
    wsl.forget()
    yield fake
    wsl.forget()


def _switch_off(fake: Wsl) -> None:
    fake.running.clear()
    fake.started.clear()
    wsl.read_again("wsl:running")
    wsl.forget()  # as after a restart of LocalDeploy


def test_looking_never_starts_wsl(ubuntu):
    for engine in (vllm.ENGINE, afterimage.ENGINE):
        found = engine.detect()
        assert found["installed"] is None and "WSL is off" in found["notes"], "unknown is not the same as not installed"
        assert engine.library_items() == []
    ubuntu.running.add("docker-desktop")
    wsl.read_again("wsl:running")
    assert vllm.ENGINE.detect()["installed"] is None, "Docker's distribution runs, but it is not the one to look in"
    assert ubuntu.started == []


def test_a_person_can_have_it_looked_at_and_it_is_remembered(ubuntu):
    assert vllm.ENGINE.look()["path"] == "/home/me/vllm/bin/vllm"
    assert afterimage.ENGINE.look()["installed"] is False, "looked, and it is not there"
    assert ubuntu.started == ["docker-desktop", "Ubuntu"]
    _switch_off(ubuntu)
    assert vllm.ENGINE.detect()["path"] == "/home/me/vllm/bin/vllm"
    assert afterimage.ENGINE.detect()["installed"] is False
    assert ubuntu.started == [], "the answers of the last look are repeated while WSL is off"


def test_a_running_wsl_is_asked_afresh(ubuntu):
    vllm.ENGINE.look()
    ubuntu.programs = {}
    _switch_off(ubuntu)
    ubuntu.running.update({"docker-desktop", "Ubuntu"})
    wsl.read_again("wsl:running")
    assert vllm.ENGINE.detect()["installed"] is False, "removed inside WSL since the last look"
    assert ubuntu.started == []


def test_starting_a_model_looks_for_itself(ubuntu, monkeypatch):
    """A deployment whose engine nobody has looked for yet starts instead of being refused as not installed."""
    started = {}
    monkeypatch.setattr(wsl, "spawn", lambda name, cmd, *a, **k: started.update(cmd=cmd) or {"pid": 1, "pidfile": "/tmp/x"})
    vllm.ENGINE.launch({"id": "d", "engine": "vllm", "model": "org/model"}, 8100)
    assert started["cmd"][0] == "/home/me/vllm/bin/vllm" and "Ubuntu" in ubuntu.started
    ubuntu.programs = {}
    _switch_off(ubuntu)
    with pytest.raises(EngineError, match="not installed"):
        vllm.ENGINE.launch({"id": "d", "engine": "vllm", "model": "org/model"}, 8100)


def test_only_actions_send_commands_to_wsl():
    """``wsl.run`` starts WSL. Outside wsl.py it is for changes a person asked for, or for a start that is under way."""
    root = Path(localdeploy.__file__).parent
    for path in root.rglob("*.py"):
        if path.name == "wsl.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "wsl.run":
                keywords = {k.arg: ast.unparse(k.value) for k in node.keywords}
                starting = "llama-help" in ast.unparse(node)  # part of building a WSL deployment's start command
                assert starting or keywords.get("change") in ("True", "change"), f"{path.name}: use wsl.look to read"


def test_the_scheduler_tries_an_engine_nobody_has_looked_for(ubuntu, monkeypatch):
    from localdeploy.hub import config

    def launch(*args, **kwargs):
        raise EngineError("reached the launch")

    monkeypatch.setattr(vllm.ENGINE, "launch", launch, raising=False)
    dep = {"id": "d", "engine": "vllm", "model": "org/model", "kind": "chat", "settings": {}, "source": "hub"}
    monkeypatch.setattr(config, "deployments", lambda include_disabled_profiles=False: {"d": dep})
    with pytest.raises(EngineError, match="reached the launch"):
        scheduler.start("d")

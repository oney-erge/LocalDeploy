"""The output of the programs LocalDeploy starts, kept in files that do not grow without end."""
from __future__ import annotations

import subprocess
import sys

from localdeploy import utils
from localdeploy.hub import system


def _say(path, text):
    with utils.program_log(path) as log:
        subprocess.run([sys.executable, "-c", f"print({text!r})"], stdout=log, check=True)


def test_a_large_log_is_put_aside_and_only_one_old_one_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "LOG_BYTES", 30)
    path = tmp_path / "logs" / "qwen3.5-9b.log"
    _say(path, "first start")
    _say(path, "second start")
    assert path.read_text().split() == ["first", "start", "second", "start"]
    path.write_text("x" * 31)
    _say(path, "third start")
    path.write_text(path.read_text() + "y" * 31)
    _say(path, "fourth start")
    assert path.read_text().strip() == "fourth start"
    assert sorted(p.name for p in path.parent.iterdir()) == ["qwen3.5-9b.log", "qwen3.5-9b.old.log"]
    assert "third start" in (path.parent / "qwen3.5-9b.old.log").read_text()


def test_an_engine_starts_with_such_a_log(tmp_path, monkeypatch):
    monkeypatch.setattr(system, "ALLOW_CHANGES", True)
    monkeypatch.setattr(utils, "LOG_BYTES", 30)
    path = tmp_path / "engine.log"
    path.write_text("x" * 31)
    assert system.spawn([sys.executable, "-c", "pass"], path)
    assert path.with_suffix(".old.log").exists() and "-c pass" in path.read_text()

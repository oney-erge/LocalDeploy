"""Clients find the running gateway by what it wrote down, whatever its port and token; and LocalDeploy keeps its own files in
one home folder."""
from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path

import pytest

from localdeploy import cli, discovery
from localdeploy.hub import paths

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def listening(monkeypatch):
    """A local port that accepts connections, as a gateway's would."""
    for name in ("LOCALDEPLOY_URL", "API_TOKEN", "API_PORT", "API_HOST"):
        monkeypatch.delenv(name, raising=False)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        yield server.getsockname()[1]


def test_a_client_finds_the_gateway_on_any_port_until_it_ends(listening):
    assert discovery.connect() == ("http://127.0.0.1:8000", "", False)
    with discovery.announced("0.0.0.0", listening):
        assert discovery.connect() == (f"http://127.0.0.1:{listening}", "", True)
        assert discovery.running()["pid"] == os.getpid()
    assert not discovery.path().exists() and discovery.connect().found is False


def test_the_token_reaches_a_client_that_was_told_nothing(listening, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "s3cret")
    with discovery.announced("127.0.0.1", listening):
        monkeypatch.delenv("API_TOKEN")
        assert discovery.connect().token == "s3cret"
        assert "s3cret" not in discovery.path().read_text("utf-8"), "the file says where the token is, not what it is"
        if os.name == "posix":
            assert paths.token_file().stat().st_mode & 0o077 == 0


def test_the_home_folders_settings_answer_when_no_gateway_wrote_its_address(listening, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("API_PORT=8123\nAPI_TOKEN=from-env-file\n", encoding="utf-8")
    monkeypatch.setenv("LOCALDEPLOY_HOME", str(home))
    assert discovery.connect() == ("http://127.0.0.1:8123", "from-env-file", False)
    monkeypatch.setenv("LOCALDEPLOY_URL", "http://127.0.0.1:9000/")
    monkeypatch.setenv("API_TOKEN", "chosen")
    assert discovery.connect() == ("http://127.0.0.1:9000", "chosen", False)


def test_a_file_left_by_a_killed_gateway_is_not_believed(listening):
    with discovery.announced("127.0.0.1", listening):
        left = json.loads(discovery.path().read_text("utf-8"))
    for changed in ({"pid": 2**22 + 1}, {"process_started": 1.0}, {"url": "http://127.0.0.1:9"}):
        discovery.path().write_text(json.dumps({**left, **changed}), encoding="utf-8")
        assert discovery.running() is None, changed
    for broken in ("", "[]", "{}", "not json"):
        discovery.path().write_text(broken, encoding="utf-8")
        assert discovery.running() is None, broken


def test_the_first_of_two_gateways_keeps_the_place(listening):
    with discovery.announced("127.0.0.1", listening):
        first = discovery.path().read_text("utf-8")
        with discovery.announced("127.0.0.1", listening + 1):
            assert discovery.path().read_text("utf-8") == first
        assert discovery.running(), "the second one leaving does not take the first one's file"


def test_starting_twice_opens_the_running_one(listening, monkeypatch, capsys):
    """A second gateway took the next free port and managed the same models and state beside the first."""
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    with discovery.announced("127.0.0.1", listening):
        assert cli.main([]) == 0
        assert opened == [f"http://127.0.0.1:{listening}/ui"]
        assert "already running" in capsys.readouterr().out


def test_no_module_keeps_state_next_to_the_package():
    """In an install that folder is site-packages: logs, the Strata catalog and quality reports were written there, and
    lost with an upgrade."""
    allowed = {"utils.py", "hub/paths.py"}
    offenders = [f"{path.relative_to(ROOT / 'localdeploy').as_posix()}:{number}"
                 for path in sorted((ROOT / "localdeploy").rglob("*.py"))
                 if path.relative_to(ROOT / "localdeploy").as_posix() not in allowed
                 for number, line in enumerate(path.read_text("utf-8").splitlines(), 1)
                 if re.search(r"INSTALL_ROOT|APP_DIR\s*/", line) and "config.example.json" not in line]
    assert offenders == []


def test_files_an_earlier_version_left_in_the_package_folder_come_home_once(tmp_path, monkeypatch):
    package, home = tmp_path / "site-packages", tmp_path / "home"
    (package / "reports").mkdir(parents=True)
    (package / "strata_catalog.local.json").write_text("mine", encoding="utf-8")
    (package / "reports" / "quality-a-vs-b-1.json").write_text("{}", encoding="utf-8")
    (package / "reports" / "someone-elses.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "INSTALL_ROOT", package)
    monkeypatch.setenv("LOCALDEPLOY_HOME", str(home))
    paths.bring_files_home()
    assert (home / "strata_catalog.local.json").read_text("utf-8") == "mine"
    assert (home / "reports" / "quality-a-vs-b-1.json").is_file()
    assert (package / "reports" / "someone-elses.json").is_file()
    (package / "strata_catalog.local.json").write_text("old", encoding="utf-8")
    paths.bring_files_home()
    assert (home / "strata_catalog.local.json").read_text("utf-8") == "mine", "a file already at home is never replaced"

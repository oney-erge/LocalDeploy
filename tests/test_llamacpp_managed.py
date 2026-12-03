"""LocalDeploy starts, switches and stops chat models served by llama-server (``"managed": true`` profiles).

A managed profile is a deployment of the hub's llama.cpp engine, run by the one scheduler: these tests check the
profile-to-command mapping on the real engine, and the lifecycle rules (reuse, making room, restarts, request leases,
busy and failed stops) with a fake engine standing in for llama-server.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from localdeploy.backends import llamacpp, llamacpp_managed
from localdeploy.hub import config, scheduler, state, system
from localdeploy.hub.engines import EngineError, base as engine_base
from localdeploy.hub.engines import llamacpp as llamacpp_engine
from localdeploy.utils import BackendCallError

PROJECT = Path(__file__).resolve().parent.parent
GB = 1024**3


def _profile(tmp_path, name="qwen35_9b", **overrides) -> Dict[str, Any]:
    model = tmp_path / f"{name}.gguf"
    model.write_bytes(b"gguf")
    return {
        "name": name, "backend": "llamacpp", "managed": True, "enabled": True, "model_id": str(model),
        "context_limit": 16384, "flash_attention": True, "kv_cache_type_k": "q8_0", "kv_cache_type_v": "q8_0",
        "server_args": ["--reasoning", "off", "-fitt", "1024"], **overrides,
    }


def _write_profiles(tmp_path, monkeypatch, *profiles: Dict[str, Any]) -> Path:
    cfg = json.loads((PROJECT / "config.example.json").read_text(encoding="utf-8"))
    cfg["profiles"] = {p["name"]: p for p in profiles}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))
    return path


# --- the command ---------------------------------------------------------------------------------------------

HELP = """
-fa, --flash-attn [on|off|auto]
-ctk, -ctv
--fit [on|off]
--jinja
--cache-reuse N
--slot-save-path PATH
--metrics
--load-mode MODE
--spec-type TYPE
--device <dev1,dev2,..>
"""


def _command(tmp_path, monkeypatch, profile: Dict[str, Any]) -> List[str]:
    monkeypatch.setattr(llamacpp_engine, "find_server", lambda binary=None: Path(binary or "llama-server"))
    monkeypatch.setattr(llamacpp_engine, "server_help", lambda exe: HELP)
    engine = llamacpp_engine.LlamaCppEngine()
    monkeypatch.setattr(engine, "model_info", lambda dep: None)
    dep = config._profile_deployment(profile["name"], profile)
    return engine.command({**dep, "id": profile["name"]}, 18080)


def test_only_managed_llamacpp_profiles_are_started_by_localdeploy(tmp_path) -> None:
    assert llamacpp_managed.is_managed({"backend": "llamacpp", "managed": True})
    assert not llamacpp_managed.is_managed({"backend": "llamacpp"})
    assert not llamacpp_managed.is_managed({"backend": "ollama", "managed": True})
    # Only a managed profile becomes a llama.cpp deployment; any other llama.cpp profile is a server run by hand.
    assert config._profile_deployment("m", _profile(tmp_path, name="m"))["engine"] == "llamacpp"
    external = config._profile_deployment("e", _profile(tmp_path, name="e", managed=False))
    assert external["engine"] == "external" and external["settings"]["base_url"].endswith("/v1")


def test_the_command_passes_what_the_profile_sets(tmp_path, monkeypatch) -> None:
    cmd = _command(tmp_path, monkeypatch, _profile(tmp_path))

    assert cmd[0] == "llama-server" and cmd[cmd.index("--port") + 1] == "18080"
    assert cmd[cmd.index("-c") + 1] == "16384"
    assert cmd[cmd.index("-fa") + 1] == "on"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-ctv") + 1] == "q8_0"
    assert "-ngl" not in cmd  # llama.cpp's --fit places the layers when gpu_layers is unset
    assert cmd[cmd.index("-np") + 1] == "1"
    assert cmd[-4:] == ["--reasoning", "off", "-fitt", "1024"]


def test_a_silent_profile_keeps_llama_cpp_defaults(tmp_path, monkeypatch) -> None:
    profile = _profile(tmp_path)
    for key in ("flash_attention", "kv_cache_type_k", "kv_cache_type_v"):
        profile.pop(key)
    cmd = _command(tmp_path, monkeypatch, profile)
    assert cmd[cmd.index("-fa") + 1] == "auto" and "-ctk" not in cmd  # f16 KV cache, flash attention where supported


def test_gpu_layers_threads_and_memory_flags_are_mapped(tmp_path, monkeypatch) -> None:
    cmd = _command(tmp_path, monkeypatch, _profile(
        tmp_path, gpu_layers="all", threads=8, batch_size=512, ubatch_size=256, mmap=False, mlock=True,
        kv_cache_type_v="f16", server_args=["-np", "2"], server_path="C:/llama/llama-server.exe"))

    assert cmd[0] == str(Path("C:/llama/llama-server.exe"))
    assert cmd[cmd.index("-ngl") + 1] == "99" and cmd[cmd.index("-t") + 1] == "8"
    assert cmd[cmd.index("-b") + 1] == "512" and cmd[cmd.index("-ub") + 1] == "256"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-ctv") + 1] == "f16"
    assert "--no-mmap" in cmd and "--mlock" in cmd
    assert cmd.count("-np") == 1 and cmd[cmd.index("-np") + 1] == "2"  # the profile's own -np is kept, not doubled


def test_a_missing_model_file_is_named(tmp_path, monkeypatch) -> None:
    profile = _profile(tmp_path)
    profile["model_id"] = str(tmp_path / "gone.gguf")
    with pytest.raises(EngineError, match="Model file not found"):
        _command(tmp_path, monkeypatch, profile)


# --- the lifecycle, with a fake llama-server -----------------------------------------------------------------

class FakeLlamaServer(engine_base.Engine):
    """Stands in for the llama.cpp engine: every launch is a process with its own pid."""

    name = "llamacpp"
    title = "llama.cpp"
    kinds = ("chat", "embed", "rerank")
    managed_process = True
    default_ttl_minutes = 0

    def __init__(self) -> None:
        self.commands: List[str] = []
        self.alive: Dict[int, str] = {}
        self.next_pid = 4242
        self.fail_stop = False
        self.exit_on_start = False

    def detect(self):
        return {"installed": True}

    def model_present(self, dep):
        return True

    def model_info(self, dep):
        return {"tensor_bytes": 20 * GB, "expert_bytes": 0, "layers": 40, "kv_elems_per_token": 1024,
                "vocab_size": 150000, "embedding_length": 4096}

    def launch(self, dep, port, job=None):
        self.commands.append(dep["id"])
        pid = self.next_pid
        self.next_pid += 1
        if not self.exit_on_start:
            self.alive[pid] = dep["id"]
        return {"pid": pid, "port": port, "base_url": f"http://127.0.0.1:{port}"}

    def ready(self, dep, run):
        return run.get("pid") in self.alive

    def stop(self, dep, run):
        if self.fail_stop:
            raise EngineError(f"llama-server for '{dep['id']}' did not stop.")
        self.alive.pop(run.get("pid"), None)

    def footprint(self, dep, run):
        return {"vram_mb": 20 * 1024, "ram_mb": 100}

    def pid_of(self, dep_id: str) -> int:
        return next(pid for pid, name in self.alive.items() if name == dep_id)


@pytest.fixture()
def server(monkeypatch):
    fake = FakeLlamaServer()
    from localdeploy.hub import engines

    real = engines.registry
    monkeypatch.setattr(engines, "registry", lambda: {**real(), "llamacpp": fake})
    monkeypatch.setattr(system, "pid_alive", lambda pid: pid in fake.alive)
    monkeypatch.setattr(system, "find_free_port", lambda start, end, taken=(): 8100 + len(taken))
    monkeypatch.setattr(system, "kill_tree", lambda pid: fake.alive.pop(pid, None))
    # A 32 GB card with one 20 GB model loaded has no room for a second one.
    monkeypatch.setattr(system, "gpu_memory", lambda: {"total_mb": 32000, "used_mb": 2000 + 20480 * len(fake.alive),
                                                       "free_mb": 30000 - 20480 * len(fake.alive)})
    # Too little RAM to run a second model partly on the CPU, so a second model needs the first one's place.
    monkeypatch.setattr(system, "ram_memory", lambda: {"total_mb": 16000, "available_mb": 9000})
    monkeypatch.setattr(scheduler.time, "sleep", lambda seconds: None)
    yield fake
    llamacpp_managed.stop_all(force=True)
    scheduler._LEASES.clear()
    scheduler._UNCERTAIN.clear()


def _prepared(profile: Dict[str, Any], timeout: int = 5) -> Dict[str, Any]:
    return {"profile": profile, "model": profile["model_id"], "system_prompt": "", "prompt": "p", "temperature": 0.1,
            "top_p": 0.9, "max_output_tokens_used": 16, "timeout_seconds": timeout}


class Reply:
    ok = True
    status_code = 200

    def json(self):
        return {"choices": [{"message": {"content": "hi"}}]}


def test_the_first_request_starts_the_server_and_the_next_reuses_it(server, tmp_path, monkeypatch) -> None:
    profile = _profile(tmp_path)
    _write_profiles(tmp_path, monkeypatch, profile)

    first = llamacpp_managed.ensure("qwen35_9b", profile)
    second = llamacpp_managed.ensure("qwen35_9b", profile)

    assert first == second and first.startswith("http://127.0.0.1:")
    assert server.commands == ["qwen35_9b"]
    assert llamacpp_managed.status()["loaded"] == "qwen35_9b"


def test_asking_for_another_model_stops_the_first_when_there_is_no_room(server, tmp_path, monkeypatch) -> None:
    first, second = _profile(tmp_path), _profile(tmp_path, name="qwen3vl_8b")
    _write_profiles(tmp_path, monkeypatch, first, second)
    llamacpp_managed.ensure("qwen35_9b", first)
    llamacpp_managed.ensure("qwen3vl_8b", second)

    assert list(server.alive.values()) == ["qwen3vl_8b"]  # the 9B was stopped to make room
    assert llamacpp_managed.status()["loaded"] == "qwen3vl_8b"


def test_changed_settings_and_a_dead_server_both_start_fresh(server, tmp_path, monkeypatch) -> None:
    profile = _profile(tmp_path)
    _write_profiles(tmp_path, monkeypatch, profile)
    llamacpp_managed.ensure("qwen35_9b", profile)
    changed = {**profile, "context_limit": 32768}
    _write_profiles(tmp_path, monkeypatch, changed)
    llamacpp_managed.ensure("qwen35_9b", changed)
    assert len(server.commands) == 2 and len(server.alive) == 1

    server.alive.clear()  # it died
    llamacpp_managed.ensure("qwen35_9b", changed)
    assert len(server.commands) == 3


def test_a_server_that_exits_while_starting_reports_why(server, tmp_path, monkeypatch) -> None:
    profile = _profile(tmp_path)
    _write_profiles(tmp_path, monkeypatch, profile)
    server.exit_on_start = True
    with pytest.raises(BackendCallError, match="exited while starting"):
        llamacpp_managed.ensure("qwen35_9b", profile)


def test_a_chat_request_for_a_managed_profile_goes_to_the_server_localdeploy_started(server, tmp_path, monkeypatch) -> None:
    sent = {}
    monkeypatch.setattr(llamacpp.requests, "post", lambda url, json=None, timeout=None: sent.update(url=url) or Reply())
    profile = _profile(tmp_path)
    _write_profiles(tmp_path, monkeypatch, profile)

    assert llamacpp.call_llamacpp(_prepared(profile)) == "hi"
    assert sent["url"].startswith(llamacpp_managed.status()["server"]) and sent["url"].endswith("/v1/chat/completions")
    assert server.commands == ["qwen35_9b"]
    assert llamacpp_managed.status()["active_requests"] == 0


def test_active_request_blocks_switch_and_idle_stop_until_response(server, tmp_path, monkeypatch) -> None:
    entered, release = threading.Event(), threading.Event()
    errors: List[BaseException] = []

    def post(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)
        return Reply()

    monkeypatch.setattr(llamacpp.requests, "post", post)
    profile, other = _profile(tmp_path, idle_stop_seconds=1), _profile(tmp_path, name="other")
    _write_profiles(tmp_path, monkeypatch, profile, other)

    def call():
        try:
            assert llamacpp.call_llamacpp(_prepared(profile)) == "hi"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(BackendCallError, match="answering a request"):
            llamacpp_managed.ensure("other", other)
        assert scheduler.reap_idle(now=state.get_run("qwen35_9b")["last_used"] + 3600) == []
        assert list(server.alive.values()) == ["qwen35_9b"]
        assert llamacpp_managed.status()["active_requests"] == 1
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and errors == []
    assert llamacpp_managed.status()["active_requests"] == 0
    llamacpp_managed.ensure("other", other)
    assert list(server.alive.values()) == ["other"]


def test_timeout_keeps_server_from_being_reaped_or_switched(server, tmp_path, monkeypatch) -> None:
    def timeout(*_args, **_kwargs):
        raise requests.Timeout("response lost")

    monkeypatch.setattr(llamacpp.requests, "post", timeout)
    profile, other = _profile(tmp_path, idle_stop_seconds=1), _profile(tmp_path, name="other")
    _write_profiles(tmp_path, monkeypatch, profile, other)
    with pytest.raises(BackendCallError, match="timed out"):
        llamacpp.call_llamacpp(_prepared(profile, timeout=1))
    assert llamacpp_managed.status()["outcome_uncertain"] is True
    assert llamacpp_managed.stop_all() is False
    assert scheduler.reap_idle(now=state.get_run("qwen35_9b")["last_used"] + 3600) == []
    with pytest.raises(BackendCallError, match="answering a request"):
        llamacpp_managed.ensure("other", other)
    assert list(server.alive.values()) == ["qwen35_9b"]
    # Once it is gone (stopped by force, or it exited), its last request can no longer be running.
    assert llamacpp_managed.stop_all(force=True) == "qwen35_9b"
    assert not scheduler.busy("qwen35_9b")


def test_failed_process_stop_does_not_forget_the_still_running_owner(server, tmp_path, monkeypatch) -> None:
    first, second = _profile(tmp_path, name="first"), _profile(tmp_path, name="second")
    _write_profiles(tmp_path, monkeypatch, first, second)
    llamacpp_managed.ensure("first", first)
    server.fail_stop = True
    with pytest.raises(BackendCallError, match="did not stop"):
        llamacpp_managed.ensure("second", second)
    assert llamacpp_managed.status()["loaded"] == "first"
    assert server.commands == ["first"]
    server.fail_stop = False


def test_native_controls_use_the_managed_owner_without_stopping_a_different_profile(server, tmp_path, monkeypatch):
    from localdeploy.control import models

    profiles = {"first": _profile(tmp_path, name="first"), "other": _profile(tmp_path, name="other")}
    _write_profiles(tmp_path, monkeypatch, *profiles.values())
    monkeypatch.setattr(models, "_resolve_target", lambda name, _model, _backend: ("llamacpp", profiles[name]["model_id"], profiles[name]))

    served = models.models_serve(models.ServeRequest(profile="first"))
    assert served["success"] and served["status"] == "ready"
    wrong_stop = models.models_stop(models.StopRequest(profile="other"))
    assert not wrong_stop["success"]
    assert list(server.alive.values()) == ["first"]
    stopped = models.models_stop(models.StopRequest(profile="first"))
    assert stopped["success"] and stopped["confirmed"]
    assert server.alive == {}

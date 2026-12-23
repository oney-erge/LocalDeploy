"""What agents may change: the rules, the user's answer, and what is shown before it."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api_server
from localdeploy import jobs
from localdeploy.hub import approvals, config, getrun, scheduler, state
from localdeploy.hub.engines import llamacpp, ollama

from tests.waiting import ended


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A gateway with one running and one stopped model; starting and stopping only take notes."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"profiles": {}, "hub": {
        "deployments": {"chat-8b": {"engine": "ollama", "model": "qwen3:8b", "kind": "chat"},
                        "coder-4b": {"engine": "llamacpp", "model": "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf", "kind": "chat"}},
        "names": {"local/chat": "chat-8b", "local/coder": "coder-4b"}}}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("LOCALDEPLOY_MCP_ALLOW_CHANGES", raising=False)
    monkeypatch.setattr(approvals, "_REQUESTS", {})
    done = []
    running = {"chat-8b"}
    monkeypatch.setattr(scheduler, "is_running", lambda dep_id: dep_id in running)
    client = TestClient(api_server.app)
    client.stops = ["chat-8b"]  # what has to go for a model that starts
    monkeypatch.setattr(scheduler, "plan", lambda dep, estimate=None: {"fits": True, "evict": [{"dep_id": d} for d in client.stops], "reason": ""})
    monkeypatch.setattr(approvals.recommender, "header_for", lambda ref: None)
    monkeypatch.setattr(llamacpp, "find_server", lambda *_: Path("llama-server"))
    monkeypatch.setattr(scheduler, "stop", lambda dep_id, reason: done.append(("stop", dep_id)) or running.discard(dep_id) or {"stopped": dep_id})
    monkeypatch.setattr(scheduler, "start", lambda dep_id, job=None, reason="": done.append(("start", dep_id)) or {"dep_id": dep_id})

    def ask(change, reason="Because.", **params):
        return client.post("/hub/agents/requests", json={"change": change, "params": params, "reason": reason}).json()

    def answer(request, **body):
        return client.post(f"/hub/agents/requests/{request['id']}/answer", json=body).json()

    client.ask, client.answer, client.done, client.running = ask, answer, done, running
    return client


def test_a_change_waits_until_the_user_allows_it(here):
    asked = here.ask("stop_model", name="local/chat", reason="Frees\n memory for the bigger one.")["request"]
    assert asked["state"] == "waiting" and here.done == []
    assert asked["title"] == "Stop local/chat"
    assert asked["facts"] == ["qwen3:8b on Ollama", "Apps that use local/chat wait for it to load again"]
    assert asked["reason"] == "Frees memory for the bigger one." and "params" not in asked and "run" not in asked
    shown = here.get("/hub/agents").json()
    assert [request["id"] for request in shown["waiting"]] == [asked["id"]]

    allowed = here.answer(asked, allow=True)["request"]
    assert here.done == [("stop", "chat-8b")] and allowed["state"] == "allowed" and allowed["result"]["stopped"] == "chat-8b"
    assert here.get("/hub/agents").json()["waiting"] == []
    # The first answer counts: a second click, or another window, changes nothing.
    for body in ({"allow": True}, {"allow": False}):
        again = here.answer(asked, **body)
        assert not again["success"] and "answered already" in again["error"]
    assert here.done == [("stop", "chat-8b")]
    assert any(event["message"] == "Stop local/chat: allowed" for event in state.events(5))


def test_a_refused_change_never_happens(here):
    asked = here.ask("start_model", name="local/coder")["request"]
    assert asked["facts"] == ["Qwen3.5-4B-Q4_K_M on llama.cpp", "Stops chat-8b to make room"]
    assert here.answer(asked, allow=False)["request"]["state"] == "declined"
    assert here.get(f"/hub/agents/requests/{asked['id']}").json()["request"]["state"] == "declined" and here.done == []


def test_what_is_allowed_is_what_was_shown(here):
    """The name is pointed at another model while the request waits: the one that was shown is stopped."""
    asked = here.ask("stop_model", name="local/chat")["request"]
    config.set_name("local/chat", "coder-4b")
    here.answer(asked, allow=True)
    assert here.done == [("stop", "chat-8b")]


def test_always_allow_becomes_the_rule_for_that_kind_only(here):
    here.answer(here.ask("stop_model", name="local/chat")["request"], allow=True, always=True)
    rules = {entry["change"]: entry["rule"] for entry in here.get("/hub/agents").json()["rules"]}
    assert rules == {"get_and_run": "ask", "start_model": "ask", "stop_model": "allow"}
    here.running.add("chat-8b")
    now = here.ask("stop_model", name="local/chat")["request"]
    assert now["state"] == "allowed" and now["result"]["stopped"] == "chat-8b"
    assert here.ask("start_model", name="local/coder")["request"]["state"] == "waiting"


def test_never_is_told_to_the_agent_and_asks_nobody(here):
    assert here.post("/hub/agents/rules", json={"change": "get_and_run", "rule": "never"}).json()["success"]
    refused = here.ask("get_and_run", ref="qwen3:4b", engine="ollama")
    assert not refused["success"] and "never" in refused["error"] and here.get("/hub/agents").json()["waiting"] == []
    assert not here.post("/hub/agents/rules", json={"change": "get_and_run", "rule": "maybe"}).json()["success"]


def test_the_environment_allows_what_has_no_rule_of_its_own(here, monkeypatch):
    approvals.set_rule("start_model", "ask")
    monkeypatch.setenv("LOCALDEPLOY_MCP_ALLOW_CHANGES", "true")
    assert approvals.rules() == {"get_and_run": "allow", "start_model": "ask", "stop_model": "allow"}
    monkeypatch.delenv("LOCALDEPLOY_MCP_ALLOW_CHANGES")
    assert approvals.rules(trusted=True)["stop_model"] == "allow" and approvals.rules()["stop_model"] == "ask"


def test_the_same_request_is_shown_once_and_a_loop_cannot_fill_the_page(here, monkeypatch):
    first = here.ask("stop_model", name="local/chat")["request"]
    assert here.ask("stop_model", name="chat-8b")["request"]["id"] == first["id"]
    monkeypatch.setattr(approvals, "MAX_WAITING", 1)
    assert "Too many requests" in here.ask("start_model", name="local/coder")["error"]


def test_a_request_that_could_not_work_is_refused_before_anyone_is_asked(here, monkeypatch):
    here.running.clear()
    assert "is not running" in here.ask("stop_model", name="local/chat")["error"]
    here.running.add("coder-4b")
    assert "is running already" in here.ask("start_model", name="local/coder")["error"]
    here.running.clear()
    monkeypatch.setattr(scheduler, "plan", lambda dep, estimate=None: {"fits": False, "evict": [], "reason": "Not enough memory."})
    assert here.ask("start_model", name="local/coder")["error"] == "Not enough memory."
    assert "Unknown deployment" in here.ask("start_model", name="local/nothing")["error"]
    assert "Name the model" in here.ask("get_and_run", engine="ollama")["error"]
    assert "Agents can ask for" in here.ask("delete_everything")["error"]
    assert here.get("/hub/agents").json()["waiting"] == []


def test_a_download_shows_its_size_its_source_and_the_name_it_takes(here, monkeypatch):
    files = {"repo": "unsloth/Qwen3-8B-GGUF", "files": [{"path": "Qwen3-8B-Q4_K_M.gguf", "size": 5_030_000_000}], "projector": None}
    monkeypatch.setattr(getrun, "plan", lambda ref, engine, use_case: {"download": {"kind": "hf", "ref": ref, "spec": files},
                                                                       "deployment": {"engine": engine, "model": ref, "kind": "chat"}})
    monkeypatch.setattr(approvals.recommender, "header_for", lambda ref: {"params_b": 8})
    monkeypatch.setattr(approvals.estimator, "estimate_remote", lambda info, context, **_: {"vram_mb": 6000, "ram_mb": 500})
    ran = []
    monkeypatch.setattr(getrun, "get_and_run", lambda job, ref, engine, use_case, name, *rest: ran.append((ref, engine, use_case, name, rest)) or {"names": [name]})
    asked = here.ask("get_and_run", ref="hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", engine="llamacpp", use_case="coding", name="local/coder",
                     use_reserve=True)["request"]  # not something an agent may choose: it would not be shown
    assert asked["title"] == "Download and start Qwen3-8B-Q4_K_M"
    assert asked["facts"] == ["Downloads 5.0 GB from unsloth/Qwen3-8B-GGUF on Hugging Face", "Runs on llama.cpp", "Stops chat-8b to make room",
                              "Requests for local/coder go to it instead of Qwen3.5-4B-Q4_K_M"]
    ended(here.answer(asked, allow=True)["request"]["result"]["job"]["id"])
    assert ran[0][:4] == ("hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", "llamacpp", "coding", "local/coder") and True not in ran[0][4][:2]
    assert here.get(f"/hub/agents/requests/{asked['id']}").json()["request"]["result"]["job"]["state"] == "done"


@pytest.mark.parametrize("ref, title, source", [
    ("ollama:llama3.2:1b", "llama3.2:1b", "the Ollama library"),
    ("someone/llama3.2", "someone/llama3.2", "someone's models in the Ollama library"),
    ("hf.co/other/Llama-3.2-GGUF:Q4_K_M", "hf.co/other/Llama-3.2-GGUF:Q4_K_M", "other/Llama-3.2-GGUF on Hugging Face"),
    ("ollama:models.example.com/x/llama3.2", "models.example.com/x/llama3.2", "models.example.com, which is not the Ollama library"),
])
def test_a_download_names_whose_model_it_is(here, monkeypatch, ref, title, source):
    """Every source but Hugging Face files was called "the Ollama library", and the owner's name was left out."""
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: False)
    monkeypatch.setattr(scheduler, "residents", lambda: [{"dep_id": "chat-8b"}])
    asked = here.ask("get_and_run", ref=ref, engine="ollama")["request"]
    assert asked["title"] == f"Download and start {title}"
    assert asked["facts"][0] == f"Downloads a model of unknown size from {source}"
    assert "May stop chat-8b to make room: how much memory it takes is not known yet" in asked["facts"]


def test_a_model_that_is_here_still_says_what_stops_and_what_is_installed(here, monkeypatch):
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: True)
    monkeypatch.setattr(llamacpp, "find_server", lambda *_: None)
    asked = here.ask("get_and_run", ref="ollama:gemma3:4b", engine="llamacpp")["request"]
    assert asked["title"] == "Start gemma3:4b"
    assert asked["facts"] == ["The model is already on this computer", "Runs on llama.cpp, which is downloaded and installed first",
                              "Stops chat-8b to make room", "Programs reach it as local/ollama-gemma3-4b"]


@pytest.mark.parametrize("name, before", [("my-profile", "gemma3:4b"), ("coder-4b", "Qwen3.5-4B-Q4_K_M"), ("local/tag", "qwen3:14b"),
                                          ("local/chat", "qwen3:8b"), ("mistral:7b", "mistral:7b"), ("gpt-4o", None)])
def test_taking_over_any_kind_of_name_is_said(here, monkeypatch, name, before):
    config.save_hub(lambda hub, cfg: (cfg["profiles"].update({"my-profile": {"backend": "ollama", "model_id": "gemma3:4b", "enabled": True}}),
                                      hub["names"].update({"local/tag": "ollama:qwen3:14b"})))
    monkeypatch.setattr(getrun, "_installed_ollama", lambda tag: True)
    monkeypatch.setattr(ollama, "installed", lambda tag: tag == "mistral:7b")
    facts = here.ask("get_and_run", ref="ollama:llama3.2:1b", engine="ollama", name=name)["request"]["facts"]
    assert (f"Requests for {name} go to it instead of {before}" if before else f"Programs reach it as {name}") in facts


def test_an_answer_to_an_outdated_card_does_nothing(here):
    """More memory was free when the agent asked: meanwhile the start would stop a model, and the card must say so."""
    here.stops = []
    asked = here.ask("start_model", name="local/coder")["request"]
    assert asked["facts"] == ["Qwen3.5-4B-Q4_K_M on llama.cpp"]
    here.stops = ["chat-8b"]
    late = here.answer(asked, allow=True, always=True, seen=asked["facts"])
    assert not late["success"] and "has changed" in late["error"] and here.done == [] and approvals.rules()["start_model"] == "ask"
    shown = here.get("/hub/agents").json()["waiting"][0]
    assert shown["facts"][-1] == "Stops chat-8b to make room"
    assert here.answer(shown, allow=True, seen=shown["facts"])["request"]["state"] == "allowed" and here.done == [("start", "coder-4b")]


def test_a_late_always_does_not_become_the_rule(here):
    asked = here.ask("stop_model", name="local/chat")["request"]
    here.answer(asked, allow=False)
    assert "answered already" in here.answer(asked, allow=True, always=True)["error"] and approvals.rules()["stop_model"] == "ask"


def test_a_waiting_request_is_carried_out_once_its_kind_is_always_allowed(here):
    asked = here.ask("stop_model", name="local/chat")["request"]
    approvals.set_rule("stop_model", "allow")
    again = here.ask("stop_model", name="local/chat")["request"]
    assert again["id"] == asked["id"] and again["state"] == "allowed" and here.done == [("stop", "chat-8b")]


def test_nobody_answers_a_question_from_long_ago(here, monkeypatch):
    asked = here.ask("stop_model", name="local/chat")["request"]
    monkeypatch.setattr(approvals, "WAITS_S", -1)
    assert here.get("/hub/agents").json()["waiting"] == [] and "too old" in here.answer(asked, allow=True)["error"] and here.done == []
    assert here.get(f"/hub/agents/requests/{asked['id']}").json()["request"]["state"] == "expired"


def test_how_a_job_ended_is_known_after_the_list_of_jobs_forgot_it(here, monkeypatch):
    asked = here.answer(here.ask("start_model", name="local/coder")["request"], allow=True)["request"]
    ended(asked["result"]["job"]["id"])
    monkeypatch.setattr(jobs, "_JOBS", {})
    assert here.get(f"/hub/agents/requests/{asked['id']}").json()["request"]["result"]["job"]["state"] == "done"


def test_a_failure_is_told_to_both(here, monkeypatch):
    def busy(dep_id, reason):
        raise scheduler.Busy("chat-8b is answering a request")

    monkeypatch.setattr(scheduler, "stop", busy)
    asked = here.ask("stop_model", name="local/chat")["request"]
    told = here.answer(asked, allow=True)["request"]
    assert told["state"] == "allowed" and told["result"] == {"success": False, "error": "chat-8b is answering a request"}


def test_two_answers_at_once_carry_the_change_out_once(here):
    asked = here.ask("stop_model", name="local/chat")["request"]
    gate, answers = threading.Barrier(8), []

    def click():
        gate.wait()
        try:
            answers.append(approvals.answer(asked["id"], True)["state"])
        except ValueError:
            answers.append("late")

    threads = [threading.Thread(target=click) for _ in range(8)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert sorted(answers) == ["allowed"] + ["late"] * 7 and here.done == [("stop", "chat-8b")]


def test_an_agent_gets_its_answer_through_the_gateways_own_endpoint(here, monkeypatch):
    """The whole way: the tool call at /mcp waits, the user allows it in the UI, and the agent reads the result."""
    pytest.importorskip("mcp")
    with TestClient(api_server.app, base_url="http://127.0.0.1:8000") as client:
        def user():
            while not (waiting := client.get("/hub/agents").json()["waiting"]):
                time.sleep(0.02)
            client.post(f"/hub/agents/requests/{waiting[0]['id']}/answer", json={"allow": True})

        thread = threading.Thread(target=user)
        thread.start()
        result = client.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "stop_model", "arguments": {"name": "local/chat", "reason": "You asked."}}}).json()["result"]
        thread.join()
    assert not result.get("isError") and "chat-8b" in json.dumps(result) and here.done == [("stop", "chat-8b")]

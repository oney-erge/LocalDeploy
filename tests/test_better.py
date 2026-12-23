"""Is there something better than the model behind a name? Found, tried on the same questions, judged, switched, undone.

The models are two deployments of a real local HTTP server, so what is checked is what an engine receives.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localdeploy import jobs
from localdeploy.hub import better, config, getrun, gguf, library, quality, quickcheck, recommender, scheduler, state
from localdeploy.hub.engines import settings_hash

PROJECT = Path(__file__).resolve().parent.parent
PICTURE = [{"type": "text", "text": "What color is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]


@pytest.fixture
def server(tmp_path, monkeypatch):
    """``server.says[model]`` answers a question; ``server.asked`` holds every request body."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self._send(200, "application/json", json.dumps({"data": [{"id": m} for m in running.says]}))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            running.asked.append(body)
            answer = running.says[body["model"]](body["messages"][-1]["content"])
            if answer is None:
                return self._send(500, "application/json", '{"error": "out of memory"}')
            words = [{"choices": [{"delta": {"content": w}}]} for w in answer.split(" ")]
            done = {"choices": [], "usage": {"completion_tokens": 40, "prompt_tokens": 5}}
            self._send(200, "text/event-stream", "".join(f"data: {json.dumps(e)}\n\n" for e in [*words, done]) + "data: [DONE]\n\n")

        def _send(self, status, kind, text):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(text.encode())

    running = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    running.says, running.asked = {"old": lambda q: "old", "new": lambda q: "new"}, []
    threading.Thread(target=running.serve_forever, daemon=True).start()
    where = {"base_url": f"http://127.0.0.1:{running.server_port}/v1"}
    cfg = json.loads((PROJECT / "config.example.json").read_text(encoding="utf-8"))
    cfg["hub"] = {"deployments": {
        "old-dep": {"engine": "external", "model": "old", "settings": where},
        "new-dep": {"engine": "external", "model": "new", "settings": where},
        "finder": {"engine": "external", "model": "e", "kind": "embed", "settings": where},
    }, "names": {"local/coder": "old-dep", "local/embed": "finder"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(path))
    yield running
    running.shutdown()
    running.server_close()


@pytest.fixture
def client(server):
    import api_server

    return TestClient(api_server.app, client=("127.0.0.1", 50000))


def _tried(client, **wanted) -> dict:
    job = client.post("/hub/better/try", json={"name": "local/coder", "deployment": "new-dep", **wanted}).json()["job"]
    for _ in range(200):
        job = client.get(f"/hub/jobs/{job['id']}").json()["job"]
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.02)
    return job


# --- the whole way --------------------------------------------------------------------------------------------------

def test_try_judge_switch_and_go_back(client, server):
    for question in ({"content": "Capital of Italy?", "expect": "rome"}, {"content": "Write a haiku."}, {"content": PICTURE}):
        assert client.post("/hub/questions", json={"name": "local/coder", **question}).json()["success"]
    server.says = {"old": lambda q: "It is Milan", "new": lambda q: "It is ROME."}

    job = _tried(client)
    assert job["state"] == "done", job["error"]
    trial = job["result"]["trial"]
    assert config.names()["local/coder"] == "old-dep", "trying a model must not change what apps get"
    assert [r["graded"] for r in trial["rows"]] == [True, False, False]
    assert (trial["rows"][0]["current"]["score"], trial["rows"][0]["candidate"]["score"]) == (0.0, 1.0)
    assert trial["summary"]["open"] == 2 and trial["in_use"] == "current" and trial["own_questions"]
    asked = [(b["model"], b["messages"][-1]["content"]) for b in server.asked]
    assert asked[2] == ("old", PICTURE) and asked[5] == ("new", PICTURE), "both see the picture, one model after the other"

    for row in (1, 2):
        judged = client.post("/hub/better/judge", json={"name": "local/coder", "at": trial["at"], "row": row, "choice": "candidate"}).json()
        assert judged["success"], judged
    assert judged["trial"]["summary"]["candidate"] == 3 and judged["trial"]["summary"]["open"] == 0

    assert client.post("/hub/names", json={"name": "local/coder", "deployment": "new-dep"}).json()["success"]
    assert client.get("/hub/better/last", params={"name": "local/coder"}).json()["trial"]["in_use"] == "candidate"
    assert client.get("/hub/deployments").json()["names_before"] == {"local/coder": "old-dep"}
    assert client.post("/hub/names/undo", json={"name": "local/coder"}).json()["deployment"] == "old-dep"
    assert config.names()["local/coder"] == "old-dep"
    assert client.post("/hub/names/undo", json={"name": "local/coder"}).json()["deployment"] == "new-dep", "going back can be undone"


def test_both_models_are_asked_alike_and_told_not_to_think(client, server):
    _tried(client)
    by_model = {m: [{k: v for k, v in b.items() if k != "model"} for b in server.asked if b["model"] == m] for m in ("old", "new")}
    assert by_model["old"] == by_model["new"] and len(by_model["old"]) == better.BUILT_IN_QUESTIONS
    assert all(b["temperature"] == 0 and b["chat_template_kwargs"] == {"enable_thinking": False} for b in server.asked)


def test_a_question_that_fails_counts_against_its_model_and_says_why(client, server):
    client.post("/hub/questions", json={"name": "local/coder", "content": "2+2?", "expect": "4"})
    server.says = {"old": lambda q: "4", "new": lambda q: None}
    row = _tried(client)["result"]["trial"]["rows"][0]
    assert row["candidate"]["score"] == 0.0 and "out of memory" in row["candidate"]["error"]


def test_an_answer_never_lands_on_a_newer_comparison(client, server):
    client.post("/hub/questions", json={"name": "local/coder", "content": "Write a haiku."})
    first = _tried(client)["result"]["trial"]["at"]
    _tried(client)
    late = client.post("/hub/better/judge", json={"name": "local/coder", "at": first, "row": 0, "choice": "current"}).json()
    assert not late["success"] and "newer comparison" in late["error"]
    assert state.trial("local/coder")["rows"][0]["choice"] is None


def test_a_graded_question_is_not_judged_by_hand(client, server):
    at = _tried(client)["result"]["trial"]["at"]
    assert not client.post("/hub/better/judge", json={"name": "local/coder", "at": at, "row": 0, "choice": "candidate"}).json()["success"]


def test_what_cannot_be_compared_is_refused_in_plain_words(client, server):
    assert "uses that model already" in _tried(client, deployment="old-dep")["error"]
    assert "Only chat models" in _tried(client, name="local/embed")["error"]
    assert "have no images" in _tried(client, use_case="vision")["error"]
    assert "Unknown deployment" in client.get("/hub/better", params={"name": "local/typo"}).json()["error"]


# --- a model that is not set up yet ---------------------------------------------------------------------------------

def _prepares(monkeypatch, server, model: str) -> None:
    def prepare(job, ref, engine, use_case, context):
        config.upsert_deployment("fresh", {"engine": "external", "model": model, "settings": {"base_url": f"http://127.0.0.1:{server.server_port}/v1"}})
        return {"deployment": "fresh", "new": True}

    monkeypatch.setattr(getrun, "prepare", prepare)


def test_a_model_that_could_not_be_tried_leaves_nothing_behind(client, server, monkeypatch):
    _prepares(monkeypatch, server, "new")
    real = scheduler.lease

    def no_room(dep_id, reason="request"):
        if dep_id == "fresh":
            raise scheduler.NoRoom("It needs 4 GB more.")
        return real(dep_id, reason)

    monkeypatch.setattr(quickcheck.scheduler, "lease", no_room)
    job = _tried(client, deployment=None, ref="hf:a/b/new.gguf", engine="llamacpp")
    assert job["state"] == "failed" and "4 GB more" in job["error"]
    assert "fresh" not in config.deployments() and config.names()["local/coder"] == "old-dep"
    assert state.trial("local/coder") is None


def test_a_model_that_is_set_up_already_is_used_as_it_is(client, server, monkeypatch):
    monkeypatch.setattr(getrun, "prepare", lambda *a: pytest.fail("set up a second time"))
    trial = _tried(client, deployment=None, ref="new", engine="external")["result"]["trial"]
    assert trial["candidate"]["deployment"] == "new-dep" and not trial["candidate"]["new"]


def test_two_files_whose_names_shorten_alike_get_two_deployments():
    long = "hf:org/repo/Some-Very-Long-Model-Name-Instruct-2607-Preview-{}.gguf"
    first = getrun._id_for(long.format("Q4_K_M"), "llamacpp", {})  # noqa: SLF001
    known = {first: {"model": long.format("Q4_K_M")}}
    assert getrun._id_for(long.format("Q4_K_M"), "llamacpp", known) == first  # noqa: SLF001
    assert getrun._id_for(long.format("Q8_0"), "llamacpp", known) not in known  # noqa: SLF001


# --- what else would run here ---------------------------------------------------------------------------------------

def _card(key: str, rank: int | None, size_gb: float, params: float) -> dict:
    return {"id": f"curated:{key}", "source": "curated", "key": key, "name": key, "rank": {"coding": rank} if rank else {}, "params_b": params,
            "use_cases": ["coding"], "variants": [{"ref": f"{key}:latest", "engine": "ollama", "quant": "Q4_K_M", "size_bytes": int(size_gb * 1e9)}]}


@pytest.fixture
def ranking(monkeypatch):
    machine = {"gpu": "RTX", "vram_mb": 24000, "ram_mb": 64000, "unified_memory": False, "vram_available_mb": 22000, "ram_available_mb": 40000,
               "vram_reserve_mb": 1536, "ram_reserve_mb": 6144, "ollama_installed": True, "bandwidth_gbs": 900, "wsl": False}
    monkeypatch.setattr(recommender, "hardware", lambda: dict(machine))
    monkeypatch.setattr(recommender, "_installed_refs", dict)
    monkeypatch.setattr(recommender, "_installed_cards", lambda use_case, known: [])
    monkeypatch.setattr(recommender.curated_source, "for_use_case", lambda use_case: [_card("best", 1, 6, 9), _card("fair", 6, 5, 8), _card("weak", 12, 2, 3)])


def test_the_current_model_is_ranked_with_the_others(server, ranking):
    config.upsert_deployment("mine", {"engine": "ollama", "model": "fair"})
    config.set_name("local/coder", "mine")
    found = better.find("local/coder", online=False)
    assert found["use_case"] == "coding" and found["current"]["variant"]["ref"] == "fair:latest"
    assert [(p["variant"]["ref"], p["ahead"]) for p in found["candidates"]] == [("best:latest", True), ("weak:latest", False)]
    assert "ranks best above" in found["message"]

    config.upsert_deployment("mine", {"engine": "ollama", "model": "best:latest"})
    found = better.find("local/coder", online=False)
    assert "already uses the model LocalDeploy ranks first" in found["message"] and not any(p["ahead"] for p in found["candidates"])


@pytest.mark.parametrize("ref", ["qwen3.5:9b", "ollama:qwen3.5:9b-q8_0", "Qwen3.5 9B (MoE)", "hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_M.gguf",
                                 r"D:\models\Qwen3.5-9B-Q5_K_M.gguf", "/models/Qwen3.5-9B-BF16-00001-of-00002.gguf"])
def test_a_model_has_one_name_however_it_is_packaged(ref):
    assert gguf.model_name(ref) == "qwen3-5-9b"


def test_a_file_of_the_users_is_the_listed_model_it_holds(server, ranking, monkeypatch, tmp_path):
    """Set up by its path, in a folder LocalDeploy does not list: still "best", so "best" is not offered as something better."""
    file = tmp_path / "elsewhere" / "Best-Q5_K_M.gguf"
    file.parent.mkdir()
    file.write_bytes(b"x" * 1000)
    header = {"arch": "llama", "quant": "Q5_K_M", "params_b": 9.0, "context_length": 32768, "layers": 32, "tensor_bytes": 6 * 10**9,
              "expert_bytes": 0, "kv_elems_per_token": 8192, "embedding_length": 4096, "vocab_size": 32000, "layer_bytes": []}
    monkeypatch.setattr(gguf, "read_cached", lambda path: dict(header))
    monkeypatch.setattr(library, "items", lambda **options: [])
    config.upsert_deployment("mine", {"engine": "llamacpp", "model": str(file)})
    config.set_name("local/coder", "mine")
    state.record("mine", settings_hash(config.get_deployment("mine")), "quick_decode_tps", 77.0)
    found = better.find("local/coder", online=False)
    assert found["model"] == "Best-Q5_K_M" and found["current"]["model"]["name"] == "best" and found["current"]["measured_tps"] == 77.0
    assert [p["variant"]["ref"] for p in found["candidates"]] == ["fair:latest", "weak:latest"]


def test_a_model_nobody_lists_is_not_ranked_but_can_be_compared(server, ranking):
    found = better.find("local/coder", online=False)
    assert found["current"] is None and found["candidates"][0]["ahead"] is None and "knows too little" in found["message"]


# --- what the numbers say -------------------------------------------------------------------------------------------

def _trial(*results: str, now: dict | None = None, new: dict | None = None) -> dict:
    scores = {"+": (0.0, 1.0), "-": (1.0, 0.0), "=": (1.0, 1.0)}
    rows = [{"graded": r != "?", "choice": None, "current": {"score": scores.get(r, (None,))[0]}, "candidate": {"score": scores.get(r, (0, None))[1]}}
            for r in results]
    return {"rows": rows, "current": now or {}, "candidate": new or {}}


@pytest.mark.parametrize("results, verdict", [("++++==", "candidate"), ("----", "current"), ("+++-", "unsure"), ("++", "unsure"), ("====", "unsure"), ("??", "open")])
def test_a_few_questions_only_decide_a_clear_difference(results, verdict):
    assert better.summary(_trial(*results))["verdict"] == verdict


def test_the_summary_reads_as_a_sentence():
    faster = _trial(*"++++=-", now={"tps": 40, "vram_mb": 5000, "ram_mb": 900}, new={"tps": 60, "vram_mb": 7048, "ram_mb": 1000})
    assert better.summary(faster)["message"] == (
        "The new model was better on 4 of 6 questions and worse on 1. That is not enough to be sure; add more questions of your own. "
        "It writes 1.5 times as fast and uses 2.0 GB more GPU memory.")
    assert better.summary(_trial("=", now={"tps": 40}, new={"tps": 20}))["message"] == (
        "Both did equally well on 1 question. The new model writes at 50% of the speed.")


# --- names remember, whoever changes them ---------------------------------------------------------------------------

def test_every_way_of_changing_a_name_can_be_undone(server):
    config.save_hub(lambda hub, cfg: hub["names"].update({"local/coder": "new-dep"}))
    assert config.names_before() == {"local/coder": "old-dep"}
    config.set_name("local/other", "new-dep")
    assert "local/other" not in config.names_before(), "a new name has nothing to go back to"
    config.set_name("local/coder", None)
    with pytest.raises(Exception, match="nothing to go back to"):
        config.restore_name("local/coder")


def test_going_back_is_not_offered_to_a_deployment_that_is_gone(server):
    config.set_name("local/coder", "new-dep")
    config.delete_deployment("old-dep")
    assert config.names_before() == {}


# --- the loop every comparison shares -------------------------------------------------------------------------------

def test_quality_and_compare_ask_one_model_at_a_time(server, tmp_path):
    job = jobs.Job("test", "test")
    report = quality.run(job, "old-dep", "new-dep", limit=3)
    assert [b["model"] for b in server.asked] == ["old"] * 3 + ["new"] * 3, "going back and forth loads two large models again for every question"
    assert report["tests"] == 3 and Path(report["report_path"]).is_file()
    found = quality.compare(job, ["old-dep", "new-dep"], prompts=["hello"])
    assert found["results"]["new-dep"]["answers"] == ["new"] and found["summary"][0]["score"] is None


def test_a_comparison_can_be_cancelled_between_words(server):
    job = jobs.Job("test", "test")
    server.says["old"] = lambda q: job.cancel_event.set() or "word " * 50
    with pytest.raises(jobs.JobCancelled):
        quality.ask_all(job, ["old-dep"], [quality.Question("hi")])
    assert not scheduler.busy("old-dep")

"""The command line: every command against a real local server, in text and as JSON, with failures a person can read."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localdeploy import terminal

PICK = {"rank": 1, "variant": {"ref": "qwen3.5:4b"}, "engine": "ollama", "reason": "Fits.", "fits_now": True}
BLOCKED = {**PICK, "variant": {"ref": "big:9b"}, "fits_now": False, "reason": "Needs 2.0 GB more GPU memory (blender holds 3.2 GB)."}
_SIDE = {"score": 1.0, "text": "Yes."}
TRIAL = {"at": 1.0, "name": "local/coder", "in_use": "current", "current": {"deployment": "coder"}, "candidate": {"deployment": "other"},
         "rows": [{"title": "", "question": "Capital of Italy?", "graded": True, "choice": None, "current": {**_SIDE, "score": 0.0}, "candidate": _SIDE},
                  {"title": "", "question": [{"type": "image_url"}], "graded": False, "choice": None, "current": _SIDE, "candidate": _SIDE}],
         "summary": {"message": "The new model was better on 1 of 1 question and worse on 0.", "open": 1}}
ANSWERS = {
    ("GET", "/hub/running"): {"budget": {"vram_used_mb": 2048, "vram_total_mb": 8192, "ram_available_mb": 10240},
                              "running": [{"dep_id": "coder", "engine": "llamacpp", "vram_mb": None, "pinned": True}]},
    ("GET", "/hub/deployments"): {"names": {"local/coder": "coder"}, "deployments": [{"id": "coder", "engine": "llamacpp", "running": True}]},
    ("GET", "/hub/recommend"): {"description": "Coding agent", "hardware": {"gpu": "RTX", "vram_mb": 8192, "ram_mb": 32768},
                                "picks": [PICK], "better_if_freed": BLOCKED},
    ("GET", "/hub/discover"): {"results": [{"source": "ollama", "key": "qwen→3", "params_b": 4, "capabilities": ["tools"]}],
                               "errors": {"huggingface": "offline"}},
    ("GET", "/hub/library"): {"items": [{"store": "ollama", "name": "small", "size_bytes": 1, "unused": True},
                                        {"store": "ollama", "name": "large", "size_bytes": 9 * 10**9, "used_by": ["local/coder"]}],
                              "summary": {"total_bytes": 9 * 10**9}},
    ("GET", "/hub/downloads"): {"downloads": [{"id": "d1", "status": "running", "kind": "hf", "ref": "hf:x", "progress": {"percent": 40}}]},
    ("GET", "/hub/doctor"): {"issues": [{"severity": "warning", "title": "Old engine", "fix": {"id": "update"}}]},
    ("POST", "/hub/doctor/fix"): {"result": {"updated": True}},
    ("POST", "/hub/deployments/coder/stop"): {"stopped": "coder"},
    **{("POST", path): {"job": {"id": "j1"}} for path in ("/hub/get-and-run", "/hub/pick-best", "/hub/quickcheck/coder", "/hub/deployments/coder/start")},
    ("GET", "/hub/jobs/j1"): {"job": {"state": "done", "percent": 100, "phase": "ready", "log": ["downloading"], "label": "Get",
                                      "result": {"names": ["local/coder"], "deployment": "coder", "decode_tps": 50, "quickcheck": {"decode_tps": 50}}}},
    ("POST", "/hub/clients/opencode/configure"): {"success": True, "path": "opencode.jsonc", "models": ["local/coder"], "default": "local/coder"},
    ("GET", "/hub/better"): {"model": "qwen3.5:2b", "engine": "ollama", "current": {**PICK, "installed": True}, "message": "Compare them.",
                             "candidates": [{**PICK, "variant": {"ref": "big:9b", "size_bytes": 6 * 10**9}, "installed": False}]},
    ("GET", "/hub/better/last"): {"trial": TRIAL, "questions": [{"id": 3, "content": "Capital of Italy?", "expect": "Rome"}]},
    ("POST", "/hub/better/try"): {"job": {"id": "j2"}},
    ("GET", "/hub/jobs/j2"): {"job": {"state": "done", "percent": 100, "phase": "ask", "log": [], "label": "Compare", "result": {"trial": TRIAL}}},
    ("POST", "/hub/questions"): {"questions": []},
    ("POST", "/hub/names"): {"names": {"local/coder": "coder"}},
    ("POST", "/hub/names/undo"): {"deployment": "coder", "names": {"local/coder": "coder"}},
    ("GET", "/health"): {"server": "ok"},
    ("POST", "/v1/chat/completions"): {"choices": [{"message": {"content": "héllo → 你好"}}]},
}
COMMANDS = [["status"], ["ps"], ["names"], ["recommend"], ["pick", "coding"], ["search", "qwen"], ["get", "qwen3.5:4b"], ["run", "local/coder"],
            ["run", "local/coder", "hi"], ["chat"], ["chat", "local/coder"], ["stop", "local/coder"], ["check", "local/coder"], ["library"], ["downloads"], ["doctor", "--fix", "all"],
            ["connect", "opencode"], ["better", "local/coder"], ["better", "local/coder", "--try", "big:9b"], ["better", "local/coder", "--last"],
            ["questions", "local/coder"], ["use", "local/coder", "coder"], ["undo", "local/coder"]]


def test_connect_hands_the_rest_of_the_line_to_the_agent(gateway, monkeypatch, capsys):
    from localdeploy.hub import sessions

    ran = []
    gateway.answers[("POST", "/hub/clients/codex/configure")] = {
        "success": True, "model": "local/fast", "small_model": "local/fast", "context": 8192, "path": "x", "command": "x", "note": "Too small."}
    monkeypatch.setattr(sessions, "program", lambda app_id: "codex-program")
    monkeypatch.setattr(subprocess, "run", lambda command, env: ran.append(command) or subprocess.CompletedProcess(command, 7))
    with pytest.raises(SystemExit) as ended:
        terminal.main(["connect", "codex", "--model", "local/fast", "--", "exec", "--json", "hi"])
    assert ended.value.code == 7, "the agent's own exit code"
    assert ran[0][0] == "codex-program" and ran[0][-3:] == ["exec", "--json", "hi"] and "model=local/fast" in ran[0]
    assert "Too small." in capsys.readouterr().err
    terminal.main(["connect", "codex", "--json"])
    assert len(ran) == 1 and json.loads(capsys.readouterr().out)["model"] == "local/fast", "--json answers and starts nothing"


@pytest.fixture
def gateway(monkeypatch):
    """``gateway.token`` and ``gateway.answers`` change what it wants and says."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            found = server.answers.get((self.command, self.path.split("?")[0]))
            status, kind = 200, "application/json"
            if server.token and self.path != "/health" and self.headers.get("X-API-Token") != server.token:
                status, found = 401, {"error": {"message": "Unauthorized: provide the API token", "code": "unauthorized"}}
            elif found is None:
                status, found = 404, {"detail": "Not Found"}
            data = json.dumps(found).encode()
            if status == 200 and body.get("stream"):
                kind = "text/event-stream"
                chunk = json.dumps({"choices": [{"delta": {"content": found["choices"][0]["message"]["content"]}}]}, ensure_ascii=False)
                data = f"data: {chunk}\n\ndata: [DONE]\n\n".encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.token, server.answers = "", dict(ANSWERS)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCALDEPLOY_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.delenv("API_TOKEN", raising=False)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def types(monkeypatch):
    """Types these lines into ``localdeploy chat``, then ends the input; every conversation gets them again."""
    def type_lines(*lines):
        left = []

        def read(prompt=""):
            if left and left[0] is None:
                left.clear()
                raise EOFError
            if not left:
                left.extend([*lines, None])
            return left.pop(0)

        monkeypatch.setattr("builtins.input", read)

    type_lines("hi")
    return type_lines


def _lines(capsys) -> str:
    return capsys.readouterr().out


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_every_command_answers_in_text_and_as_json(gateway, capsys, command):
    terminal.main(command)
    assert _lines(capsys).strip()
    terminal.main([*command, "--json"])
    assert isinstance(json.loads(_lines(capsys)), dict)


def test_every_command_is_covered_here():
    assert {c[0] for c in COMMANDS} == terminal.COMMANDS


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_a_missing_token_is_explained(gateway, command):
    """The CLI read .env next to the package, so an installed one sent no token and ended in KeyError: 'budget'."""
    gateway.token = "s3cret"
    with pytest.raises(SystemExit) as ended:
        terminal.main(command)
    assert "asks for its API token" in str(ended.value) and "API_TOKEN" in str(ended.value)


def test_the_token_in_the_home_folder_is_used(gateway, capsys, tmp_path, monkeypatch):
    gateway.token = "s3cret"
    (tmp_path / ".env").write_text("API_TOKEN=s3cret\n", encoding="utf-8")
    monkeypatch.setenv("LOCALDEPLOY_HOME", str(tmp_path))
    terminal.main(["status"])
    assert "coder" in _lines(capsys)


def test_failures_are_one_readable_line(gateway, monkeypatch):
    gateway.answers[("GET", "/hub/running")] = {"success": False, "error": "The state is locked."}
    gateway.answers[("GET", "/hub/library")] = None
    for command, expected in ((["status"], "The state is locked."), (["library"], "does not know this command. It is probably another version"),
                              (["run", "local/typo"], "No name or deployment 'local/typo'. Names: local/coder")):
        with pytest.raises(SystemExit) as ended:
            terminal.main(command)
        assert expected in str(ended.value) and "\n" not in str(ended.value)
    monkeypatch.setenv("LOCALDEPLOY_URL", "http://127.0.0.1:9")
    with pytest.raises(SystemExit) as ended:
        terminal.main(["status"])
    assert "not running at http://127.0.0.1:9" in str(ended.value)


def test_another_program_on_the_port_is_not_taken_for_localdeploy(gateway, monkeypatch):
    gateway.answers[("GET", "/health")] = {"status": "UP"}
    with pytest.raises(SystemExit, match="another program answers at"):
        terminal.main(["status"])
    monkeypatch.setattr(terminal.loopback, "get", lambda url, timeout: (_ for _ in ()).throw(terminal.requests.Timeout()))
    with pytest.raises(SystemExit, match="another program answers at"):
        terminal.main(["status"])  # it accepts the connection and never answers


def test_a_failed_job_ends_with_its_reason(gateway):
    gateway.answers[("GET", "/hub/jobs/j1")] = {"job": {"state": "failed", "percent": None, "log": [], "label": "Get & run", "error": "No room."}}
    with pytest.raises(SystemExit, match="Get & run: failed. No room."):
        terminal.main(["get", "x"])


def test_a_recommendation_says_what_to_close_instead_of_how_to_get_what_cannot_start(gateway, capsys):
    terminal.main(["recommend"])
    out = _lines(capsys)
    assert "localdeploy get qwen3.5:4b --engine ollama" in out and "Better with more memory free: Needs 2.0 GB" in out
    gateway.answers[("GET", "/hub/recommend")] = {**ANSWERS[("GET", "/hub/recommend")], "picks": [BLOCKED]}
    terminal.main(["recommend"])
    out = _lines(capsys)
    assert "Close what you can" in out and "localdeploy get" not in out and out.count("blender") == 1


def test_a_machine_without_gpu_memory_has_a_status(gateway, capsys):
    gateway.answers[("GET", "/hub/running")] = {"budget": {"vram_total_mb": None, "vram_used_mb": None, "ram_available_mb": 4096}, "running": []}
    terminal.main(["status"])
    assert _lines(capsys).splitlines()[0] == "RAM 4.0 GB free"


@pytest.mark.parametrize("command", [["names"], ["search", "qwen"], ["run", "local/coder", "hi"], ["status", "--json"]], ids=" ".join)
def test_output_survives_a_windows_pipe(gateway, command):
    """``localdeploy names > file`` ended with UnicodeEncodeError on a Windows code page."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    done = subprocess.run([sys.executable, "-m", "localdeploy", *command], capture_output=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    text = done.stdout.decode("utf-8")
    if command[0] in ("search", "run"):
        assert "→" in text


def test_a_failed_job_tells_its_user_the_reason_and_the_server_log_the_place(caplog):
    from localdeploy import jobs

    def refuse(job):
        raise RuntimeError("Not enough memory: close blender to make room.")

    job = jobs.submit("start", "Start a model", refuse)
    for _ in range(100):
        if job.to_dict()["state"] == "failed":
            break
        time.sleep(0.02)
    shown = "\n".join(job.to_dict()["log"])
    assert "close blender" in shown and "Traceback" not in shown
    assert any(record.exc_info for record in caplog.records), "the traceback is kept for whoever reads the server's log"


def test_a_conversation_remembers_until_it_starts_over(gateway, types, capsys):
    types("one", "", "two", "/new", "three")
    terminal.main(["chat", "--json"])
    assert json.loads(_lines(capsys)) == {"name": None, "messages": [
        {"role": "user", "content": "three"}, {"role": "assistant", "content": "héllo → 你好"}]}
    types("one", "two", "/bye", "never sent")
    terminal.main(["chat", "--json"])
    assert [m["content"] for m in json.loads(_lines(capsys))["messages"]] == ["one", "héllo → 你好", "two", "héllo → 你好"]


def test_a_failed_answer_ends_a_script_but_not_a_conversation(gateway, types, capsys, monkeypatch):
    del gateway.answers[("POST", "/v1/chat/completions")]
    types("one", "two")
    with pytest.raises(SystemExit):
        terminal.main(["chat", "local/coder"])
    monkeypatch.setattr(terminal.sys.stdin, "isatty", lambda: True, raising=False)
    types("one", "two")
    terminal.main(["chat", "local/coder"])
    assert capsys.readouterr().err.count("does not know this command") == 2


def test_stopping_an_answer_says_so_and_the_conversation_goes_on(gateway, types, capsys, monkeypatch):
    """An exception is true even when it says nothing, so Ctrl+C printed an empty line."""
    monkeypatch.setattr(terminal.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(terminal, "_say", lambda body: (_ for _ in ()).throw(KeyboardInterrupt()))
    types("one", "two")
    terminal.main(["chat"])
    assert capsys.readouterr().err.count("Stopped.") == 2


@pytest.mark.parametrize("start", [b"", b"\xef\xbb\xbf"], ids=["plain", "with PowerShell's byte-order mark"])
def test_questions_from_a_file_keep_their_letters(gateway, capsys, monkeypatch, start):
    """On Windows a pipe was read in the old code page, so the model was asked something else."""
    monkeypatch.undo()
    asked = []
    monkeypatch.setattr(terminal, "call", lambda method, path, body, timeout: asked.append(body["messages"][0]["content"]) or
                        {"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(terminal.sys, "stdin", io.TextIOWrapper(io.BytesIO(start + "çok güzel\n".encode()), encoding="cp1252"))
    terminal.main(["chat", "--json"])
    assert asked == ["çok güzel"]

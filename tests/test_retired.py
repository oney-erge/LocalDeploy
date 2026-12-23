"""The routes that go away: each has a replacement that exists, nothing of ours needs them, and their callers are told."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api_server
from localdeploy import retired
from localdeploy.hub import doctor
from localdeploy.utils import api_auth_headers, iter_routes

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(api_server.app)


@pytest.fixture(autouse=True)
def nobody_called():
    retired._calls.clear()
    yield
    retired._calls.clear()


def _routes() -> dict:
    return {f"{method} {path.replace(':path', '')}": route for path, route in iter_routes(api_server.app.routes)
            for method in getattr(route, "methods", None) or ()}


def test_each_one_exists_and_so_does_what_replaces_it():
    routes = _routes()
    assert set(retired.ROUTES) <= set(routes)
    assert set(retired.ROUTES.values()) <= set(routes)
    assert not set(retired.ROUTES.values()) & set(retired.ROUTES), "a replacement must stay"


def test_the_docs_show_them_as_deprecated_and_no_others():
    paths = client.get("/openapi.json").json()["paths"]
    marked = {f"{method.upper()} {path}" for path, methods in paths.items() for method, spec in methods.items() if spec.get("deprecated")}
    assert marked == set(retired.ROUTES)


def test_what_other_programs_may_rely_on_stays():
    text = (ROOT / "docs" / "API_OPTIONS.md").read_text(encoding="utf-8")
    table = text[text.index("## Stable for other programs"):].split("\n## ")[0]
    stable = set(re.findall(r"`((?:GET|POST) /[\w/-]+)`", table))
    assert len(stable) >= 8 and not stable & set(retired.ROUTES)


def test_the_ui_the_tray_and_the_scripts_do_without_them():
    gone = {route.split(" ")[1] for route in retired.ROUTES}
    call = re.compile(r"""["'`}]((?:%s))["'`?]""" % "|".join(map(re.escape, sorted(gone, key=len, reverse=True))))
    files = [p for folder, kinds in (("ui/src", (".ts", ".tsx")), ("packaging", (".py",)), ("scripts", (".py", ".ps1", ".sh")), ("examples", (".py", ".ps1", ".sh")))
             for p in (ROOT / folder).rglob("*") if p.suffix in kinds]
    assert len(files) > 40
    # "/chat" and "/benchmark" are also pages of the UI; a request names its method: api.get, api.post or a stream.
    found = [f"{p.relative_to(ROOT).as_posix()}: {line.strip()[:120]}" for p in files for line in p.read_text(encoding="utf-8").splitlines()
             if call.search(line) and re.search(r"api\.(get|post|delete)|postEventStream|BASE_URL|BaseUrl|base_url", line)]
    assert found == []


def test_the_answer_and_doctor_name_the_replacement_and_the_caller():
    answer = client.get("/system/ollama-status", headers={"User-Agent": "my-app/1.0"})
    assert answer.headers["x-localdeploy-use"] == "GET /hub/engines" and answer.headers["deprecation"].startswith("@")
    client.get("/system/ollama-status", headers={"User-Agent": "my-app/1.0"})
    (issue,) = doctor.check_older_routes()
    assert issue["severity"] == "info" and "my-app/1.0: GET /system/ollama-status, 2 time(s)" in issue["detail"]
    assert "Use GET /hub/engines" in issue["detail"]


def test_a_refused_request_is_not_a_program_and_the_list_has_an_end(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    assert client.get("/system/ollama-status", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert retired.calls() == []
    monkeypatch.delenv("API_TOKEN")
    for number in range(retired._MOST + 20):
        client.get("/system/ollama-status", headers={"User-Agent": f"changing/{number}"})
    assert len(retired.calls()) == retired._MOST


def test_other_routes_and_our_own_calls_are_not_mentioned():
    assert "deprecation" not in client.get("/health", headers={"User-Agent": "my-app/1.0"}).headers
    assert "deprecation" in client.get("/system/ollama-status", headers=api_auth_headers()).headers
    assert retired.calls() == [] and doctor.check_older_routes() == []

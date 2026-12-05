"""Browser tests for the web UI (`/ui`, the React app built from `ui/`), driven with Playwright.

The real gateway runs in a background thread with a copy of config.example.json, so pages read their data from the
real API. Calls that would reach the internet or a model (catalog search, recommendations, chat, downloads, checks)
are answered inside the browser with fixed data, so the suite needs no GPU, no model and no network. Every test also
fails on a browser console error.

They skip cleanly when Playwright or its browser isn't installed:

    pip install -e . --group dev
    python -m playwright install chromium
    pytest tests/test_ui_playwright.py -v

UPDATE_SCREENSHOTS=1 also writes docs/screenshots/*.png from the same pages.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")

ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS = ROOT / "docs" / "screenshots"


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def config_copy(tmp_path_factory):
    """A writable copy of the example config, so names and deployments created by tests never touch the repo."""
    path = tmp_path_factory.mktemp("ui-config") / "config.json"
    shutil.copy(ROOT / "config.example.json", path)
    old = os.environ.get("CONFIG_PATH")
    os.environ["CONFIG_PATH"] = str(path)
    yield path
    if old is None:
        os.environ.pop("CONFIG_PATH", None)
    else:
        os.environ["CONFIG_PATH"] = old


@pytest.fixture(scope="module")
def live_server(config_copy):
    import uvicorn

    from api_server import app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        server.should_exit = True
        pytest.fail("uvicorn did not start within 20s")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # browser binary not installed
            pytest.skip(f"chromium not available: run 'python -m playwright install chromium' ({exc})")
        yield b
        b.close()


class Page:
    """A browser page on the UI that records console errors and can answer chosen requests itself."""

    def __init__(self, browser, base: str, color_scheme: str = "light"):
        self.base = base
        self.context = browser.new_context(viewport={"width": 1440, "height": 1000}, color_scheme=color_scheme)
        self.page = self.context.new_page()
        self.errors: list = []
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.jobs: dict = {}
        self.page.route("**/hub/jobs/*", self._job)

    def fake_json(self, pattern: str, body, method: str | None = None):
        def handle(route):
            if method and route.request.method != method:
                return route.fallback()
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

        self.page.route(pattern, handle)

    def fake_job(self, pattern: str, job_id: str, result, method: str = "POST", label: str = "Job"):
        """Answer the start request with a job, and that job's status with a finished one."""
        self.jobs[job_id] = {"id": job_id, "kind": "test", "label": label, "state": "done", "percent": 100, "message": "", "result": result,
                             "error": None, "elapsed_seconds": 3.0, "log": ["started", "finished"]}
        self.fake_json(pattern, {"success": True, "job": {"id": job_id, "label": label, "state": "running"}}, method)

    def _job(self, route):
        job_id = route.request.url.split("/hub/jobs/")[1].split("?")[0]
        if job_id in self.jobs:
            route.fulfill(status=200, content_type="application/json", body=json.dumps({"success": True, "job": self.jobs[job_id]}))
        else:
            route.fallback()

    def fake_sse(self, pattern: str, events: list):
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        self.page.route(pattern, lambda route: route.fulfill(status=200, content_type="text/event-stream", body=body))

    def open(self, path: str = ""):
        self.page.goto(f"{self.base}/ui/#/{path}", wait_until="networkidle")
        self.page.locator("h1").first.wait_for()
        return self.page

    def shot(self, name: str):
        if os.getenv("UPDATE_SCREENSHOTS") == "1":
            SCREENSHOTS.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(SCREENSHOTS / f"{name}.png"))

    def close(self):
        self.context.close()
        assert not self.errors, f"browser console errors: {self.errors}"


@pytest.fixture()
def ui(browser, live_server):
    page = Page(browser, live_server)
    yield page
    page.close()


CARD = {"id": "curated:qwen3.5-9b", "source": "curated", "key": "qwen3.5-9b", "name": "Qwen3.5 9B", "description": "A strong small all-rounder.",
        "params_b": 9.0, "capabilities": ["tools", "vision"], "use_cases": ["chat", "coding"], "downloads": 120000, "formats": ["gguf"],
        "engines": ["ollama", "llamacpp"], "variants": [], "needs": {"verdict": "fits", "headline": "7.3 GB VRAM at 32K context"}}
# The route answers {"success": true, "model": {...}}, as localdeploy/control/hub.py:discover_detail does.
DETAIL_MODEL = {**CARD, "variants": [
    {"ref": "qwen3.5:9b", "engine": "ollama", "quant": "Q4_K_M", "size_bytes": 6_600_000_000, "fit": {"verdict": "fits", "headline": "7.3 GB VRAM + 0.5 GB RAM"}},
    {"ref": "hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf", "engine": "llamacpp", "quant": "Q8_0", "size_bytes": 9_800_000_000},
]}
PICK = {"rank": 1, "score": 0.9, "model": {"id": "curated:qwen3.5-9b", "source": "curated", "name": "Qwen3.5 9B"},
        "variant": {"ref": "qwen3.5:9b", "engine": "ollama", "quant": "Q4_K_M"}, "engine": "ollama", "context": 32768, "installed": False,
        "estimate": {"placement": "gpu", "vram_mb": 7400, "ram_mb": 500}, "predicted_tps": 110.0, "measured_tps": None,
        "reason": "Fits entirely on this GPU with room for a 32K context.", "get_and_run": {"ref": "qwen3.5:9b", "engine": "ollama", "use_case": "chat"}}


def test_every_page_loads(ui):
    for path, title in [("", "Home"), ("discover", "Discover"), ("library", "Library"), ("run", "Run"), ("chat", "Chat"),
                        ("benchmark", "Benchmark"), ("clients", "Clients"), ("settings", "Settings")]:
        ui.fake_json("**/hub/recommend*", {"success": True, "picks": [PICK], "considered": 5})
        page = ui.open(path)
        assert page.locator("h1").first.inner_text() == title
        page.wait_for_timeout(500)
    # Keyboard: every page is reachable from the navigation.
    page = ui.open("")
    page.get_by_role("link", name="Run").first.focus()
    page.keyboard.press("Enter")
    page.locator("h1", has_text="Run").wait_for()


def test_home_shows_memory_doctor_and_picks_the_best_model(ui):
    ui.fake_job("**/hub/pick-best", "job-pick", {"deployment": "fast-qwen3-5-9b", "names": ["local/chat"]}, label="Best chat model for this machine")
    page = ui.open("")
    page.get_by_text("Running now").wait_for()
    page.get_by_role("progressbar").first.wait_for()
    page.get_by_text("Setup check").wait_for()
    page.get_by_role("button", name="Pick the best model for me").first.click()
    page.locator("[data-job-state='done']").wait_for()
    ui.shot("home")


def test_discover_searches_opens_a_model_and_gets_and_runs_it(ui):
    ui.fake_json("**/hub/recommend*", {"success": True, "picks": [PICK], "considered": 5})
    ui.fake_json("**/hub/discover?*", {"success": True, "results": [CARD], "errors": {}, "sources": ["curated"]})
    ui.fake_json("**/hub/discover/curated/**", {"success": True, "model": DETAIL_MODEL})
    ui.fake_json("**/hub/discover-estimate*", {"success": True, "estimate": {"verdict": "fits", "headline": "10.9 GB VRAM + 0.5 GB RAM"}})
    ui.fake_job("**/hub/get-and-run", "job-get", {"deployment": "llamacpp-qwen3-5-9b-q8-0", "names": ["local/chat"]}, label="Get & run")
    page = ui.open("discover")
    page.locator("[data-testid='picks']").get_by_text("Qwen3.5 9B").wait_for()
    ui.shot("discover")
    page.get_by_label("Search models").fill("qwen")
    page.get_by_role("button", name="Search").click()
    page.locator("[data-testid='results']").get_by_text("Qwen3.5 9B").click()
    variants = page.locator("[data-testid='variants']")
    variants.get_by_text("Q4_K_M").wait_for()
    variants.get_by_role("button", name="Check fit").click()
    variants.get_by_text("10.9 GB VRAM").wait_for()
    variants.get_by_role("button", name="Get & run").nth(1).click()
    page.get_by_role("button", name="Get & run").last.click()
    page.locator("[data-job-state='done']").wait_for()


def test_library_and_adding_a_model_file(ui, tmp_path):
    model = tmp_path / "Tiny-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    ui.fake_json("**/system/check-local-gguf", {"success": True, "path": str(model)})
    page = ui.open("library")
    page.get_by_text("Add a model file").wait_for()
    page.get_by_label("Path to the .gguf file").fill(str(model))
    page.get_by_role("button", name="Add", exact=True).click()
    page.get_by_text("Added deployment tiny-q4-k-m").wait_for()
    ui.shot("library")


def test_run_lists_deployments_and_names_a_deployment(ui):
    page = ui.open("run")
    page.locator("[data-testid^='deployment-']").first.wait_for(timeout=30000)
    target = page.locator("[data-testid^='deployment-']").first.get_attribute("data-testid").removeprefix("deployment-")
    page.get_by_label("New name").fill("local/ui-test")
    page.locator("form", has=page.get_by_label("New name")).get_by_role("combobox").select_option(target)
    page.get_by_role("button", name="Add", exact=True).click()
    page.locator("[data-testid='names']").get_by_text("local/ui-test").wait_for()
    ui.shot("run")


def test_chat_streams_reasoning_answer_and_speed_and_compares_two_models(ui):
    chunks = [{"choices": [{"delta": {"reasoning_content": "The user wants a greeting."}}]},
              {"choices": [{"delta": {"content": "Hello"}}]},
              {"choices": [{"delta": {"content": " there!"}}]},
              {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}]
    ui.fake_sse("**/v1/chat/completions", chunks)
    ui.fake_json("**/v1/models", {"object": "list", "data": [{"id": "local/chat", "object": "model", "localdeploy": {"kind": "chat", "engine": "ollama"}},
                                                             {"id": "local/fast", "object": "model", "localdeploy": {"kind": "chat", "engine": "llamacpp"}}]})
    page = ui.open("chat")
    page.get_by_label("Message", exact=True).fill("Say hello")
    page.get_by_label("Message", exact=True).press("Enter")
    answer = page.locator("[data-testid='assistant-message']").first
    answer.get_by_text("Hello there!").wait_for()
    answer.get_by_text("Reasoning").wait_for()
    answer.locator("[data-testid='message-stats']").wait_for()
    ui.shot("chat")
    page.get_by_role("button", name="Side by side").click()
    page.get_by_label("Message to both models").fill("Again")
    page.get_by_role("button", name="Send to both").click()
    page.locator("[data-testid='assistant-message']").nth(1).get_by_text("Hello there!").wait_for()
    assert page.locator("[data-testid='assistant-message']").count() == 2


def test_benchmark_runs_a_suite_and_a_quick_check(ui):
    events = [{"event": "run_start", "profiles": ["gemma3_4b_ollama_safe"], "test_count": 2},
              {"event": "test_result", "profile": "gemma3_4b_ollama_safe", "name": "plan_steps", "category": "plan", "accuracy": 1.0, "latency_seconds": 2.1},
              {"event": "test_result", "profile": "gemma3_4b_ollama_safe", "name": "json_shape", "category": "json", "accuracy": 0.5, "latency_seconds": 1.4},
              {"event": "profile_end", "profile": "gemma3_4b_ollama_safe", "summary": {"tests": 2, "passed": 1, "avg_accuracy": 0.75, "mean_tokens_per_second": 61.0}},
              {"event": "run_end", "elapsed_seconds": 4.2, "profiles": []}]
    ui.fake_sse("**/benchmark/run", events)
    ui.fake_json("**/benchmark/history/save", {"success": True, "id": "run-test"})
    page = ui.open("benchmark")
    page.get_by_role("button", name="Run").click()
    page.locator("[data-testid='leaderboard']").get_by_text("75%").wait_for()
    ui.shot("benchmark")
    ui.fake_job("**/hub/quickcheck/*", "job-qc", {"decode_tps": 92.5, "prefill_tps": 2400.0, "ttft_s": 0.21, "quality": 0.8}, label="Quick check")
    page.get_by_role("tab", name="Quick check").click()
    page.get_by_label("Deployment").first.select_option(index=1)
    page.get_by_role("button", name="Check", exact=True).click()
    page.locator("[data-testid='quickcheck-result']").get_by_text("92.5 tok/s").wait_for()


def test_clients_connect_and_snippets(ui):
    # Which apps are installed depends on the machine, so the list is fixed here; the snippets come from the gateway.
    ui.fake_json("**/hub/clients", {"success": True, "gateway": ui.base, "names": ["local/chat", "local/coder"], "clients": [
        {"id": "continue", "title": "Continue", "installed": True, "config_path": "~/.continue/config.yaml", "registered": [], "missing": ["local/chat"]},
        {"id": "kilo", "title": "Kilo Code", "installed": False, "config_path": "~/.config/kilo/kilo.jsonc"},
        {"id": "claude-code", "title": "Claude Code (launcher)", "installed": True, "config_path": "scripts/claude-local.ps1"}]}, method="GET")
    ui.fake_json("**/hub/clients/*/configure", {"success": True, "path": "~/.continue/config.yaml", "backup": None, "models": ["local/chat"]})
    page = ui.open("clients")
    page.get_by_text("Addresses").wait_for()
    card = page.locator("[data-testid='client-continue']")
    card.get_by_role("button", name="Connect").click()
    card.get_by_text("Written to").wait_for()
    assert page.locator("[data-testid='client-kilo']").get_by_role("button", name="Connect").is_disabled()
    page.get_by_text("Python (openai SDK)").wait_for()
    ui.shot("clients")


def test_settings_engines_token_and_theme(ui):
    page = ui.open("settings")
    page.locator("[data-testid='engines']").get_by_text("llama.cpp").wait_for()
    page.get_by_label("Token").fill("secret-for-this-test")
    page.get_by_role("button", name="Save").click()
    assert page.evaluate("localStorage.getItem('localdeploy_token')") == "secret-for-this-test"
    page.evaluate("localStorage.removeItem('localdeploy_token')")
    page.get_by_role("button", name="Dark theme").click()
    assert page.evaluate("document.documentElement.classList.contains('dark')")
    ui.shot("settings-dark")
    page.get_by_role("button", name="Light theme").click()


def test_a_token_protected_gateway_asks_for_the_token(browser, live_server, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "letmein")
    page = Page(browser, live_server)
    try:
        page.page.goto(f"{live_server}/ui/#/run", wait_until="networkidle")
        page.page.get_by_role("dialog").get_by_text("API token").wait_for()
    finally:
        page.errors = [e for e in page.errors if "401" not in e]  # the 401 that opens the dialog is expected
        page.close()


def test_run_setup_wizard_proposes_and_applies(ui):
    ui.fake_json("**/hub/wizard", {"success": True, "deployments": {"fast-qwen3-5-9b": {"engine": "ollama", "model": "qwen3.5:9b"}},
                                   "names": {"local/fast": "fast-qwen3-5-9b"}, "groups": {}, "downloads": [], "notes": ["local/fast → qwen3.5:9b on Ollama"]},
                 method="GET")
    ui.fake_job("**/hub/wizard/apply", "job-wizard", {"applied": True}, label="Apply setup")
    page = ui.open("run")
    page.get_by_role("button", name="Propose a setup").click()
    page.locator("[data-testid='wizard-proposal']").get_by_text("local/fast → qwen3.5:9b on Ollama").wait_for()
    page.locator("[data-testid='wizard-proposal']").get_by_role("button", name="Apply").click()
    page.locator("[data-job-state='done']").wait_for()

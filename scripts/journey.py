#!/usr/bin/env python3
"""A new user's first session, in a real browser, against a running LocalDeploy.

Nothing is stubbed: the engine install, the search, the download, the model and the chat are real. The
journey opens the UI, installs llama.cpp from the welcome card (or checks that Ollama is there), browses
the recommendations, searches, gets and runs a small model from Discover, chats with it, watches it on
Home, stops it, deletes its deployment and deletes its file.

Each step gets a time, a screenshot, and the console errors and failed requests seen during it. The report
goes to ``--out`` as report.json, report.md and the screenshots (plus a video with ``--video``). Exits 1
if a step fails or the page logged an error.

    python scripts/journey.py --base-url http://127.0.0.1:8000 --out journey-report
    python scripts/journey.py --engine ollama          # Docker: the image bundles Ollama

``--story guide`` is the README's first-model guide on a fresh install (Start a quick chat, Get & run, Chat).

``--record DIR`` films the session for the launch videos instead: a visible pointer that moves and clicks
like a person, typing at a reading pace, and every painted frame (CDP screencast, 1920x1080) with a
timeline of the steps. ``--story demo`` is the tour those videos cut from; it expects an engine and enough
GPU memory for the recommended coding model.

Needs Playwright with Chromium (`python -m playwright install chromium`).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from playwright.sync_api import BrowserContext, Locator, Page, expect, sync_playwright

# A small model a CPU runner downloads and answers with in seconds.
MODELS = {
    "llamacpp": {"source": "huggingface", "query": "SmolLM2-135M-Instruct-GGUF", "card": "bartowski/SmolLM2-135M-Instruct-GGUF", "variant": "Q4_0"},
    "ollama": {"source": "ollama", "query": "smollm2", "card": "smollm2", "variant": "135m"},
}
JOB_END = ("done", "failed", "error", "cancelled")
PAGES = {"": "Home", "discover": "Discover", "library": "Library", "run": "Run", "chat": "Chat", "benchmark": "Benchmark", "clients": "Clients", "settings": "Settings"}

# A pointer and click ripple drawn into the page, since a headless browser paints none.
POINTER_JS = """
(() => {
  const install = () => {
    if (document.getElementById("__pointer")) return;
    const p = document.createElement("div");
    p.id = "__pointer";
    p.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M5 3l14 8.2-6.1 1.6L10 19z" fill="#111827" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    Object.assign(p.style, {position: "fixed", left: "-60px", top: "-60px", zIndex: 2147483647, pointerEvents: "none"});
    document.documentElement.appendChild(p);
    addEventListener("mousemove", (e) => { p.style.left = e.clientX - 5 + "px"; p.style.top = e.clientY - 3 + "px"; }, true);
    addEventListener("mousedown", (e) => {
      const r = document.createElement("div");
      Object.assign(r.style, {position: "fixed", left: e.clientX - 16 + "px", top: e.clientY - 16 + "px", width: "32px", height: "32px",
        borderRadius: "50%", background: "rgba(47,109,246,.35)", zIndex: 2147483646, pointerEvents: "none",
        transition: "transform .5s ease-out, opacity .5s ease-out"});
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = "scale(2.2)"; r.style.opacity = "0"; });
      setTimeout(() => r.remove(), 600);
    }, true);
  };
  if (document.readyState === "loading") addEventListener("DOMContentLoaded", install); else install();
})();
"""


@dataclass
class Step:
    name: str
    ok: bool = False
    seconds: float = 0.0
    started_at: float = 0.0
    ended_at: float = 0.0
    note: str = ""
    screenshot: str = ""
    console_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)


class Recorder:
    """Every frame the page paints (JPEG, its swap time), for a video cut later. Time is wall-clock seconds."""

    def __init__(self, context: BrowserContext, page: Page, out: Path, size: tuple[int, int]) -> None:
        self.dir = out / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames: list[tuple[str, float]] = []
        self.marks: list[tuple[float, str, Optional[list[float]]]] = []
        self.scale = 1.0  # frame pixels per CSS pixel, set by main
        self.cdp = context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": size[0], "maxHeight": size[1], "everyNthFrame": 1})

    def _frame(self, params: dict[str, Any]) -> None:
        name = f"{len(self.frames):06d}.jpg"
        (self.dir / name).write_bytes(base64.b64decode(params["data"]))
        self.frames.append((name, params["metadata"].get("timestamp") or time.time()))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})

    def mark(self, label: str, box: Optional[dict[str, float]] = None) -> None:
        """A moment of the take, with the on-screen box (frame pixels) of the element it is about, if any."""
        frame_box = [round(box[k] * self.scale, 1) for k in ("x", "y", "width", "height")] if box else None
        self.marks.append((time.time(), label, frame_box))

    def finish(self, steps: list[Step]) -> None:
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:  # noqa: BLE001 - the page may already be closing
            pass
        timeline = {"frames": self.frames, "marks": self.marks, "steps": [{"name": s.name, "start": s.started_at, "end": s.ended_at, "ok": s.ok} for s in steps]}
        (self.dir.parent / "timeline.json").write_text(json.dumps(timeline), encoding="utf-8")


class Journey:
    def __init__(self, page: Page, base: str, out: Path, pace: float, recorder: Optional[Recorder] = None) -> None:
        self.page, self.base, self.out, self.pace, self.recorder = page, base.rstrip("/"), out, pace, recorder
        self.steps: list[Step] = []
        self.console: list[str] = []
        self.failed: list[str] = []
        self.facts: dict[str, Any] = {}
        self.pointer = (640.0, 400.0)
        page.on("console", lambda msg: msg.type == "error" and self.console.append(msg.text[:400]))
        page.on("pageerror", lambda exc: self.console.append(f"page error: {exc}"[:400]))
        page.on("requestfailed", lambda req: self.failed.append(f"{req.method} {req.url} ({req.failure})"[:400]))
        page.on("response", lambda res: res.status >= 500 and self.failed.append(f"{res.request.method} {res.url} -> {res.status}"[:400]))
        page.on("dialog", lambda dialog: dialog.accept())
        # Answers still streaming: side by side has no Stop button to watch, so count the requests instead.
        self.streams = 0
        is_chat = lambda req: req.method == "POST" and "/v1/chat/completions" in req.url  # noqa: E731
        page.on("request", lambda req: is_chat(req) and self._streams(+1))
        page.on("requestfinished", lambda req: is_chat(req) and self._streams(-1))
        page.on("requestfailed", lambda req: is_chat(req) and self._streams(-1))

    def _streams(self, change: int) -> None:
        self.streams += change

    def wait_streams(self, timeout_s: float = 300) -> None:
        deadline = time.monotonic() + timeout_s
        while self.streams > 0:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.streams} answer(s) still streaming after {timeout_s:.0f} s")
            self.page.wait_for_timeout(250)

    # Actions. With a recorder they look like a person's: the pointer travels, typing has a rhythm.

    def pause(self, seconds: float = 0.6) -> None:
        if self.pace:
            self.page.wait_for_timeout(seconds * 1000 * self.pace)

    def point(self, target: Locator) -> None:
        if not self.recorder:
            return
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        if not box:
            return
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        x0, y0 = self.pointer
        steps = max(10, min(36, int(math.hypot(x - x0, y - y0) / 18)))
        for i in range(1, steps + 1):
            t = i / steps
            ease = t * t * (3 - 2 * t)
            self.page.mouse.move(x0 + (x - x0) * ease, y0 + (y - y0) * ease)
            self.page.wait_for_timeout(14)
        self.pointer = (x, y)
        self.pause(0.25)

    def click(self, target: Locator) -> None:
        self.point(target)
        target.click()

    def fill(self, target: Locator, text: str, delay: int = 55) -> None:
        if self.recorder:
            self.click(target)
            target.fill("")
            target.press_sequentially(text, delay=delay)
        else:
            target.fill(text)

    def select(self, target: Locator, value: str) -> None:
        self.point(target)
        target.select_option(value)

    def go(self, route: str) -> None:
        link = self.page.locator("aside").get_by_role("link", name=PAGES[route], exact=True)
        if link.count():
            self.click(link)
        else:
            self.page.goto(f"{self.base}/ui/#/{route}")
        expect(self.page.locator("main h1").first).to_have_text(PAGES[route], timeout=20_000)

    def mark(self, label: str, target: Optional[Locator] = None) -> None:
        if self.recorder:
            box = None
            if target is not None and target.count():
                try:
                    box = target.first.bounding_box()
                except Exception:  # noqa: BLE001 - a missing box only costs the cut its highlight
                    box = None
            self.recorder.mark(label, box)

    def run(self, name: str, action: Callable[[], Optional[str]]) -> bool:
        step = Step(name, started_at=time.time())
        console_at, failed_at = len(self.console), len(self.failed)
        print(f"-> {name}", flush=True)
        try:
            step.note = action() or ""
            step.ok = True
        except Exception as exc:  # noqa: BLE001 - the report records every failure, whatever it is
            step.note = f"{type(exc).__name__}: {exc}".splitlines()[0][:600]
            traceback.print_exc()
        step.ended_at = time.time()
        step.seconds = round(step.ended_at - step.started_at, 1)
        shot = self.out / f"{len(self.steps) + 1:02d}-{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')}.png"
        try:
            self.page.screenshot(path=str(shot), full_page=not self.recorder)
            step.screenshot = shot.name
        except Exception as exc:  # noqa: BLE001
            step.note += f" (no screenshot: {exc})"
        step.console_errors = self.console[console_at:]
        step.failed_requests = self.failed[failed_at:]
        self.steps.append(step)
        print(f"   {'ok' if step.ok else 'FAILED'} in {step.seconds} s {step.note}", flush=True)
        return step.ok

    def wait_job(self, scope: Locator, timeout_s: float) -> str:
        job = scope.locator("[data-job-state]").last
        expect(job).to_be_visible(timeout=30_000)
        deadline = time.monotonic() + timeout_s
        while (state := job.get_attribute("data-job-state")) not in JOB_END:
            if time.monotonic() > deadline:
                raise TimeoutError(f"the job is still {state} after {timeout_s:.0f} s")
            self.page.wait_for_timeout(1000)
        if state != "done":
            raise RuntimeError(f"the job ended {state}: {job.inner_text()[-500:]}")
        return job.inner_text()

    def wait_answer(self) -> str:
        answer = self.page.get_by_test_id("assistant-message").last
        expect(answer).to_be_visible(timeout=60_000)
        expect(answer).not_to_have_text(re.compile(r"^\s*$"), timeout=300_000)
        expect(self.page.get_by_role("button", name="Stop")).to_have_count(0, timeout=300_000)
        text = answer.inner_text().strip()
        if len(text) < 2:
            raise AssertionError("the answer is empty")
        return text


def name_field(j: Journey, dialog: Locator) -> Locator:
    """Get & run's "Name clients use" field, which sits under the dialog's Details."""
    field = dialog.get_by_label("Name clients use")
    if not field.is_visible():
        j.click(dialog.get_by_test_id("getrun-details").locator("summary"))
    return field


def variant_row(scope: Locator, page: Page, variant: str) -> Locator:
    first_cell = page.locator("td:first-child", has_text=re.compile(rf"^{re.escape(variant)}$", re.I))
    return scope.locator("[data-testid=variants] tbody tr").filter(has=first_cell)


def picks_ready(page: Page) -> None:
    first = page.get_by_test_id("picks").locator("> div").first
    expect(first.or_(page.get_by_text("No model fits this machine"))).to_be_visible(timeout=180_000)


def new_user(j: Journey, engine: str, model: dict[str, str], name: str, prompt: str) -> None:
    page = j.page

    def first_open() -> str:
        page.goto(f"{j.base}/ui/")
        expect(page.locator("[data-testid='connection']:visible")).to_have_text("Connected", timeout=30_000)
        welcome = page.get_by_test_id("onboarding")
        expect(welcome).to_be_visible(timeout=20_000)
        expect(welcome.get_by_text("Reading the hardware")).to_have_count(0, timeout=30_000)
        machine = welcome.locator("li").first.inner_text().replace("\n", " ")
        j.facts["machine"] = machine
        j.pause(1.5)
        return machine

    def engine_ready() -> str:
        welcome = page.get_by_test_id("onboarding")
        if engine == "ollama":
            expect(welcome.get_by_text(re.compile(r"Ollama"))).to_be_visible(timeout=10_000)
            return "Ollama is bundled"
        install = welcome.get_by_role("button", name="Install llama.cpp")
        if install.count() == 0:
            return "llama.cpp was already installed"
        j.click(install)
        log = j.wait_job(welcome, 900)
        expect(welcome.get_by_text(re.compile(r"llama\.cpp .*installed"))).to_be_visible(timeout=30_000)
        return log.splitlines()[-1][:200] if log else ""

    def recommendations() -> str:
        j.go("discover")
        picks_ready(page)
        seen = []
        for tab in ("Chat", "Fast helper", "Embeddings"):
            j.click(page.get_by_role("tab", name=tab))
            picks_ready(page)
            first = page.get_by_test_id("picks").locator("> div p.font-semibold").first
            seen.append(f"{tab}: {first.inner_text() if first.count() else 'none fits'}")
            j.pause(1.0)
        return "; ".join(seen)

    def search_everywhere() -> str:
        j.fill(page.get_by_label("Search models"), "qwen3")
        j.click(page.get_by_role("button", name="Search"))
        results = page.get_by_test_id("results").locator("> button")
        expect(results.first).to_be_visible(timeout=90_000)
        summary = page.get_by_test_id("result-sources")
        j.pause(1.0)
        return " ".join(summary.inner_text().split()) if summary.count() else f"{results.count()} results"

    def open_model() -> str:
        form = page.locator("form").filter(has=page.get_by_label("Search models"))
        j.fill(form.get_by_label("Search models"), model["query"])
        j.select(form.get_by_label("Source", exact=True), model["source"])
        j.select(form.get_by_label("Use", exact=True), "chat")
        j.click(form.get_by_role("button", name="Search"))
        expect(page.get_by_test_id("results").locator("> button").first).to_be_visible(timeout=90_000)
        more = page.get_by_role("button", name=re.compile(r"^Show all \d+"))
        if more.count():
            j.click(more)
        card = page.get_by_test_id("results").locator("> button").filter(has_text=model["card"]).first
        expect(card).to_be_visible(timeout=30_000)
        j.pause()
        j.click(card)
        row = variant_row(page.get_by_role("dialog"), page, model["variant"])
        expect(row).to_be_visible(timeout=60_000)
        check = row.get_by_role("button", name="Check fit")
        if check.count():
            j.click(check)
            expect(check).to_have_count(0, timeout=60_000)  # the exact figure from the header replaces the size guess
        expect(row.get_by_text(re.compile(r"^(fits|tight|on CPU|won't fit)$"))).to_be_visible(timeout=60_000)
        j.pause(1.0)
        return row.inner_text().replace("\n", " ")

    def get_and_run() -> str:
        dialog = page.get_by_role("dialog")
        j.click(variant_row(dialog, page, model["variant"]).get_by_role("button", name="Get & run"))
        j.fill(name_field(j, dialog), name)
        j.pause()
        j.click(dialog.get_by_role("button", name="Get & run"))
        log = j.wait_job(dialog, 1200)
        j.pause(1.5)
        page.keyboard.press("Escape")
        return " | ".join(line for line in log.splitlines()[-4:] if line.strip())[:400]

    def chat() -> str:
        j.go("chat")
        picker = page.get_by_label("Model", exact=True)
        expect(picker.locator(f"option[value='{name}']")).to_have_count(1, timeout=30_000)
        j.select(picker, name)
        # Small models can repeat indefinitely on CPU; bound the smoke-test response.
        j.fill(page.get_by_label("Max tokens"), "128")
        box = page.get_by_label("Message", exact=True)
        j.fill(box, prompt)
        j.pause()
        box.press("Enter")
        text = j.wait_answer()
        stats = page.get_by_test_id("message-stats").last
        j.facts["chat_stats"] = stats.inner_text() if stats.count() else ""
        j.pause(2.0)
        return f"{text[:120]!r} {j.facts['chat_stats']}"

    def monitor() -> str:
        j.go("")
        row = page.get_by_test_id("running").locator("> div").first
        expect(row).to_be_visible(timeout=30_000)
        j.facts["deployment"] = row.locator("[data-deployment]").first.get_attribute("data-deployment")
        expect(page.locator("table").filter(has=page.get_by_text("Recent requests"))).to_be_visible(timeout=30_000)
        j.pause(2.0)
        return row.inner_text().replace("\n", " ")

    def stop() -> str:
        row = page.get_by_test_id("running").locator("> div").filter(has=page.locator(f"[data-deployment='{j.facts['deployment']}']"))
        j.click(row.get_by_role("button", name="Stop"))
        expect(page.get_by_text("Nothing is loaded")).to_be_visible(timeout=60_000)
        j.pause()
        return f"stopped {j.facts['deployment']}"

    def delete_deployment() -> str:
        dep = j.facts["deployment"]
        j.go("run")
        card = page.get_by_test_id(f"deployment-{dep}")
        expect(card).to_be_visible(timeout=30_000)
        j.pause()
        j.click(card.get_by_role("button", name=f"Delete {dep}"))
        confirm = page.get_by_role("dialog")  # the app asks, and says the model file stays
        expect(confirm).to_contain_text("The model file stays on disk")
        j.click(confirm.get_by_role("button", name="Delete", exact=True))
        expect(card).to_have_count(0, timeout=30_000)
        return f"deleted the deployment {dep}; the file stays"

    def delete_file() -> str:
        j.go("library")
        table = page.get_by_test_id("library-table")
        expect(table).to_be_visible(timeout=120_000)
        needle = model["card"].split("/")[-1].replace("-GGUF", "") if engine == "llamacpp" else model["card"]
        row = table.locator("tbody tr").filter(has_text=re.compile(re.escape(needle), re.I)).first
        expect(row).to_be_visible(timeout=30_000)
        label = row.locator("p.font-medium").first.inner_text().strip()
        j.pause()
        j.click(row.get_by_role("button", name=re.compile(r"^Delete ")))
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_text(re.compile(r"This frees"))).to_be_visible(timeout=30_000)
        frees = dialog.get_by_text(re.compile(r"This frees")).inner_text()
        j.click(dialog.get_by_role("button", name=re.compile(r"^Delete( anyway)?$")))
        expect(dialog).to_have_count(0, timeout=60_000)
        expect(table.locator("tbody tr").filter(has_text=label)).to_have_count(0, timeout=30_000)
        return f"{label}: {frees}"

    for title, action in [
        ("First open", first_open),
        ("Engine", engine_ready),
        ("Recommendations", recommendations),
        ("Search every source", search_everywhere),
        ("Open a model and check fit", open_model),
        ("Get and run", get_and_run),
        ("Chat", chat),
        ("Monitor on Home", monitor),
        ("Stop", stop),
        ("Delete the deployment", delete_deployment),
        ("Delete the model file", delete_file),
    ]:
        if not j.run(title, action):
            break


def demo(j: Journey, name: str, prompt: str, compare_with: Optional[str], pick: Optional[str] = None) -> None:
    """The tour the launch videos cut from. Each step is one scene; the cut picks its moments by step name."""
    page = j.page

    def home() -> str:
        page.goto(f"{j.base}/ui/")
        expect(page.locator("[data-testid='connection']:visible")).to_have_text("Connected", timeout=30_000)
        j.pause(2.0)
        return ""

    def recommended() -> str:
        j.go("discover")
        picks_ready(page)
        j.pause(1.0)
        cards = page.get_by_test_id("picks").locator("> div")
        card = cards.filter(has_text=pick).first if pick else cards.first
        j.mark("rec-picks", page.get_by_test_id("picks"))
        j.point(card.locator("p.text-xs").last)
        j.mark("rec-card", card)
        j.mark("rec-estimate", card.locator("p.text-xs").last)
        j.pause(2.5)
        for tab in ("Vision", "Fast helper", "Coding agent"):
            j.click(page.get_by_role("tab", name=tab))
            picks_ready(page)
            j.pause(1.4)
        return page.get_by_test_id("picks").locator("> div p.font-semibold").first.inner_text()

    def search() -> str:
        # Every source at once, then one source, then a model's quants with what fits.
        j.fill(page.get_by_label("Search models"), "qwen3.8 27b")
        j.click(page.get_by_role("button", name="Search"))
        sources = page.get_by_test_id("result-sources")
        expect(sources).to_be_visible(timeout=90_000)
        j.mark("search-sources", sources)
        j.pause(2.0)
        j.click(sources.get_by_role("button", name=re.compile(r"^Hugging Face \d+")))
        results = page.get_by_test_id("results").locator("> button")
        target = results.filter(has_text="unsloth/Qwen3.8-27B-GGUF").first
        expect(target).to_be_visible(timeout=90_000)
        j.pause(1.2)
        j.click(target)
        dialog = page.get_by_role("dialog")
        expect(dialog.locator("[data-testid=variants] tbody tr").first).to_be_visible(timeout=60_000)
        j.mark("fit-list", dialog.locator("[data-testid=variants]"))
        j.pause(2.0)
        row = variant_row(dialog, page, "UD-Q4_K_XL").first
        check = row.get_by_role("button", name="Check fit")
        if check.count():
            j.click(check)
            expect(check).to_have_count(0, timeout=60_000)
        j.mark("fit-exact", row)
        j.pause(2.0)
        bigger = variant_row(dialog, page, "Q8_0").first
        if bigger.count():
            j.point(bigger)  # the size that no longer fits next to its context
            j.mark("fit-tight", bigger)
        j.pause(2.0)
        text = " ".join(row.inner_text().split())
        page.keyboard.press("Escape")
        j.pause(0.8)
        return text

    def get_and_run() -> str:
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        j.pause(0.8)
        cards = page.get_by_test_id("picks").locator("> div")
        card = cards.filter(has_text=pick).first if pick else cards.first
        j.point(card.get_by_role("button", name="Get & run"))
        j.mark("getrun-button", card.get_by_role("button", name="Get & run"))
        j.pause(1.2)
        j.click(card.get_by_role("button", name="Get & run"))
        dialog = page.get_by_role("dialog")
        j.fill(name_field(j, dialog), name)
        j.mark("getrun-name", dialog.get_by_label("Name clients use"))
        j.click(dialog.get_by_role("button", name="Get & run"))
        j.mark("job-start", dialog.locator("[data-job-state]"))
        log = j.wait_job(dialog, 3600)
        j.mark("job-done", dialog.locator("[data-job-state]"))
        j.pause(3.0)
        page.keyboard.press("Escape")
        return log.splitlines()[-1][:200] if log else ""

    def chat() -> str:
        j.go("chat")
        picker = page.get_by_label("Model", exact=True)
        expect(picker.locator(f"option[value='{name}']")).to_have_count(1, timeout=30_000)
        j.select(picker, name)
        box = page.get_by_label("Message", exact=True)
        j.fill(box, prompt)
        box.press("Enter")
        j.mark("answer-start")
        j.wait_answer()
        page.wait_for_timeout(400)
        j.mark("answer-done", page.get_by_test_id("message-stats").last)
        j.pause(2.5)
        stats = page.get_by_test_id("message-stats").last
        return stats.inner_text() if stats.count() else ""

    def side_by_side() -> str:
        if not compare_with:
            return "skipped: no --compare-with"
        j.click(page.get_by_role("button", name="Side by side"))
        j.select(page.get_by_label("Left model", exact=True), name)
        j.select(page.get_by_label("Right model", exact=True), compare_with)
        box = page.get_by_label("Message to both models")
        j.fill(box, "Explain a mixture-of-experts model in two sentences.")
        j.click(page.get_by_role("button", name="Send to both"))
        j.mark("compare-start")
        expect(page.get_by_test_id("assistant-message")).to_have_count(2, timeout=120_000)
        j.wait_streams()
        page.wait_for_timeout(400)
        j.mark("compare-done", page.get_by_test_id("message-stats").first)
        j.mark("compare-right", page.get_by_test_id("message-stats").last)
        j.pause(3.0)
        return ""

    def running() -> str:
        j.go("")
        expect(page.get_by_test_id("running").locator("> div").first).to_be_visible(timeout=30_000)
        j.mark("running-list", page.get_by_test_id("running"))
        j.pause(1.0)
        j.point(page.get_by_text("Monitor", exact=True))
        j.pause(3.0)
        return page.get_by_test_id("running").inner_text().replace("\n", " ")[:300]

    def clients() -> str:
        j.go("clients")
        j.pause(1.0)
        kilo = page.get_by_test_id("client-kilo")
        j.point(kilo.locator("select").first)
        j.mark("clients-kilo", kilo)
        j.mark("clients-default", kilo.locator("select").first)
        j.pause(3.0)
        return ""

    for title, action in [
        ("home", home),
        ("recommended", recommended),
        ("search", search),
        ("get-and-run", get_and_run),
        ("chat", chat),
        ("side-by-side", side_by_side),
        ("running", running),
        ("clients", clients),
    ]:
        if not j.run(title, action):
            break


def launch(j: Journey, name: str, prompt: str, compare_with: Optional[str], pick: Optional[str] = None) -> None:
    """The launch video's story, as a new user lives it: browse every source, see what fits, take the pick for this
    machine, Get & run, chat, compare, run several at once. Each scene keeps what it shows near the top of the screen,
    and each mark records the box of the element the video highlights."""
    page = j.page

    def to_top(target: Locator, offset: int = 64) -> None:
        page.evaluate("([el, off]) => window.scrollTo({top: el.getBoundingClientRect().top + window.scrollY - off, behavior: 'smooth'})",
                      [target.element_handle(), offset])
        page.wait_for_timeout(900)

    def search_card() -> Locator:
        return page.locator("main section").filter(has=page.get_by_label("Search models")).first

    def browse() -> str:
        page.goto(f"{j.base}/ui/#/discover")
        expect(page.get_by_text("Connected", exact=True)).to_be_visible(timeout=30_000)
        picks_ready(page)
        # Room below the page, so the search box can sit at the top of the screen while the query is typed (filming only).
        page.add_style_tag(content="main { padding-bottom: 100vh !important; }")
        j.pause(0.8)
        to_top(search_card())
        j.mark("search-card", search_card())
        box = page.get_by_label("Search models")
        j.mark("search-box", box)
        j.fill(box, "qwen3.8 27b", delay=110)
        j.pause(0.8)
        button = page.get_by_role("button", name="Search")
        j.mark("search-button", button)
        j.click(button)
        sources = page.get_by_test_id("result-sources")
        expect(sources).to_be_visible(timeout=90_000)
        page.wait_for_timeout(700)
        j.mark("browse-sources", sources)
        j.mark("browse-results", page.get_by_test_id("results"))
        j.pause(1.0)
        j.point(sources)
        j.pause(3.0)
        return " ".join(sources.inner_text().split())

    def versions() -> str:
        sources = page.get_by_test_id("result-sources")
        j.click(sources.get_by_role("button", name=re.compile(r"^Hugging Face \d+")))
        target = page.get_by_test_id("results").locator("> button").filter(has_text="unsloth/Qwen3.8-27B-GGUF").first
        expect(target).to_be_visible(timeout=90_000)
        j.pause(1.0)
        j.click(target)
        dialog = page.get_by_role("dialog")
        rows = dialog.locator("[data-testid=variants] tbody tr")
        expect(rows.first).to_be_visible(timeout=60_000)
        page.wait_for_timeout(500)
        j.mark("versions-dialog", dialog)
        j.mark("versions-head", dialog.locator("[data-testid=variants] thead th").nth(3))
        j.mark("versions-rows", dialog.locator("[data-testid=variants] tbody"))
        j.point(rows.nth(2).locator("td").nth(3))
        j.pause(3.0)
        tight = variant_row(dialog, page, "Q8_0").first
        j.point(tight.locator("td").nth(3))
        page.wait_for_timeout(400)
        j.mark("versions-tight", tight)
        j.mark("versions-tight-rows", dialog.locator("[data-testid=variants] tbody tr").filter(has=page.get_by_text("tight", exact=True)))
        j.pause(3.0)
        page.keyboard.press("Escape")
        j.pause(0.8)
        return ""

    def recommended() -> str:
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        page.wait_for_timeout(900)
        cards = page.get_by_test_id("picks").locator("> div")
        card = cards.filter(has_text=pick).first if pick else cards.first
        j.point(card.locator("p.font-semibold").first)
        j.mark("rec-card", card)
        j.pause(2.5)
        button = card.get_by_role("button", name="Get & run")
        j.point(button)
        j.mark("getrun-button", button)
        j.pause(1.2)
        j.click(button)
        dialog = page.get_by_role("dialog")
        j.fill(name_field(j, dialog), name)
        j.click(dialog.get_by_role("button", name="Get & run"))
        job = dialog.locator("[data-job-state]")
        expect(job).to_be_visible(timeout=30_000)
        page.wait_for_timeout(900)
        j.mark("job-start", job)
        j.mark("job-status", job.locator("> div").first)
        j.mark("job-progress", job.get_by_role("progressbar"))
        log = j.wait_job(dialog, 3600)
        j.mark("job-done", job)
        j.mark("job-done-status", job.locator("> div").first)
        j.pause(3.0)
        page.keyboard.press("Escape")
        return log.splitlines()[-1][:200] if log else ""

    def chat() -> str:
        j.go("chat")
        picker = page.get_by_label("Model", exact=True)
        expect(picker.locator(f"option[value='{name}']")).to_have_count(1, timeout=30_000)
        j.select(picker, name)
        box = page.get_by_label("Message", exact=True)
        j.fill(box, prompt)
        box.press("Enter")
        j.mark("answer-start")
        j.wait_answer()
        page.wait_for_timeout(400)
        j.mark("answer-done", page.get_by_test_id("message-stats").last)
        j.mark("answer", page.get_by_test_id("assistant-message").last)
        j.pause(2.5)
        stats = page.get_by_test_id("message-stats").last
        return stats.inner_text() if stats.count() else ""

    def compare() -> str:
        if not compare_with:
            return "skipped: no --compare-with"
        j.click(page.get_by_role("button", name="Side by side"))
        j.select(page.get_by_label("Left model", exact=True), name)
        j.select(page.get_by_label("Right model", exact=True), compare_with)
        box = page.get_by_label("Message to both models")
        j.fill(box, "Explain a mixture-of-experts model in two sentences.")
        j.click(page.get_by_role("button", name="Send to both"))
        j.mark("compare-start")
        expect(page.get_by_test_id("assistant-message")).to_have_count(2, timeout=120_000)
        j.wait_streams()
        page.wait_for_timeout(400)
        j.mark("compare-done", page.get_by_test_id("message-stats").first)
        j.mark("compare-right", page.get_by_test_id("message-stats").last)
        j.pause(3.0)
        return ""

    def several() -> str:
        j.go("")
        running = page.get_by_test_id("running")
        expect(running.locator("> div")).to_have_count(2, timeout=30_000)
        page.wait_for_timeout(500)
        j.mark("running-list", running)
        j.point(running.locator("> div").last)
        j.pause(3.0)
        return " ".join(running.inner_text().split())[:300]

    for title, action in [
        ("browse", browse),
        ("versions", versions),
        ("recommended", recommended),
        ("chat", chat),
        ("compare", compare),
        ("several", several),
    ]:
        if not j.run(title, action):
            break


def guide(j: Journey, prompt: str) -> None:
    """The README's first-model guide on a fresh install: Home's welcome, Start a quick chat, Get & run, Open Chat, and
    one of Chat's example questions. Each mark records the box of the element the video highlights."""
    page = j.page

    def welcome() -> str:
        page.goto(f"{j.base}/ui/#/")
        card = page.get_by_test_id("onboarding")
        expect(card).to_be_visible(timeout=30_000)
        expect(card.get_by_text("Checking engines")).to_have_count(0, timeout=30_000)
        page.wait_for_timeout(800)
        j.mark("welcome", card)
        j.mark("welcome-hint", card.locator("p").first)
        j.pause(3.0)
        return " ".join(card.inner_text().split())[:300]

    def quick_chat() -> str:
        button = page.get_by_role("button", name="Start a quick chat")
        j.point(button)
        j.mark("quick-chat", button)
        j.pause(1.2)
        j.click(button)
        dialog = page.get_by_role("dialog")
        sizes = dialog.locator("dl").first
        expect(sizes).to_be_visible(timeout=30_000)
        # The vision projector's size comes from the model's repo a moment later: film the dialog once it is there.
        expect(sizes).to_contain_text("vision projector", timeout=30_000)
        page.wait_for_timeout(600)
        j.mark("quick-dialog", dialog)
        j.mark("quick-download", dialog.locator("dl").first)
        j.pause(2.5)
        return " ".join(dialog.inner_text().split())[:300]

    def get_and_run() -> str:
        dialog = page.get_by_role("dialog")
        button = dialog.get_by_role("button", name="Get & run", exact=True)
        j.point(button)
        j.mark("getrun-button", button)
        j.pause(1.0)
        j.click(button)
        job = dialog.locator("[data-job-state]")
        expect(job).to_be_visible(timeout=30_000)
        j.mark("job-start", job)
        text = j.wait_job(dialog, 1800)
        page.wait_for_timeout(600)
        j.mark("job-done", dialog.locator("[data-job-state]"))
        j.pause(1.5)
        return " ".join(text.split())[:200]

    def chat() -> str:
        dialog = page.get_by_role("dialog")
        link = dialog.get_by_role("link", name="Open Chat")
        j.point(link)
        j.mark("open-chat", link)
        j.pause(1.0)
        j.click(link)
        examples = page.get_by_label("Example questions")
        expect(examples).to_be_visible(timeout=30_000)
        page.wait_for_timeout(600)
        j.mark("chat-empty", examples.locator("xpath=..").locator("p"))
        j.mark("examples", examples)
        j.pause(3.0)
        example = examples.get_by_role("button", name=prompt)
        j.point(example)
        j.mark("example", example)
        j.pause(0.8)
        j.click(example)
        j.mark("asked")
        answer = j.wait_answer()
        page.wait_for_timeout(400)
        j.mark("answer", page.get_by_test_id("assistant-message").last)
        j.mark("answer-done", page.get_by_test_id("message-stats").last)
        j.pause(4.0)
        stats = page.get_by_test_id("message-stats").last
        return (stats.inner_text() if stats.count() else "") + " | " + answer[:120]

    for title, action in [("welcome", welcome), ("quick chat", quick_chat), ("get and run", get_and_run), ("chat", chat)]:
        if not j.run(title, action):
            break


def write_report(j: Journey, out: Path, args: argparse.Namespace, seconds: float) -> bool:
    ok = all(s.ok for s in j.steps) and len(j.steps) > 0 and not j.console
    report = {
        "ok": ok,
        "story": args.story,
        "base_url": args.base_url,
        "engine": args.engine,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "seconds": round(seconds, 1),
        "facts": j.facts,
        "steps": [asdict(s) for s in j.steps],
        "console_errors": j.console,
        "failed_requests": j.failed,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        f"# {'New-user journey' if args.story == 'new-user' else 'Demo take'}: {'passed' if ok else 'FAILED'}",
        "",
        f"{report['platform']}, engine {args.engine}, {report['seconds']} s in all.",
        "",
        "| Step | Result | Time | What happened |",
        "| --- | --- | --- | --- |",
    ]
    for s in j.steps:
        note = s.note.replace("|", "/").replace("\n", " ")
        lines.append(f"| {s.name} | {'ok' if s.ok else 'FAILED'} | {s.seconds} s | {note} |")
    if j.console:
        lines += ["", "Console errors:", ""] + [f"- {e}" for e in j.console]
    if j.failed:
        lines += ["", "Failed requests:", ""] + [f"- {e}" for e in j.failed]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return ok


def main() -> int:
    # A model's answer can hold characters a Windows console cannot print (an emoji): print them escaped, not crash.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--story", choices=["new-user", "demo", "launch", "guide"], default="new-user")
    parser.add_argument("--engine", choices=sorted(MODELS), default="llamacpp")
    parser.add_argument("--name", default=None, help="the name the model answers to (local/chat; local/coder in the demo)")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--compare-with", default=None, help="demo: a second name or profile for the side-by-side scene")
    parser.add_argument("--pick", default=None, help="demo: Get & run the coding pick whose name contains this (default: the first)")
    parser.add_argument("--out", default="journey-report")
    parser.add_argument("--video", action="store_true", help="also save Playwright's video of the session")
    parser.add_argument("--record", action="store_true", help="film it for the launch videos: pointer, pace, frames and a timeline")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--pace", type=float, default=None, help="pause between actions, as a multiple of a natural pace (0 = none; 1 when recording)")
    parser.add_argument("--width", type=int, default=None, help="CSS pixels (1440; 1280 when recording)")
    parser.add_argument("--height", type=int, default=None, help="CSS pixels (900; 720 when recording)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pace = args.pace if args.pace is not None else (1.0 if args.record else 0.0)
    # Recording: a 1280x720 layout painted at 1.5x gives sharp 1920x1080 frames with text large enough for video.
    width, height = args.width or (1280 if args.record else 1440), args.height or (720 if args.record else 900)
    scale = 1.5 if args.record else 1
    filmed = args.story in ("demo", "launch")
    name = args.name or ("local/coder" if filmed else "local/chat")
    prompt = args.prompt or ("Write a Python function that checks whether a number is prime." if filmed else "Name three primary colors.")
    started = time.monotonic()
    with sync_playwright() as pw:
        # The screencast captures CSS pixels whatever the emulated pixel ratio; forcing the ratio in the browser gives
        # true 1920x1080 frames of the 1280x720 layout, so text stays sharp in a 1080p video.
        browser = pw.chromium.launch(headless=not args.headed, args=[f"--force-device-scale-factor={scale}"] if args.record else [])
        size = {"width": width, "height": height}
        context = browser.new_context(
            viewport=size,
            device_scale_factor=scale,
            **({"record_video_dir": str(out), "record_video_size": size} if args.video else {}),
        )
        if args.record:
            context.add_init_script(POINTER_JS)
        page = context.new_page()
        recorder = Recorder(context, page, out, (int(width * scale), int(height * scale))) if args.record else None
        if recorder:
            recorder.scale = scale
        j = Journey(page, args.base_url, out, pace, recorder)
        try:
            if args.story == "demo":
                demo(j, name, prompt, args.compare_with, args.pick)
            elif args.story == "launch":
                launch(j, name, prompt, args.compare_with, args.pick)
            elif args.story == "guide":
                guide(j, args.prompt or "Write a short, friendly note inviting my neighbours to a barbecue")
            else:
                new_user(j, args.engine, MODELS[args.engine], name, prompt)
        finally:
            if recorder:
                recorder.finish(j.steps)
            context.close()
            browser.close()
    return 0 if write_report(j, out, args, time.monotonic() - started) else 1


if __name__ == "__main__":
    sys.exit(main())

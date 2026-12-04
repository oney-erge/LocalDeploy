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

Needs Playwright with Chromium (`python -m playwright install chromium`).
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from playwright.sync_api import Locator, Page, expect, sync_playwright

# A small model a CPU runner downloads and answers with in seconds.
MODELS = {
    "llamacpp": {"source": "huggingface", "query": "SmolLM2-135M-Instruct-GGUF", "card": "bartowski/SmolLM2-135M-Instruct-GGUF", "variant": "Q4_0"},
    "ollama": {"source": "ollama", "query": "smollm2", "card": "smollm2", "variant": "135m"},
}
JOB_END = ("done", "failed", "error", "cancelled")


@dataclass
class Step:
    name: str
    ok: bool = False
    seconds: float = 0.0
    note: str = ""
    screenshot: str = ""
    console_errors: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)


class Journey:
    def __init__(self, page: Page, base: str, out: Path, pace: float) -> None:
        self.page, self.base, self.out, self.pace = page, base.rstrip("/"), out, pace
        self.steps: list[Step] = []
        self.console: list[str] = []
        self.failed: list[str] = []
        self.facts: dict[str, Any] = {}
        page.on("console", lambda msg: msg.type == "error" and self.console.append(msg.text[:400]))
        page.on("pageerror", lambda exc: self.console.append(f"page error: {exc}"[:400]))
        page.on("requestfailed", lambda req: self.failed.append(f"{req.method} {req.url} ({req.failure})"[:400]))
        page.on("response", lambda res: res.status >= 500 and self.failed.append(f"{res.request.method} {res.url} -> {res.status}"[:400]))
        page.on("dialog", lambda dialog: dialog.accept())

    def pause(self, seconds: float = 0.6) -> None:
        if self.pace:
            self.page.wait_for_timeout(seconds * 1000 * self.pace)

    def go(self, route: str) -> None:
        self.page.goto(f"{self.base}/ui/#/{route}")
        expect(self.page.locator("main h1").first).to_be_visible(timeout=20_000)

    def run(self, name: str, action: Callable[[], Optional[str]]) -> bool:
        step = Step(name)
        console_at, failed_at = len(self.console), len(self.failed)
        started = time.monotonic()
        print(f"-> {name}", flush=True)
        try:
            step.note = action() or ""
            step.ok = True
        except Exception as exc:  # noqa: BLE001 - the report records every failure, whatever it is
            step.note = f"{type(exc).__name__}: {exc}".splitlines()[0][:600]
            traceback.print_exc()
        step.seconds = round(time.monotonic() - started, 1)
        shot = self.out / f"{len(self.steps) + 1:02d}-{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')}.png"
        try:
            self.page.screenshot(path=str(shot), full_page=True)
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


def journey(j: Journey, engine: str, model: dict[str, str], name: str, prompt: str) -> None:
    page = j.page

    def first_open() -> str:
        page.goto(f"{j.base}/ui/")
        expect(page.get_by_text("Connected", exact=True)).to_be_visible(timeout=30_000)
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
            expect(welcome.get_by_text(re.compile(r"Ollama installed|Ollama"))).to_be_visible(timeout=10_000)
            return "Ollama is bundled"
        install = welcome.get_by_role("button", name="Install llama.cpp")
        if install.count() == 0:
            return "llama.cpp was already installed"
        install.click()
        log = j.wait_job(welcome, 900)
        expect(welcome.get_by_text(re.compile(r"llama\.cpp .*installed"))).to_be_visible(timeout=30_000)
        return log.splitlines()[-1][:200] if log else ""

    def recommendations() -> str:
        j.go("discover")
        picks = page.get_by_test_id("picks")
        expect(picks.locator("> div").first.or_(page.get_by_text("No model fits this machine"))).to_be_visible(timeout=180_000)
        seen = []
        for tab in ("Chat", "Fast helper", "Embeddings"):
            page.get_by_role("tab", name=tab).click()
            expect(picks.locator("> div").first.or_(page.get_by_text("No model fits this machine"))).to_be_visible(timeout=180_000)
            first = picks.locator("> div p.font-semibold").first
            seen.append(f"{tab}: {first.inner_text() if first.count() else 'none fits'}")
            j.pause(1.0)
        return "; ".join(seen)

    def search_everywhere() -> str:
        page.get_by_label("Search models").fill("qwen3")
        page.get_by_role("button", name="Search").click()
        results = page.get_by_test_id("results").locator("> button")
        expect(results.first).to_be_visible(timeout=90_000)
        sources = sorted({results.nth(i).locator("span").nth(1).inner_text() for i in range(min(results.count(), 30))})
        j.pause(1.0)
        return f"{results.count()} results for qwen3 from {', '.join(sources)}"

    def open_model() -> str:
        form = page.locator("form").filter(has=page.get_by_label("Search models"))
        form.get_by_label("Search models").fill(model["query"])
        form.get_by_label("Source").select_option(model["source"])
        form.get_by_label("Use", exact=True).select_option("chat")
        form.get_by_role("button", name="Search").click()
        card = page.get_by_test_id("results").locator("> button").filter(has_text=model["card"]).first
        expect(card).to_be_visible(timeout=90_000)
        j.pause()
        card.click()
        dialog = page.get_by_role("dialog")
        row = dialog.locator("[data-testid=variants] tbody tr").filter(has=page.locator("td:first-child", has_text=re.compile(rf"^{re.escape(model['variant'])}$", re.I)))
        expect(row).to_be_visible(timeout=60_000)
        check = row.get_by_role("button", name="Check fit")
        if check.count():
            check.click()
        expect(row.get_by_text(re.compile(r"^(fits|tight|won't fit)$"))).to_be_visible(timeout=60_000)
        j.pause(1.0)
        return row.inner_text().replace("\n", " ")

    def get_and_run() -> str:
        dialog = page.get_by_role("dialog")
        row = dialog.locator("[data-testid=variants] tbody tr").filter(has=page.locator("td:first-child", has_text=re.compile(rf"^{re.escape(model['variant'])}$", re.I)))
        row.get_by_role("button", name="Get & run").click()
        dialog.get_by_label("Name clients use").fill(name)
        j.pause()
        dialog.get_by_role("button", name="Get & run").click()
        log = j.wait_job(dialog, 1200)
        j.pause(1.5)
        page.keyboard.press("Escape")
        return " | ".join(line for line in log.splitlines()[-4:] if line.strip())[:400]

    def chat() -> str:
        j.go("chat")
        picker = page.get_by_label("Model", exact=True)
        expect(picker.locator(f"option[value='{name}']")).to_have_count(1, timeout=30_000)
        picker.select_option(name)
        box = page.get_by_label("Message", exact=True)
        box.fill(prompt)
        j.pause()
        box.press("Enter")
        answer = page.get_by_test_id("assistant-message").last
        expect(answer).to_be_visible(timeout=60_000)
        expect(page.get_by_role("button", name="Send")).to_be_visible(timeout=300_000)
        text = answer.inner_text().strip()
        if len(text) < 2:
            raise AssertionError("the answer is empty")
        stats = page.get_by_test_id("message-stats").last
        j.facts["chat_stats"] = stats.inner_text() if stats.count() else ""
        j.pause(2.0)
        return f"{text[:120]!r} {j.facts['chat_stats']}"

    def monitor() -> str:
        j.go("")
        running = page.get_by_test_id("running")
        row = running.locator("> div").first
        expect(row).to_be_visible(timeout=30_000)
        j.facts["deployment"] = row.locator("span.font-medium").first.inner_text()
        expect(page.locator("table").filter(has=page.get_by_text("Recent requests"))).to_be_visible(timeout=30_000)
        j.pause(2.0)
        return row.inner_text().replace("\n", " ")

    def stop() -> str:
        running = page.get_by_test_id("running")
        running.locator("> div").filter(has_text=j.facts["deployment"]).get_by_role("button", name="Stop").click()
        expect(page.get_by_text("Nothing is loaded")).to_be_visible(timeout=60_000)
        j.pause()
        return f"stopped {j.facts['deployment']}"

    def delete_deployment() -> str:
        dep = j.facts["deployment"]
        j.go("run")
        card = page.get_by_test_id(f"deployment-{dep}")
        expect(card).to_be_visible(timeout=30_000)
        j.pause()
        card.get_by_role("button", name=f"Delete {dep}").click()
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
        row.get_by_role("button", name=re.compile(r"^Delete ")).click()
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_text(re.compile(r"This frees"))).to_be_visible(timeout=30_000)
        frees = dialog.get_by_text(re.compile(r"This frees")).inner_text()
        dialog.get_by_role("button", name=re.compile(r"^Delete( anyway)?$")).click()
        expect(dialog).to_have_count(0, timeout=60_000)
        expect(table.locator("tbody tr").filter(has_text=label)).to_have_count(0, timeout=30_000)
        return f"{label}: {frees}"

    steps: list[tuple[str, Callable[[], Optional[str]]]] = [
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
    ]
    for title, action in steps:
        if not j.run(title, action):
            break


def write_report(j: Journey, out: Path, args: argparse.Namespace, seconds: float) -> bool:
    ok = all(s.ok for s in j.steps) and len(j.steps) > 0 and not j.console
    report = {
        "ok": ok,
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
        f"# New-user journey: {'passed' if ok else 'FAILED'}",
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", choices=sorted(MODELS), default="llamacpp")
    parser.add_argument("--name", default="local/chat", help="the name the model answers to")
    parser.add_argument("--prompt", default="Name three primary colors.")
    parser.add_argument("--out", default="journey-report")
    parser.add_argument("--video", action="store_true", help="also record a video of the session")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--pace", type=float, default=0.0, help="pause between actions, as a multiple of a natural pace (0 = none)")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        size = {"width": args.width, "height": args.height}
        context = browser.new_context(viewport=size, **({"record_video_dir": str(out), "record_video_size": size} if args.video else {}))
        page = context.new_page()
        j = Journey(page, args.base_url, out, args.pace)
        try:
            journey(j, args.engine, MODELS[args.engine], args.name, args.prompt)
        finally:
            context.close()
            browser.close()
    return 0 if write_report(j, out, args, time.monotonic() - started) else 1


if __name__ == "__main__":
    sys.exit(main())

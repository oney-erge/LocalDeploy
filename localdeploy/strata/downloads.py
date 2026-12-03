"""Download a Strata model (and its engine) with live progress.

Uses the same machine interface Strata's desktop app uses: the model installer's
``--yes --no-start --output jsonl`` mode. What to fetch comes from
``strata launch --plan`` (so a new model needs no change here), and files already on
disk are never downloaded again (Strata resumes ``.part`` files itself).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import catalog, cli
from ..jobs import Job
from .profile import launch_flags, strata_block

_VISION_WORD = {"off": "no", "on": "yes", "gpu": "gpu", "cpu": "cpu"}


def logs_dir() -> Path:
    path = Path(os.getenv("LOCALDEPLOY_LOG_DIR") or Path(__file__).resolve().parents[2] / "logs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def plan_for(profile: Dict[str, Any], extra: Optional[List[str]] = None) -> Dict[str, Any]:
    """``strata launch --plan --output json`` for this profile's block."""
    return cli.launch_json(["--plan", *launch_flags(strata_block(profile)), *(extra or [])], timeout=180)


def installer_python(terminal: Path) -> Path:
    for candidate in (terminal / "python" / "python.exe", terminal / "python" / "bin" / "python3", terminal / "python" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Strata's bundled Python was not found under {terminal}.")


def setup_argv(block: Dict[str, Any], plan: Dict[str, Any], terminal: Path) -> List[str]:
    """Arguments for the model installer (download only), derived from the profile and Strata's own plan."""
    parts = {p.get("kind") for p in ((plan.get("plan") or {}).get("download") or {}).get("parts", [])}
    argv = [str(installer_python(terminal)), str(terminal / "setup.py"), "--yes", "--no-start", "--output", "jsonl"]
    if block.get("family"):
        argv += ["--family", str(block["family"])]
    if block.get("model"):
        argv += ["--model", str(block["model"])]
    vision = str(block.get("vision") or "off").lower()
    argv += ["--vision", _VISION_WORD.get(vision, "no")]
    if "dflash2" in parts:
        argv += ["--drafter", "dflash2"]  # the plan says the drafter is its own small download, not the 5 GB MTP layer
    if block.get("data_dir"):
        argv += ["--data-dir", str(block["data_dir"])]
    if block.get("model_path"):
        argv += ["--gguf-dir", str(block["model_path"])]
    if block.get("custom_label"):
        argv += ["--custom-label", str(block["custom_label"])]
    return argv


def installer_env(terminal: Path) -> Dict[str, str]:
    env = {
        "STRATA_CONTROL_INSTALL": "1", "STRATA_NEED_ENGINE": "1", "PYTHONNOUSERSITE": "1",
        "STRATA_INSTALL_DIR": os.getenv("STRATA_INSTALL_DIR") or str(cli.data_root() / "install"),
        "PYTHONPATH": str(terminal),
    }
    return env


class _Progress:
    """Turns the installer's per-file byte events into one overall percent, speed and ETA."""

    def __init__(self, expected_bytes: float) -> None:
        self.expected = expected_bytes
        self.done: Dict[str, float] = {}
        self.total: Dict[str, float] = {}
        self.samples: List[tuple] = []

    def feed(self, label: str, done: float, total: float) -> Dict[str, Any]:
        self.done[label] = max(self.done.get(label, 0.0), done)
        self.total[label] = max(self.total.get(label, 0.0), total)
        grand_done = sum(self.done.values())
        grand_total = max(self.expected, sum(self.total.values()))
        now = time.monotonic()
        self.samples.append((now, grand_done))
        self.samples = [s for s in self.samples if now - s[0] <= 60]
        speed = 0.0
        if len(self.samples) > 1 and self.samples[-1][0] > self.samples[0][0]:
            speed = (self.samples[-1][1] - self.samples[0][1]) / (self.samples[-1][0] - self.samples[0][0])
        eta = (grand_total - grand_done) / speed if speed > 1e5 else None
        return {
            "percent": round(100.0 * grand_done / grand_total, 1) if grand_total else None,
            "done_gb": round(grand_done / 1e9, 2), "total_gb": round(grand_total / 1e9, 2),
            "mb_per_s": round(speed / 1e6, 1), "eta_seconds": round(eta) if eta else None, "file": label,
        }


def ensure_engine(job: Job) -> None:
    """Install the engine for this GPU if none is active (``strata update --no-control``)."""
    if cli.active_engine():
        job.log("Engine already installed.")
        return
    job.update(phase="engine", message="Downloading the Strata engine for this GPU…")
    exe = cli.find_strata()
    proc = subprocess.Popen(
        [str(exe), "update", "--no-control", "--output", "jsonl"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=cli.clean_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    job.procs.append(proc)
    last: Dict[str, Any] = {}
    for line in proc.stdout or []:
        job.check_cancel()
        try:
            event = json.loads(line)
        except ValueError:
            continue
        last = event
        if event.get("event") == "progress":
            job.update(percent=float(event.get("percent") or 0) * 0.02, message=f"Engine {event.get('percent', 0)}%")
        elif event.get("message"):
            job.log(str(event["message"]))
    if proc.wait() != 0 or not cli.active_engine():
        raise RuntimeError(f"The engine could not be installed: {last.get('message') or last.get('error') or 'see `strata update`'}")
    job.log("Engine installed.")


def _recent_part_file(folder: Optional[str]) -> Optional[Path]:
    """A ``.part`` file written in the last 20 s means another downloader owns this folder."""
    if not folder or not Path(folder).is_dir():
        return None
    for part in Path(folder).glob("*.part"):
        if time.time() - part.stat().st_mtime < 20:
            return part
    return None


def run_download(job: Job, profile: Dict[str, Any]) -> Dict[str, Any]:
    block = strata_block(profile)
    terminal = cli.terminal_dir()
    if terminal is None:
        raise RuntimeError("Strata is not installed. Run scripts/install-strata.ps1 (or POST /strata/install).")
    job.update(phase="plan", message="Asking Strata what to download…")
    plan = plan_for(profile)
    if not plan.get("ok"):
        raise RuntimeError(f"strata launch --plan failed: {(plan.get('error') or {}).get('message') or plan}")
    info = (plan.get("plan") or {}).get("download") or {}
    model_info = (plan.get("plan") or {}).get("model") or {}
    job.log(info.get("text") or "Plan ready.")
    state = catalog.installed_state(block.get("family"), block.get("model"))
    if state["complete"] and not info.get("parts"):
        job.log("Model files are already complete.")
        return {"already_installed": True, **state}
    busy = _recent_part_file(state.get("folder") or model_info.get("folder"))
    if busy is not None:
        raise RuntimeError(f"Another downloader is already writing {busy.name}. Wait for it to finish; the files are reused.")

    ensure_engine(job)
    job.check_cancel()

    expected = float(info.get("gb") or 0) * 1e9
    progress = _Progress(expected)
    argv = setup_argv(block, plan, terminal)
    job.update(phase="model", message=f"Downloading {model_info.get('title') or block.get('model')}…")
    job.log("installer: " + " ".join(argv[1:]))
    err_path = logs_dir() / f"strata-download-{job.id}.err.log"
    with open(err_path, "ab") as err_handle:
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=err_handle, text=True, encoding="utf-8", errors="replace",
            cwd=str(terminal), env=cli.clean_env(installer_env(terminal)), stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        job.procs.append(proc)
        last_log = 0.0
        for line in proc.stdout or []:
            job.check_cancel()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("event")
            if kind == "progress" and event.get("total_bytes"):
                stats = progress.feed(str(event.get("label")), float(event.get("done_bytes") or 0), float(event["total_bytes"]))
                job.update(percent=stats["percent"], metrics=stats, message=f"{stats['done_gb']} of {stats['total_gb']} GB at {stats['mb_per_s']} MB/s")
                if time.monotonic() - last_log > 60:
                    last_log = time.monotonic()
                    job.log(f"{stats['done_gb']}/{stats['total_gb']} GB ({stats['percent']}%) {stats['mb_per_s']} MB/s")
            elif kind == "step":
                job.log(f"step {event.get('n')}: {event.get('title')}")
            elif kind in {"warning", "error"}:
                job.log(f"{kind}: {event.get('message') or event}")
        code = proc.wait()
    if code != 0:
        tail = ""
        try:
            tail = [ln for ln in err_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][-1]
        except (OSError, IndexError):
            pass
        raise RuntimeError(f"The model installer stopped (exit {code}). {tail}".strip())
    final = catalog.installed_state(block.get("family"), block.get("model"))
    if not final["complete"]:
        raise RuntimeError(f"Installer finished but the model files are incomplete: {final}")
    job.log("Download complete and verified by Strata.")
    return {"already_installed": False, **final}

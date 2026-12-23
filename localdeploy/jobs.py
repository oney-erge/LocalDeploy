"""Tiny in-process job runner for long operations (downloads, deploys, installs, benchmarks, tuning).

Each job runs on its own thread and records phase, percent and a rolling log so the
UI (or a script) can poll ``GET /hub/jobs/{id}`` (or ``/strata/jobs/{id}``). Jobs survive a browser reload but
not a server restart; the work they started (a download, a running server) does.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional


_LOG = logging.getLogger(__name__)


class JobCancelled(Exception):
    pass


class Job:
    def __init__(self, kind: str, label: str, profile: Optional[str] = None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.label, self.profile = kind, label, profile
        self.state = "queued"  # queued | running | done | failed | cancelled
        self.phase = ""
        self.percent: Optional[float] = None
        self.message = ""
        self.result: Any = None
        self.error: Optional[str] = None
        self.metrics: Dict[str, Any] = {}  # speed, eta, bytes ... free-form, shown by the UI
        self.lines: Deque[str] = deque(maxlen=500)
        self.created = time.time()
        self.started: Optional[float] = None
        self.finished: Optional[float] = None
        self.cancel_event = threading.Event()
        self.procs: List[Any] = []
        self._lock = threading.Lock()

    def log(self, text: str) -> None:
        with self._lock:
            self.lines.append(f"{time.strftime('%H:%M:%S')} {text.rstrip()}")

    def update(self, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                if key == "metrics":
                    self.metrics.update(value)
                else:
                    setattr(self, key, value)

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()

    def to_dict(self, tail: int = 80) -> Dict[str, Any]:
        with self._lock:
            end = self.finished or time.time()
            return {
                "id": self.id, "kind": self.kind, "label": self.label, "profile": self.profile,
                "state": self.state, "phase": self.phase, "percent": self.percent, "message": self.message,
                "result": self.result, "error": self.error, "metrics": dict(self.metrics),
                "elapsed_seconds": round(end - self.started, 1) if self.started else 0.0,
                "log": list(self.lines)[-tail:],
            }


_JOBS: Dict[str, Job] = {}
_LOCK = threading.Lock()
_MAX_KEPT = 40


def submit(kind: str, label: str, target: Callable[[Job], Any], profile: Optional[str] = None) -> Job:
    job = Job(kind, label, profile)
    with _LOCK:
        _JOBS[job.id] = job
        for stale in sorted((j for j in _JOBS.values() if j.finished), key=lambda j: j.finished or 0)[: max(0, len(_JOBS) - _MAX_KEPT)]:
            _JOBS.pop(stale.id, None)

    def run() -> None:
        job.update(state="running", started=time.time())
        try:
            job.update(result=target(job))
            job.update(state="done", percent=100.0 if job.percent is not None else None)
        except JobCancelled:
            job.update(state="cancelled", message="Cancelled.")
            job.log("cancelled")
        except Exception as exc:  # noqa: BLE001 - a job must always end in a terminal state
            _LOG.warning("%s failed", job.label, exc_info=True)  # where in the code: for the server's log, not its user
            job.log(f"FAILED: {exc}")
            job.update(state="failed", error=str(exc) or exc.__class__.__name__)  # last: its log is complete by then
        finally:
            job.update(finished=time.time())

    threading.Thread(target=run, name=f"localdeploy-job-{job.kind}-{job.id}", daemon=True).start()
    return job


def get(job_id: str) -> Optional[Job]:
    with _LOCK:
        return _JOBS.get(job_id)


def all_jobs() -> List[Job]:
    with _LOCK:
        return sorted(_JOBS.values(), key=lambda j: j.created, reverse=True)


def active(kind: Optional[str] = None, profile: Optional[str] = None) -> Optional[Job]:
    for job in all_jobs():
        if job.state in {"queued", "running"} and (kind is None or job.kind == kind) and (profile is None or job.profile == profile):
            return job
    return None


def cancel(job_id: str) -> bool:
    job = get(job_id)
    if not job or job.state not in {"queued", "running"}:
        return False
    job.cancel_event.set()
    for proc in list(job.procs):
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            pass
    return True

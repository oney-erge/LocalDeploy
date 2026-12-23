"""Waiting for a background job in a test."""
from __future__ import annotations

import time
from typing import Any, Dict

from localdeploy import jobs


def ended(job_id: str, seconds: float = 60) -> Dict[str, Any]:
    """The job once it has ended. The limit only stops a job that hangs: a busy computer may need far longer than usual."""
    deadline = time.monotonic() + seconds
    while True:
        job = jobs.get(job_id)
        assert job, f"no job {job_id}"
        if job.finished:
            return job.to_dict(tail=200)
        assert time.monotonic() < deadline, f"still {job.state} after {seconds} s: {job.label}"
        time.sleep(0.01)

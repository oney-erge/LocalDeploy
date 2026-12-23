"""Resumable, checksum-verified downloads used by engine installers and the model library."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


from .. import internet
from ..utils import offline_mode


class DownloadError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            data = handle.read(chunk)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def fetch(url: str, dest: Path, sha256: Optional[str] = None, job: Any = None, headers: Optional[Dict[str, str]] = None,
          label: Optional[str] = None) -> Path:
    """Download ``url`` to ``dest`` with resume (a ``.part`` file) and an optional SHA-256 check.

    Progress goes to ``job`` (percent, speed, ETA) when given. A finished file whose checksum matches is reused.
    """
    if offline_mode():
        raise DownloadError("OFFLINE=true: downloads are switched off.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = (sha256 or "").lower().removeprefix("sha256:") or None
    if dest.exists() and (not expected or sha256_file(dest) == expected):
        if job:
            job.log(f"already downloaded: {dest.name}")
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req_headers = dict(headers or {})
    if have:
        req_headers["Range"] = f"bytes={have}-"
    name = label or dest.name
    with internet.get(url, headers=req_headers, stream=True, timeout=(10, 120), allow_redirects=True) as resp:
        if resp.status_code == 416:  # already complete
            pass
        elif resp.status_code not in (200, 206):
            raise DownloadError(f"HTTP {resp.status_code} downloading {name}")
        else:
            if resp.status_code == 200:
                have = 0
            total = have + int(resp.headers.get("Content-Length") or 0)
            mode = "ab" if have else "wb"
            started, done, last = time.time(), have, 0.0
            with open(part, mode) as out:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if job:
                        job.check_cancel()
                    if not chunk:
                        continue
                    out.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if job and now - last > 1:
                        last = now
                        speed = (done - have) / max(0.1, now - started)
                        eta = (total - done) / speed if speed and total else None
                        job.update(percent=round(100 * done / total, 1) if total else None, message=f"Downloading {name}",
                                   metrics={"bytes": done, "total_bytes": total, "speed_mb_s": round(speed / 1e6, 1),
                                            "eta_seconds": int(eta) if eta else None})
    if expected:
        actual = sha256_file(part)
        if actual != expected:
            part.unlink(missing_ok=True)
            raise DownloadError(f"Checksum mismatch for {name}: expected {expected[:16]}…, got {actual[:16]}…")
        if job:
            job.log(f"SHA-256 verified: {name}")
    os.replace(part, dest)
    return dest

"""A download queue that survives a gateway restart.

One download runs at a time (a single network link is the bottleneck). Each item is stored in the hub's state
database; an interrupted item is queued again when the gateway starts, and partial files resume. Kinds:

- ``ollama``: ``ollama pull <tag>`` through Ollama's API;
- ``hf``: one GGUF quant (all split parts, and an optional vision projector) into LocalDeploy's model folder;
- ``hf-repo``: a safetensors repository into the Hugging Face cache inside WSL (for vLLM and Afterimage);
- ``strata``: a Strata model through Strata's own downloader.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Dict, List, Optional



from .. import jobs
from . import state

_LOCK = threading.Lock()
_WORKER: Optional[threading.Thread] = None
_WAKE = threading.Event()


def _table() -> None:
    with state._db() as conn:  # noqa: SLF001 - the queue lives in the hub's state database
        conn.execute("""CREATE TABLE IF NOT EXISTS downloads (
            id TEXT PRIMARY KEY, kind TEXT, ref TEXT, spec TEXT, status TEXT, job_id TEXT, error TEXT,
            result TEXT, created REAL, updated REAL)""")


def _row(row: Any) -> Dict[str, Any]:
    out = dict(row)
    for key in ("spec", "result"):
        if out.get(key):
            try:
                out[key] = json.loads(out[key])
            except ValueError:
                pass
    job = jobs.get(out.get("job_id") or "")
    if job:
        out["progress"] = {k: v for k, v in job.to_dict(tail=3).items() if k in ("percent", "metrics", "message", "phase", "log")}
    return out


def items() -> List[Dict[str, Any]]:
    _table()
    with state._db() as conn:  # noqa: SLF001
        return [_row(r) for r in conn.execute("SELECT * FROM downloads ORDER BY created DESC LIMIT 100")]


def get(item_id: str) -> Optional[Dict[str, Any]]:
    _table()
    with state._db() as conn:  # noqa: SLF001
        row = conn.execute("SELECT * FROM downloads WHERE id=?", (item_id,)).fetchone()
        return _row(row) if row else None


def _set(item_id: str, **fields: Any) -> None:
    fields["updated"] = time.time()
    for key in ("spec", "result"):
        if key in fields and not isinstance(fields[key], str):
            fields[key] = json.dumps(fields[key])
    with state._db() as conn:  # noqa: SLF001
        conn.execute(f"UPDATE downloads SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?", [*fields.values(), item_id])


def enqueue(kind: str, ref: str, spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Add a download, or return the one already queued or running for the same thing."""
    _table()
    with state._db() as conn:  # noqa: SLF001
        row = conn.execute("SELECT * FROM downloads WHERE kind=? AND ref=? AND status IN ('queued','running','paused')",
                           (kind, ref)).fetchone()
        if row:
            if row["status"] == "paused":
                conn.execute("UPDATE downloads SET status='queued', updated=? WHERE id=?", (time.time(), row["id"]))
            _WAKE.set()
            return _row(row)
        item_id = uuid.uuid4().hex[:12]
        conn.execute("INSERT INTO downloads (id, kind, ref, spec, status, created, updated) VALUES (?,?,?,?,?,?,?)",
                     (item_id, kind, ref, json.dumps(spec or {}), "queued", time.time(), time.time()))
    ensure_worker()
    _WAKE.set()
    return get(item_id) or {}


def pause(item_id: str) -> Dict[str, Any]:
    item = get(item_id)
    if not item:
        raise ValueError(f"No download '{item_id}'.")
    if item["status"] == "running" and item.get("job_id"):
        _set(item_id, status="paused")
        jobs.cancel(item["job_id"])
    elif item["status"] == "queued":
        _set(item_id, status="paused")
    return get(item_id) or {}


def resume(item_id: str) -> Dict[str, Any]:
    item = get(item_id)
    if not item:
        raise ValueError(f"No download '{item_id}'.")
    if item["status"] in ("paused", "failed", "cancelled"):
        _set(item_id, status="queued", error=None)
        ensure_worker()
        _WAKE.set()
    return get(item_id) or {}


def cancel(item_id: str) -> Dict[str, Any]:
    item = get(item_id)
    if not item:
        raise ValueError(f"No download '{item_id}'.")
    if item.get("job_id") and item["status"] == "running":
        jobs.cancel(item["job_id"])
    _set(item_id, status="cancelled")
    return get(item_id) or {}


def wait(item_id: str, job: Any = None, timeout: float = 24 * 3600) -> Dict[str, Any]:
    """Block until a download finishes (used by get-and-run), mirroring its progress into ``job``."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if job is not None:
            try:
                job.check_cancel()
            except Exception:
                # Cancel in Get & run stops the download too; it used to go on to the end in the background. Paused,
                # not dropped: Get & run again resumes it where it stopped.
                pause(item_id)
                raise
        item = get(item_id) or {}
        progress = item.get("progress") or {}
        if job is not None and progress:
            job.update(percent=progress.get("percent"), message=progress.get("message") or job.message, metrics=progress.get("metrics") or {})
        if item.get("status") == "done":
            return item
        if item.get("status") in ("failed", "cancelled"):
            raise RuntimeError(f"Download {item.get('status')}: {item.get('error') or item_id}")
        time.sleep(1.0)
    raise RuntimeError("Download did not finish in time.")


# --- the worker ------------------------------------------------------------------------------------------

def _run(item: Dict[str, Any], job: Any) -> Dict[str, Any]:
    kind, ref, spec = item["kind"], item["ref"], item.get("spec") or {}
    if kind == "ollama":
        return _pull_ollama(job, ref)
    if kind == "hf":
        from . import browse

        return browse.download_quant(job, spec["repo"], spec["files"], spec.get("projector"))
    if kind == "hf-repo":
        return _download_repo_wsl(job, ref)
    if kind == "strata":
        from ..strata import downloads as strata_downloads
        from .config import load_profiles

        profile = load_profiles().get(spec["profile"])
        if not profile:
            raise RuntimeError(f"Strata profile '{spec['profile']}' is missing.")
        return strata_downloads.run_download(job, profile)
    raise RuntimeError(f"Unknown download kind '{kind}'.")


def _expected_ollama_size(tag: str) -> int:
    """The size Discover showed for an Ollama tag, from the cached library listing (nothing is fetched for it)."""
    from .catalog import cached

    def not_cached() -> Any:
        raise LookupError("not in the cache")

    full = tag if ":" in tag else f"{tag}:latest"
    try:
        tags = cached(f"ollama-tags:{full.split(':', 1)[0]}", 30 * 86400, not_cached)
        return int(next((t.get("size_bytes") or 0 for t in tags if t.get("tag") == full), 0))
    except Exception:  # noqa: BLE001 - only the progress bar uses it
        return 0


def _pull_ollama(job: Any, tag: str) -> Dict[str, Any]:
    from ..control import _ollama
    from .engines.ollama import ENGINE

    ENGINE.ensure_running(job)
    # Ollama reports each layer (weights, vision projector, template) on its own, by digest, and only once it starts
    # it. Sum the layers against the size Discover showed, so the bar fills once for the whole model instead of
    # restarting per layer.
    expected = _expected_ollama_size(tag)
    layers: Dict[str, List[int]] = {}
    started, last, shown = time.time(), 0.0, 0.0
    with _ollama.pulling(tag) as pulling:  # leaving the loop ends Ollama's pull
        for event in pulling:
            job.check_cancel()
            if event.get("error"):
                raise RuntimeError(f"Ollama: {event['error']}")
            status = str(event.get("status") or "")
            if event.get("digest") and event.get("total"):
                layers[event["digest"]] = [int(event.get("completed") or 0), int(event["total"])]
            now = time.time()
            if now - last > 1:
                last = now
                done = sum(d for d, _ in layers.values())
                total = max(expected, sum(t for _, t in layers.values()))
                speed = done / max(now - started, 0.001)
                percent = round(100 * min(done, total) / total, 1) if total else None
                if percent is not None and expected:
                    shown = percent = max(shown, percent)  # a known total: the bar only moves forward
                message = f"Downloading {tag} from Ollama" if status.startswith("pulling") else f"Ollama: {status}"
                job.update(percent=percent, message=message,
                           metrics={"bytes": done, "total_bytes": total, "speed_mb_s": round(speed / 1e6, 1),
                                    "eta_seconds": int((total - done) / speed) if speed > 0 and total > done else None})
            if status == "success":
                break
    return {"tag": tag}


def _download_repo_wsl(job: Any, repo: str) -> Dict[str, Any]:
    """Fetch a safetensors repo into the WSL Hugging Face cache with the hf CLI from an installed WSL engine."""
    from .engines import afterimage, vllm, wsl

    candidates = [p for p in (vllm.find(wake=True), afterimage.find(wake=True)) if p]
    if not candidates:
        raise RuntimeError("Neither vLLM nor Afterimage is installed in WSL to download this model with.")
    bin_dir = candidates[0].rsplit("/", 1)[0]
    job.update(message=f"Downloading {repo} into the WSL Hugging Face cache")
    result = wsl.run(f"hf-download-{repo.replace('/', '_')}",
                     f'"{bin_dir}/hf" download {repo} --exclude "*.pth" "*.bin" "original/*" 2>&1 | tail -5 || '
                     f'"{bin_dir}/huggingface-cli" download {repo} 2>&1 | tail -5', None, timeout=24 * 3600, change=True)
    job.log(result["out"][-1500:])
    if result["code"] != 0:
        raise RuntimeError(f"Download failed: {result['out'][-400:]}")
    return {"repo": repo}


def _loop() -> None:
    _table()
    while True:
        item = None
        with _LOCK:
            with state._db() as conn:  # noqa: SLF001
                row = conn.execute("SELECT * FROM downloads WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                if row:
                    item = _row(row)
        if not item:
            _WAKE.wait(30)
            _WAKE.clear()
            continue
        done = threading.Event()
        holder: Dict[str, Any] = {}

        def target(job: Any, item: Dict[str, Any] = item) -> Dict[str, Any]:
            try:
                holder["result"] = _run(item, job)
                return holder["result"]
            finally:
                done.set()

        job = jobs.submit("download", f"Download {item['ref']}", target, profile=item["ref"])
        _set(item["id"], status="running", job_id=job.id, error=None)
        done.wait()
        while job.state in ("queued", "running"):
            time.sleep(0.2)
        current = get(item["id"]) or {}
        if job.state == "done":
            _set(item["id"], status="done", result=holder.get("result") or {})
            from . import library

            library._CACHE["items"] = None  # noqa: SLF001
        elif current.get("status") == "paused":
            pass
        elif job.state == "cancelled":
            _set(item["id"], status="cancelled")
        else:
            _set(item["id"], status="failed", error=job.error)
        state.event("download", f"{item['ref']}: {(get(item['id']) or {}).get('status')}")


def ensure_worker() -> None:
    """Start the queue worker; downloads interrupted by a restart are queued again."""
    global _WORKER
    from . import system

    if not system.ALLOW_CHANGES or (_WORKER and _WORKER.is_alive()):
        return
    _table()
    with state._db() as conn:  # noqa: SLF001
        conn.execute("UPDATE downloads SET status='queued' WHERE status='running'")
    _WORKER = threading.Thread(target=_loop, name="localdeploy-downloads", daemon=True)
    _WORKER.start()




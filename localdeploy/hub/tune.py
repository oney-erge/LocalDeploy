"""Measure a deployment's optional settings on this machine and keep only what wins.

For each candidate (from the engine's ``tune_candidates``) the deployment is restarted with that
change, then measured with the same prompts as the baseline: load time, prompt reading speed and
generation speed (greedy, fixed prompts). A change is kept when its target metric improves by at
least ``MIN_GAIN`` and generation does not get slower; winners are stored in the deployment's
``tuned`` block and every measurement goes into the hub's state database.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

from . import config, scheduler, state
from .engines import EngineError, get as get_engine, settings_hash

MIN_GAIN = 0.03
_CODE_PROMPT = ("Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, with a docstring and "
                "three doctest examples. Then explain its complexity in two sentences.")
_LONG_PROMPT = " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog while counting to {i}." for i in range(160))


def measure(dep_id: str, max_tokens: int = 256) -> Dict[str, Any]:
    """Generation and prompt speed of a running deployment, from the server's own timings when it reports them."""
    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    run = scheduler.ensure_ready(dep_id, reason="measurement")
    base = engine.base_url(dep, run).rstrip("/")
    model = engine.upstream_model(dep, run)
    out: Dict[str, Any] = {}
    for label, prompt, tokens in (("decode", _CODE_PROMPT, max_tokens), ("prefill", _LONG_PROMPT + "\nSummarize in one sentence.", 16)):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
                "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
        started = time.time()
        resp = requests.post(f"{base}/v1/chat/completions", json=body, headers=engine.request_headers(dep), timeout=900)
        elapsed = time.time() - started
        if not resp.ok:
            raise EngineError(f"measurement request failed: HTTP {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        if label == "decode":
            out["decode_tps"] = round(float(timings.get("predicted_per_second") or (usage.get("completion_tokens") or 0) / max(elapsed, 1e-3)), 1)
            out["completion_tokens"] = usage.get("completion_tokens")
            draft = timings.get("draft_n") or 0
            if draft:
                out["draft_acceptance"] = round((timings.get("draft_n_accepted") or 0) / draft, 2)
        else:
            out["prefill_tps"] = round(float(timings.get("prompt_per_second") or (usage.get("prompt_tokens") or 0) / max(elapsed, 1e-3)), 1)
            out["prompt_tokens"] = usage.get("prompt_tokens")
    digest = settings_hash(dep)
    for key in ("decode_tps", "prefill_tps"):
        if out.get(key):
            state.record(dep_id, digest, key, out[key])
    return out


def _restart(dep_id: str, job: Any) -> float:
    if scheduler.is_running(dep_id):
        scheduler.stop(dep_id, "tuning restart", job)
    started = time.time()
    scheduler.start(dep_id, job=job, reason="tuning")
    return round(time.time() - started, 1)


def _vram(dep_id: str) -> int:
    return int((state.get_run(dep_id) or {}).get("vram_mb") or 0)


def _in_shared_group(dep_id: str) -> bool:
    return any(dep_id in (g.get("members") or []) and g.get("mode", "shared") == "shared" for g in config.groups().values())


def _set_tuned(dep_id: str, tuned: Optional[Dict[str, Any]]) -> None:
    def mutate(hub: Dict[str, Any], _cfg: Dict[str, Any]) -> None:
        dep = hub["deployments"][dep_id]
        if tuned:
            dep["tuned"] = tuned
        else:
            dep.pop("tuned", None)

    config.save_hub(mutate)


def tune(job: Any, dep_id: str, only: Optional[List[str]] = None) -> Dict[str, Any]:
    hub_deps = config.hub_section().get("deployments") or {}
    if dep_id not in hub_deps:
        raise EngineError("Only hub deployments can be tuned (profiles keep their own settings). Create a deployment first.")
    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    candidates = [c for c in engine.tune_candidates(dep, engine.model_info(dep)) if not only or c["name"] in only]
    if not candidates:
        return {"deployment": dep_id, "message": f"{engine.title} has nothing to tune per deployment.", "results": []}
    original = dict(hub_deps[dep_id].get("tuned") or {})
    job.update(phase="baseline", message="Measuring the current settings")
    load = _restart(dep_id, job)
    baseline = {**measure(dep_id), "load_seconds": load, "vram_mb": _vram(dep_id)}
    job.log(f"baseline: {baseline}")
    shared = _in_shared_group(dep_id)
    results = []
    kept: Dict[str, Any] = dict(original)
    for i, cand in enumerate(candidates, 1):
        job.check_cancel()
        job.update(phase=f"{i}/{len(candidates)}", message=cand["name"], percent=round(100 * i / (len(candidates) + 1), 1))
        trial = {**kept, **cand["settings"]}
        _set_tuned(dep_id, trial)
        try:
            load = _restart(dep_id, job)
            got = {**measure(dep_id), "load_seconds": load, "vram_mb": _vram(dep_id)}
        except Exception as exc:  # noqa: BLE001 - a setting that breaks the model is simply not kept
            results.append({"name": cand["name"], "settings": cand["settings"], "error": str(exc)[:300], "kept": False})
            job.log(f"{cand['name']}: failed ({exc})")
            continue
        metric = cand["metric"]
        if metric == "load_seconds":
            gain = (baseline["load_seconds"] - got["load_seconds"]) / max(baseline["load_seconds"], 0.1)
        else:
            gain = (got[metric] - baseline[metric]) / max(baseline[metric], 0.1)
        decode_ok = got.get("decode_tps", 0) >= baseline.get("decode_tps", 0) * (1 - MIN_GAIN)
        # Speed bought with VRAM is not a win for a model that shares the GPU with its group.
        vram_ok = not shared or got.get("vram_mb", 0) <= baseline.get("vram_mb", 0) * 1.03
        keep = gain >= MIN_GAIN and decode_ok and vram_ok
        if gain >= MIN_GAIN and decode_ok and not vram_ok:
            job.log(f"{cand['name']}: faster, but uses {(got['vram_mb'] - baseline['vram_mb']) / 1024:.1f} GB more VRAM, which its group needs")
        results.append({"name": cand["name"], "settings": cand["settings"], "metric": metric, "baseline": baseline.get(metric),
                        "measured": got.get(metric), "gain": round(gain, 3), "kept": keep, "all": got})
        job.log(f"{cand['name']}: {metric} {baseline.get(metric)} → {got.get(metric)} ({gain:+.1%}) {'KEPT' if keep else 'not kept'}")
        if keep:
            kept = trial
            baseline = got
    _set_tuned(dep_id, kept or None)
    _restart(dep_id, job)
    state.event("tuned", f"{dep_id}: kept {sum(r.get('kept', False) for r in results)} of {len(results)} changes", dep_id)
    return {"deployment": dep_id, "kept": kept, "final": baseline, "results": results}

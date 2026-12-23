"""Quantization quality check: how much does a quantized model lose against its original weights?

The same benchmark tests go to a reference deployment (normally the BF16 original through
Afterimage) and a candidate (a GGUF quant), with greedy decoding. Each answer is graded with the
benchmark's own graders; the report gives both scores, the per-test difference, and how often
the two models gave the same answer.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import requests

from ..utils import app_home
from . import config, scheduler
from .engines import get as get_engine


def _ask(dep_id: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    run = scheduler.ensure_ready(dep_id, reason="quality check")
    body = {"model": engine.upstream_model(dep, run), "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}
    started = time.time()
    resp = requests.post(f"{engine.base_url(dep, run).rstrip('/')}/v1/chat/completions", json=body, headers=engine.request_headers(dep), timeout=3600)
    elapsed = time.time() - started
    if not resp.ok:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}", "seconds": elapsed}
    message = (resp.json().get("choices") or [{}])[0].get("message") or {}
    return {"text": message.get("content") or "", "seconds": round(elapsed, 1)}


def run(job: Any, reference: str, candidate: str, limit: int = 8, max_tokens: int = 384, categories: Optional[List[str]] = None) -> Dict[str, Any]:
    import benchmark

    tests = [t for t in benchmark.TEST_CASES if not categories or t.category in categories]
    tests = sorted(tests, key=lambda t: t.max_output_tokens)[:limit]
    rows = []
    for i, test in enumerate(tests, 1):
        job.check_cancel()
        job.update(phase=f"{i}/{len(tests)}", message=test.name, percent=round(100 * (i - 1) / len(tests), 1))
        row: Dict[str, Any] = {"test": test.name, "category": test.category}
        for role, dep_id in (("reference", reference), ("candidate", candidate)):
            got = _ask(dep_id, test.prompt, min(max_tokens, test.max_output_tokens))
            text = benchmark.strip_thinking_tags(got.get("text") or "")
            score = 0.0 if got.get("error") else float(test.grader(text))
            row[role] = {"score": round(score, 3), "seconds": got.get("seconds"), "error": got.get("error"), "answer": text[:1500]}
        row["same_answer"] = row["reference"]["answer"].strip() == row["candidate"]["answer"].strip()
        row["delta"] = round(row["candidate"]["score"] - row["reference"]["score"], 3)
        rows.append(row)
        job.log(f"{test.name}: reference {row['reference']['score']} candidate {row['candidate']['score']} same={row['same_answer']}")
    ref_avg = sum(r["reference"]["score"] for r in rows) / max(1, len(rows))
    cand_avg = sum(r["candidate"]["score"] for r in rows) / max(1, len(rows))
    report = {
        "reference": reference, "candidate": candidate, "tests": len(rows), "max_tokens": max_tokens,
        "reference_score": round(ref_avg, 3), "candidate_score": round(cand_avg, 3), "score_delta": round(cand_avg - ref_avg, 3),
        "same_answers": sum(r["same_answer"] for r in rows), "rows": rows, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Greedy decoding on both sides. A small test count measures large losses, not fine differences.",
    }
    out = app_home() / "reports" / f"quality-{reference}-vs-{candidate}-{time.strftime('%Y%m%d-%H%M%S')}.json".replace("/", "_")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(out)
    return report


def compare(job: Any, deployments: List[str], limit: int = 6, max_tokens: int = 512, prompts: Optional[List[str]] = None) -> Dict[str, Any]:
    """The same prompts on several deployments, one after another (the scheduler loads each in turn).

    With ``prompts``, answers are only collected (for side-by-side reading); without them, benchmark tests are
    used and every answer is graded.
    """
    import benchmark

    if len(deployments) < 2:
        raise ValueError("Compare needs at least two deployments.")
    tests = [] if prompts else sorted(benchmark.TEST_CASES, key=lambda t: t.max_output_tokens)[:limit]
    items = [{"prompt": p} for p in prompts] if prompts else [{"prompt": t.prompt, "test": t} for t in tests]
    results: Dict[str, Dict[str, Any]] = {d: {"answers": [], "scores": [], "seconds": []} for d in deployments}
    for dep_id in deployments:  # one model at a time, so a group that does not fit together still compares
        for i, item in enumerate(items, 1):
            job.check_cancel()
            job.update(phase=f"{dep_id} {i}/{len(items)}", percent=round(100 * (deployments.index(dep_id) * len(items) + i) / (len(items) * len(deployments)), 1))
            got = _ask(dep_id, item["prompt"], max_tokens if prompts else min(max_tokens, item["test"].max_output_tokens))
            text = benchmark.strip_thinking_tags(got.get("text") or "")
            results[dep_id]["answers"].append(got.get("error") or text[:2000])
            results[dep_id]["seconds"].append(got.get("seconds"))
            if not prompts:
                results[dep_id]["scores"].append(0.0 if got.get("error") else round(float(item["test"].grader(text)), 3))
    summary = []
    for dep_id, r in results.items():
        summary.append({"deployment": dep_id, "score": round(sum(r["scores"]) / len(r["scores"]), 3) if r["scores"] else None,
                        "avg_seconds": round(sum(s or 0 for s in r["seconds"]) / max(1, len(r["seconds"])), 2)})
    return {"deployments": deployments, "prompts": [i["prompt"][:300] for i in items],
            "tests": [t.name for t in tests], "results": results, "summary": summary}

"""A one-minute check of a deployment on this machine: how fast it reads and writes, and a small quality sample.

Speed is measured from a streamed request on every engine: time to the first token over the prompt gives prompt
reading speed, tokens after the first over the remaining time gives generation speed. Quality is the average
score on five of the benchmark's tests (one per category, the shortest of each), graded by the benchmark's own
graders. Embedding and rerank deployments get a throughput check instead. Results are stored as measurements
with the deployment's settings, so the recommender and the UI show numbers from this machine.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Union


from ..machine import loopback
from ..jobs import JobCancelled
from . import config, scheduler, state
from .engines import get as get_engine, settings_hash

_FILLER = " ".join(f"Note {i}: the cache keeps recent entries and evicts the oldest when it is full." for i in range(400))


class NoAnswer(RuntimeError):
    """The model is running, but this question got an error instead of an answer."""


def ask(dep_id: str, content: Union[str, List[Dict[str, Any]]], max_tokens: int, job: Any = None, reason: str = "quick check") -> Dict[str, Any]:
    """One question to a deployment, asked the same way by every check and comparison: the likeliest answer, without
    thinking, streamed so its speed is known. ``content`` is text, or text and images as a chat message holds them."""
    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    with scheduler.lease(dep_id, reason) as run_info:
        body = {"model": engine.upstream_model(dep, run_info), "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        engine.adapt(body, "chat")  # these go to the engine itself, not through the proxy, which does this for every request
        return _stream(engine.base_url(dep, run_info).rstrip("/"), body, engine.request_headers(dep), job)


def _stream(base: str, body: Dict[str, Any], headers: Dict[str, str], job: Any = None) -> Dict[str, Any]:
    started = time.time()
    first: Optional[float] = None
    chunks = 0
    usage: Dict[str, Any] = {}
    text: List[str] = []
    with loopback.post(f"{base}/v1/chat/completions", json=body, headers=headers, stream=True, timeout=(10, 900)) as resp:
        if not resp.ok:
            raise NoAnswer(f"HTTP {resp.status_code}: {resp.text[:200]}")
        for line in resp.iter_lines():
            if job:
                job.check_cancel()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if piece:
                    if first is None:
                        first = time.time()
                    chunks += 1
                    text.append(delta.get("content") or "")
    end = time.time()
    first = first or end
    generated = int(usage.get("completion_tokens") or chunks)
    return {"ttft_s": round(first - started, 3), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": generated,
            "decode_tps": round((generated - 1) / max(end - first, 1e-3), 1) if generated > 1 else None,
            "seconds": round(end - started, 1), "text": "".join(text)}


def _quality_tests(count: int = 5) -> List[Any]:
    import benchmark

    by_category: Dict[str, Any] = {}
    for test in benchmark.TEST_CASES:
        current = by_category.get(test.category)
        if current is None or test.max_output_tokens < current.max_output_tokens:
            by_category[test.category] = test
    return sorted(by_category.values(), key=lambda t: t.name)[:count]


def run(dep_id: str, job: Any = None, quality: bool = True) -> Dict[str, Any]:
    import benchmark

    dep = config.get_deployment(dep_id)
    engine = get_engine(dep["engine"])
    run_info = scheduler.ensure_ready(dep_id, job=job, reason="quick check")
    base = engine.base_url(dep, run_info).rstrip("/")
    model = engine.upstream_model(dep, run_info)
    headers = engine.request_headers(dep)
    digest = settings_hash(dep)
    out: Dict[str, Any] = {"deployment": dep_id, "engine": dep["engine"], "kind": dep.get("kind", "chat")}
    if dep.get("kind") == "decision":
        from .decisions import CHECK_QUESTIONS, CHECK_STATE

        if job:
            job.update(phase="speed", message="Asking a test question")
        body: Dict[str, Any] = {"state": CHECK_STATE, "questions": CHECK_QUESTIONS}
        if engine.systemone_model:
            body["model"] = model
        times = []
        for _ in range(3):  # the first answer includes warming caches; the median of three is what clients see
            started = time.time()
            resp = loopback.post(f"{base}/v1/systemone", json=body, headers=headers, timeout=600)
            times.append(time.time() - started)
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        answer = ((resp.json().get("answers") or {}).get("kind") or {})
        out["decision_ms"] = int(sorted(times)[1] * 1000)
        out["answer"] = {"choice": answer.get("choice"), "probabilities": answer.get("probabilities")}
        out["passed"] = answer.get("choice") == "code"
        state.record(dep_id, digest, "quick_decision_ms", out["decision_ms"])
        state.event("quickcheck", f"{dep_id}: decision_ms={out['decision_ms']}, answer={answer.get('choice')}", dep_id)
        return out
    if dep.get("kind") in ("embed", "rerank"):
        texts = [f"def function_{i}(x): return x * {i}  # helper number {i}" for i in range(64)]
        started = time.time()
        if dep["kind"] == "embed":
            resp = loopback.post(f"{base}/v1/embeddings", json={"model": model, "input": texts}, headers=headers, timeout=600)
        else:
            resp = loopback.post(f"{base}/v1/rerank", json={"model": model, "query": "multiply by seven", "documents": texts}, headers=headers, timeout=600)
        elapsed = time.time() - started
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        out["items_per_s"] = round(len(texts) / max(elapsed, 1e-3), 1)
        state.record(dep_id, digest, "quick_items_per_s", out["items_per_s"])
    else:
        if job:
            job.update(phase="speed", message="Measuring speed")
        prompt = "Write a Python function that checks whether a string is a palindrome, with a docstring."
        ask(dep_id, prompt, 64, job)  # warm-up: fresh servers fill caches (Strata's expert cache)
        short = ask(dep_id, prompt, 256, job)
        context = int(dep.get("context") or 8192)
        # A unique first line, so a prompt cache from an earlier check cannot answer for the prompt reading.
        nonce = f"Session {uuid.uuid4().hex}. "
        long_prompt = nonce + (_FILLER if context >= 16384 else _FILLER[: len(_FILLER) // 4])
        long = ask(dep_id, long_prompt + "\n\nIn one sentence, what does the cache do?", 32, job)
        out.update({"decode_tps": short["decode_tps"], "ttft_s": short["ttft_s"],
                    "prefill_tps": round((long["prompt_tokens"] or 0) / max(long["ttft_s"], 1e-3), 1) if long["prompt_tokens"] else None,
                    "long_prompt_tokens": long["prompt_tokens"]})
        for key in ("decode_tps", "prefill_tps", "ttft_s"):
            if out.get(key) is not None:
                state.record(dep_id, digest, f"quick_{key}", out[key])
        if quality:
            if job:
                job.update(phase="quality", message="Five quality questions")
            scores = []
            for test in _quality_tests():
                try:
                    answer = ask(dep_id, test.prompt, min(1024, max(256, test.max_output_tokens * 2)), job)
                    score = float(test.grader(benchmark.strip_thinking_tags(answer["text"])))
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - one failed question scores zero, it does not stop the check
                    score = 0.0
                    if job:
                        job.log(f"{test.name}: {exc}")
                scores.append({"test": test.name, "category": test.category, "score": round(score, 2)})
            out["quality"] = round(sum(s["score"] for s in scores) / max(1, len(scores)), 2)
            out["quality_tests"] = scores
            state.record(dep_id, digest, "quick_quality", out["quality"], {"tests": scores})
    state.event("quickcheck", f"{dep_id}: " + ", ".join(f"{k}={v}" for k, v in out.items() if k in ("decode_tps", "prefill_tps", "quality", "items_per_s")), dep_id)
    return out


def latest(dep: Dict[str, Any]) -> Dict[str, Any]:
    """The newest quick-check numbers for a deployment's current settings."""
    digest = settings_hash(dep)
    out = {}
    for key in ("decode_tps", "prefill_tps", "ttft_s", "quality", "items_per_s", "decision_ms"):
        row = state.latest(dep["id"], f"quick_{key}", digest)
        if row:
            out[key] = row["value"]
            out["at"] = max(out.get("at", 0), row["at"])
    return out

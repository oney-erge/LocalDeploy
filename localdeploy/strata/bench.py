"""Speed and long-context benchmark for a running Strata server.

Measures what a coding agent actually feels, per context length: time to first token,
prompt-processing speed, decode speed (tokens/s after the first token), and whether a
fact buried in the middle of the prompt is retrieved. Prompts start with a unique salt so
Strata's conversation/prefix cache cannot make a repeated run look faster than it is.
Token counts come from the server's own ``usage`` so they are exact, not estimated.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


from ..machine import loopback
from ..backends.strata import auth_headers, iter_sse, served_model_id, strata_health
from . import monitor
from ..jobs import Job
from .profile import base_url_of, context_of, strata_block

_WORDS = ("ledger node delivery relay buffer cluster signal archive window pointer index manifest region token shard cache "
          "kernel packet vector tensor scheduler timeout checksum gateway replica quorum snapshot journal pipeline").split()
NEEDLE_TEMPLATE = "IMPORTANT NOTE FOR THE AUDIT: the secret deployment passphrase is {secret}."
NEEDLE_QUESTION = ("Somewhere in the document above there is an 'IMPORTANT NOTE FOR THE AUDIT' stating the secret deployment "
                   "passphrase. What is the passphrase? Answer with only the passphrase.")
SPEED_QUESTION = "Now explain in detail, with an example, how a B-tree keeps itself balanced during inserts and deletes."


def filler(chars: int, seed: int) -> str:
    """Deterministic, mildly varied prose-like text of about ``chars`` characters."""
    rng = random.Random(seed)
    parts: List[str] = []
    size = 0
    i = 0
    while size < chars:
        i += 1
        sentence = (f"Section {i}: the {rng.choice(_WORDS)} {rng.choice(_WORDS)} for node {rng.randint(100, 999)} reported "
                    f"{rng.randint(2, 99)} {rng.choice(_WORDS)} events on day {rng.randint(1, 365)} and was {rng.choice(['kept', 'moved', 'merged', 'dropped'])}. ")
        parts.append(sentence)
        size += len(sentence)
    return "".join(parts)[:chars]


def stream_chat(base: str, profile: Dict[str, Any], messages: List[Dict[str, Any]], *, max_tokens: int,
                reasoning_effort: Optional[str] = None, timeout: int = 3600, cancel: Optional[Any] = None) -> Dict[str, Any]:
    """One streamed turn with exact timing. Returns timings, token counts and the texts."""
    body: Dict[str, Any] = {
        "model": served_model_id(base, profile) or profile.get("model_id") or "strata", "messages": messages,
        "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    started = time.perf_counter()
    first_token: Optional[float] = None
    first_answer: Optional[float] = None
    content, reasoning, usage, finish = [], [], {}, None
    chunks = 0
    with loopback.post(f"{base}/v1/chat/completions", json=body, headers=auth_headers(profile), stream=True, timeout=(5, timeout)) as response:
        response.raise_for_status()
        for event in iter_sse(response):
            if cancel is not None and cancel.is_set():
                break
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                piece_r = delta.get("reasoning_content") or delta.get("reasoning")
                piece_c = delta.get("content")
                now = time.perf_counter()
                if piece_r:
                    reasoning.append(piece_r)
                if piece_c:
                    content.append(piece_c)
                    first_answer = first_answer or now
                if (piece_r or piece_c) and first_token is None:
                    first_token = now
                if piece_r or piece_c:
                    chunks += 1
                finish = choice.get("finish_reason") or finish
    ended = time.perf_counter()
    first_token = first_token or ended
    completion = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    decode_seconds = max(ended - first_token, 1e-6)
    out: Dict[str, Any] = {
        "ttft_s": round(first_token - started, 3), "total_s": round(ended - started, 3),
        "prompt_tokens": prompt, "completion_tokens": completion, "chunks": chunks, "finish_reason": finish,
        "reasoning_tokens": ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
        "content": "".join(content), "reasoning": "".join(reasoning), "usage_exact": bool(usage),
    }
    if prompt:
        out["prefill_tok_s"] = round(prompt / max(first_token - started, 1e-6), 1)
    tokens_after_first = (completion - 1) if completion else max(chunks - 1, 0)
    out["decode_tok_s"] = round(tokens_after_first / decode_seconds, 1) if tokens_after_first > 0 else None
    return out


def calibrate_chars_per_token(base: str, profile: Dict[str, Any]) -> float:
    text = f"[{uuid.uuid4().hex}] " + filler(6000, 7)
    result = stream_chat(base, profile, [{"role": "user", "content": text + "\nSay OK."}], max_tokens=4, reasoning_effort="none", timeout=600)
    tokens = result.get("prompt_tokens")
    return len(text) / tokens if tokens else 3.6


def sample_machine() -> Dict[str, Any]:
    gpu = monitor.gpu_live() or {}
    ram = monitor.ram_live()
    return {"vram_used_mb": gpu.get("vram_used_mb"), "gpu_util_pct": gpu.get("util_pct"), "gpu_temp_c": gpu.get("temp_c"),
            "ram_used_gb": ram.get("used_gb"), "ram_available_gb": ram.get("available_gb")}


def run_speed(job: Optional[Job], profile_name: str, profile: Dict[str, Any], *, contexts: Optional[List[int]] = None,
              max_tokens: int = 256, repeats: int = 1, needle: bool = True, reasoning_effort: str = "none",
              out_dir: Optional[Path] = None) -> Dict[str, Any]:
    block = strata_block(profile)
    base = base_url_of(profile)
    limit = context_of(profile)
    target_tps = float(block.get("target_tps") or 0) or None
    if contexts is None:
        contexts = [1024, 8192, 32768, 65536, int(limit * 0.92)]
    contexts = sorted({min(int(c), int(limit * 0.95)) for c in contexts if c > 0})

    def log(text: str) -> None:
        if job:
            job.log(text)
            job.update(message=text[:160])

    if not strata_health(base, profile)["ready"]:
        raise RuntimeError(f"Strata is not ready at {base}. Deploy the profile first.")
    cpt = calibrate_chars_per_token(base, profile)
    log(f"calibrated {cpt:.2f} characters per token")
    runs: List[Dict[str, Any]] = []
    total_steps = len(contexts) * repeats + (len(contexts) if needle else 0)
    done = 0
    for target in contexts:
        for rep in range(repeats):
            if job:
                job.check_cancel()
            salt = uuid.uuid4().hex
            body = f"[{salt}]\n" + filler(max(int((target - 200) * cpt), 200), seed=target + rep)
            before = sample_machine()
            result = stream_chat(base, profile, [{"role": "user", "content": f"{body}\n\n{SPEED_QUESTION}"}], max_tokens=max_tokens,
                                 reasoning_effort=reasoning_effort, cancel=job.cancel_event if job else None)
            after = sample_machine()
            record = {"kind": "speed", "target_tokens": target, "repeat": rep + 1,
                      **{k: result.get(k) for k in ("prompt_tokens", "completion_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s", "finish_reason", "usage_exact")},
                      "machine_before": before, "machine_after": after}
            runs.append(record)
            done += 1
            if job:
                job.update(percent=round(100.0 * done / total_steps, 1))
            log(f"{target:>7} ctx: prompt {record['prompt_tokens']} tok, TTFT {record['ttft_s']}s, prefill {record['prefill_tok_s']} tok/s, decode {record['decode_tok_s']} tok/s")
    needle_results: List[Dict[str, Any]] = []
    if needle:
        for target in contexts:
            if job:
                job.check_cancel()
            secret = f"amber-{random.Random(target).choice(_WORDS)}-{random.Random(target * 3).randint(1000, 9999)}"
            filler_chars = max(int((target - 300) * cpt), 200)
            half = filler_chars // 2
            text = (f"[{uuid.uuid4().hex}]\n" + filler(half, seed=target) + "\n" + NEEDLE_TEMPLATE.format(secret=secret) + "\n" +
                    filler(filler_chars - half, seed=target + 1))
            result = stream_chat(base, profile, [{"role": "user", "content": f"{text}\n\n{NEEDLE_QUESTION}"}], max_tokens=1536,
                                 reasoning_effort="low", cancel=job.cancel_event if job else None)
            found = secret in result["content"] or secret in result["reasoning"]
            answered = secret in result["content"]
            needle_results.append({"kind": "needle", "target_tokens": target, "prompt_tokens": result.get("prompt_tokens"), "ttft_s": result.get("ttft_s"),
                                   "retrieved": found, "in_answer": answered, "secret": secret, "answer": result["content"][:120],
                                   "machine_after": sample_machine()})
            done += 1
            if job:
                job.update(percent=round(100.0 * done / total_steps, 1))
            log(f"needle @ {result.get('prompt_tokens')} tokens: {'FOUND' if answered else ('found in thinking only' if found else 'MISSED')} (TTFT {result.get('ttft_s')}s)")

    decode_values = [r["decode_tok_s"] for r in runs if r.get("decode_tok_s")]
    short = [r["decode_tok_s"] for r in runs if r.get("decode_tok_s") and r["target_tokens"] <= 8192]
    longest = [r["decode_tok_s"] for r in runs if r.get("decode_tok_s") and r["target_tokens"] == contexts[-1]]
    summary: Dict[str, Any] = {
        "decode_tok_s_short_ctx": round(sum(short) / len(short), 1) if short else None,
        "decode_tok_s_longest_ctx": round(sum(longest) / len(longest), 1) if longest else None,
        "decode_tok_s_min": min(decode_values) if decode_values else None,
        "decode_tok_s_max": max(decode_values) if decode_values else None,
        "needle_retrieved": sum(1 for n in needle_results if n["in_answer"]), "needle_total": len(needle_results),
        "target_tok_s": target_tps,
        "meets_target_short_ctx": (bool(short) and sum(short) / len(short) >= target_tps) if target_tps else None,
        "meets_target_longest_ctx": (bool(longest) and sum(longest) / len(longest) >= target_tps) if target_tps else None,
    }
    # The profile can name a fallback (e.g. a smaller quantization) for when this one misses its speed target.
    if target_tps and block.get("fallback") and summary["meets_target_short_ctx"] is False:
        summary["fallback_recommended"] = block["fallback"]
    report = {
        "profile": profile_name, "model": served_model_id(base, profile), "base_url": base, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {"contexts": contexts, "max_tokens": max_tokens, "repeats": repeats, "reasoning_effort": reasoning_effort, "strata": block},
        "summary": summary, "speed": runs, "needle": needle_results,
    }
    out_dir = out_dir or Path(__file__).resolve().parents[2] / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"strata-bench-{profile_name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(path)
    return report

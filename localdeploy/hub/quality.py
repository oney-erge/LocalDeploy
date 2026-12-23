"""The same questions to several deployments, one model after another.

``ask_all`` is that loop; everything that compares models uses it:

* ``run``: how much a quantized model loses against a reference (normally the BF16 original through Afterimage).
* ``compare``: any deployments side by side, on the user's prompts or on graded questions.
* ``better``: whether another model is better than the one behind a name.

A question with a ``grade`` gets a score from 0 to 1; without one, its answers are for a person to read.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union

import requests

from ..utils import app_home
from . import quickcheck


@dataclass
class Question:
    content: Union[str, List[Dict[str, Any]]]  # text, or text and images as a chat message holds them
    max_tokens: int = 512
    name: str = ""
    category: str = ""
    grade: Optional[Callable[[str], float]] = None

    @property
    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(part.get("text") or "" for part in self.content if part.get("type") == "text").strip()


def benchmark_questions(limit: int, categories: Optional[List[str]] = None, max_tokens: Optional[int] = None) -> List[Question]:
    """The benchmark's own graded questions, the shortest first."""
    import benchmark

    tests = [t for t in benchmark.TEST_CASES if not categories or t.category in categories]
    return [Question(t.prompt, min(max_tokens or t.max_output_tokens, t.max_output_tokens), t.name, t.category, t.grader)
            for t in sorted(tests, key=lambda t: t.max_output_tokens)[:limit]]


def ask_all(job: Any, deployments: List[str], questions: List[Question],
            loaded: Optional[Callable[[str], None]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Every question to each deployment: ``{deployment: [{text, score, seconds, decode_tps, tokens, error}]}``.

    One model at a time, so models that do not fit together still compare. A question a model could not answer
    scores zero and says why; a model that cannot start ends the comparison. ``loaded`` is called for each deployment
    after its last answer, while it is still loaded.
    """
    import benchmark

    out: Dict[str, List[Dict[str, Any]]] = {}
    total = len(deployments) * len(questions)
    for dep_id in dict.fromkeys(deployments):
        answers = out.setdefault(dep_id, [])
        for number, question in enumerate(questions, 1):
            job.check_cancel()
            job.update(phase="ask", message=f"{dep_id}: question {number} of {len(questions)}",
                       percent=round(100 * sum(map(len, out.values())) / max(1, total), 1))
            try:
                got = quickcheck.ask(dep_id, question.content, question.max_tokens, job, "comparison")
            except (quickcheck.NoAnswer, requests.RequestException) as exc:
                job.log(f"{dep_id}, {question.name or f'question {number}'}: {exc}")
                answers.append({"text": "", "score": 0.0 if question.grade else None, "seconds": None, "decode_tps": None,
                                "tokens": 0, "error": str(exc)})
                continue
            text = benchmark.strip_thinking_tags(got["text"])
            answers.append({"text": text, "score": round(float(question.grade(text)), 3) if question.grade else None,
                            "seconds": got["seconds"], "decode_tps": got["decode_tps"], "tokens": got["completion_tokens"], "error": None})
        if loaded:
            loaded(dep_id)
    return out


def average(values: List[Optional[float]]) -> Optional[float]:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 3) if known else None


def run(job: Any, reference: str, candidate: str, limit: int = 8, max_tokens: int = 384, categories: Optional[List[str]] = None) -> Dict[str, Any]:
    questions = benchmark_questions(limit, categories, max_tokens)
    answers = ask_all(job, [reference, candidate], questions)

    def side(answer: Dict[str, Any]) -> Dict[str, Any]:
        return {"score": answer["score"], "seconds": answer["seconds"], "error": answer["error"], "answer": answer["text"][:1500]}

    rows = []
    for question, ref, cand in zip(questions, answers[reference], answers[candidate]):
        rows.append({"test": question.name, "category": question.category, "reference": side(ref), "candidate": side(cand),
                     "same_answer": ref["text"].strip() == cand["text"].strip(), "delta": round(cand["score"] - ref["score"], 3)})
        job.log(f"{question.name}: reference {ref['score']} candidate {cand['score']} same={rows[-1]['same_answer']}")
    ref_avg, cand_avg = average([a["score"] for a in answers[reference]]) or 0.0, average([a["score"] for a in answers[candidate]]) or 0.0
    report = {
        "reference": reference, "candidate": candidate, "tests": len(rows), "max_tokens": max_tokens,
        "reference_score": ref_avg, "candidate_score": cand_avg, "score_delta": round(cand_avg - ref_avg, 3),
        "same_answers": sum(r["same_answer"] for r in rows), "rows": rows, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Greedy decoding on both sides. A small test count measures large losses, not fine differences.",
    }
    out = app_home() / "reports" / f"quality-{reference}-vs-{candidate}-{time.strftime('%Y%m%d-%H%M%S')}.json".replace("/", "_").replace(":", "_")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(out)
    return report


def compare(job: Any, deployments: List[str], limit: int = 6, max_tokens: int = 512, prompts: Optional[List[str]] = None) -> Dict[str, Any]:
    """With ``prompts``, answers are only collected (for side-by-side reading); without them, the benchmark's
    questions are used and every answer is graded."""
    if len(set(deployments)) < 2:
        raise ValueError("Compare needs at least two deployments.")
    questions = [Question(p, max_tokens) for p in prompts] if prompts else benchmark_questions(limit, max_tokens=max_tokens)
    answers = ask_all(job, deployments, questions)
    results = {dep_id: {"answers": [a["error"] or a["text"][:2000] for a in rows], "seconds": [a["seconds"] for a in rows],
                        "scores": [a["score"] for a in rows if a["score"] is not None]} for dep_id, rows in answers.items()}
    summary = [{"deployment": dep_id, "score": average(r["scores"]), "avg_seconds": round(average(r["seconds"]) or 0, 2)}
               for dep_id, r in results.items()]
    return {"deployments": list(answers), "prompts": [q.text[:300] for q in questions], "tests": [q.name for q in questions if q.name],
            "results": results, "summary": summary}

"""Is there something better than the model behind a name?

Four steps, each usable alone:

1. ``find`` places the model a name uses now in the same ranking as the models that would run on this machine.
2. ``trial`` sets up one of them next to it, without touching the name, and asks both the same questions: the ones saved
   for this name, or graded ones for its use case.
3. ``judge`` records which answer a person preferred where nothing can grade it.
4. The name is pointed at the better one (``config.set_name``) and can go back (``config.restore_name``).

Nothing is decided for the user: a few questions show a large difference and hide a small one, and ``summary`` says which
of the two it saw.
"""
from __future__ import annotations

import statistics
import time
from math import comb
from typing import Any, Dict, List, Optional

from . import config, getrun, quality, recommender, scheduler, state
from .engines import EngineError

MAX_QUESTIONS = 20
BUILT_IN_QUESTIONS = 6
ANSWER_TOKENS = 1024
SURE = 0.1  # how often chance alone may give a result like this before it counts as a difference
# Which of the benchmark's graded questions say something about a use case; the others take some of each kind.
_CATEGORIES = {"coding": ["code", "structured"], "fast": ["classification", "structured", "math"]}
_CHOICES = ("current", "candidate", "same")


def _deployment(name: str) -> Dict[str, Any]:
    dep = config.get_deployment(config.names().get(name) or name)
    if dep.get("kind", "chat") != "chat":
        raise EngineError(f"'{name}' is a {dep['kind']} model. Only chat models can be compared by their answers.")
    return dep


def use_case_of(name: str) -> str:
    by_name = {v: k for k, v in getrun.NAME_FOR_USE_CASE.items() if k in recommender.USE_CASES}
    return by_name.get(name, "chat")


# --- 1. what else would run here ----------------------------------------------------------------------------------

def find(name: str, use_case: Optional[str] = None, prefer: str = "balanced", online: bool = True) -> Dict[str, Any]:
    dep = _deployment(name)
    use_case = use_case or use_case_of(name)
    if use_case in ("embed", "rerank", "decision"):
        raise EngineError(f"'{use_case}' models do not answer questions. Choose coding, chat, vision, long or fast.")
    found = recommender.recommend(use_case, prefer=prefer, limit=4, online=online, current=dep)
    current = found["current"]
    # The same model in another package is not a better model.
    here = [p for p in found["picks"] if not current or p["model"]["id"] != current["model"]["id"]][:3]
    return {"name": name, "use_case": use_case, "deployment": dep["id"], "model": title(dep), "engine": dep["engine"],
            "current": current, "candidates": here, "message": _found_message(name, current, here)}


def title(dep: Dict[str, Any]) -> str:
    """A deployment's model in a few words: its file's name or its tag, without the folders."""
    model = str(dep.get("model") or dep["id"]).replace("\\", "/")
    return model.rsplit("/", 1)[-1].removesuffix(".gguf")


def _found_message(name: str, current: Optional[Dict[str, Any]], candidates: List[Dict[str, Any]]) -> str:
    if not candidates:
        return "Nothing else in the lists fits this machine for this use."
    first = candidates[0]["model"]["name"]
    if current is None:
        return f"LocalDeploy knows too little about the model behind {name} to rank it. {first} is its first choice here: compare them."
    if not candidates[0]["ahead"]:
        return f"{name} already uses the model LocalDeploy ranks first for this machine. You can still compare it with another one."
    return f"LocalDeploy ranks {first} above the model {name} uses now. Compare them on your own questions before you switch."


# --- 2. the same questions to both --------------------------------------------------------------------------------

def add_question(name: str, content: Any, expect: Optional[str] = None) -> List[Dict[str, Any]]:
    """Keep a question for comparisons. ``expect`` is text a right answer contains; without it a person judges."""
    if isinstance(content, str):
        content = content.strip()
    if not content or not isinstance(content, (str, list)):
        raise ValueError("A question needs some text.")
    if len(state.questions(name)) >= MAX_QUESTIONS:
        raise ValueError(f"{name} has {MAX_QUESTIONS} questions, which is the most a comparison asks. Remove one first.")
    state.add_question(name, content, (expect or "").strip() or None)
    return state.questions(name)


def _contains(expect: str):
    wanted = " ".join(expect.lower().split())
    return lambda text: 1.0 if wanted in " ".join(text.lower().split()) else 0.0


def _questions(name: str, use_case: str) -> List[quality.Question]:
    own = [quality.Question(q["content"], ANSWER_TOKENS, grade=_contains(q["expect"]) if q["expect"] else None) for q in state.questions(name)]
    if own:
        return own
    if use_case == "vision":
        raise ValueError("The built-in questions have no images. Send a few pictures in Chat, save those messages as questions, and compare then.")
    kinds = _CATEGORIES.get(use_case) or ["classification", "math", "planning", "structured"]
    by_kind = [quality.benchmark_questions(BUILT_IN_QUESTIONS, [kind]) for kind in kinds]
    # One of each kind, then a second of each: the shortest first would ask only one-word classification questions.
    mixed = [group[i] for i in range(BUILT_IN_QUESTIONS) for group in by_kind if i < len(group)]
    return mixed[:BUILT_IN_QUESTIONS]


def _candidate(job: Any, use_case: str, wanted: Dict[str, Any]) -> Dict[str, Any]:
    """The deployment to try: the one asked for, one that runs this model already, or a new one."""
    if wanted.get("deployment"):
        return {"deployment": config.get_deployment(wanted["deployment"])["id"], "new": False}
    ref, engine = wanted.get("ref"), wanted.get("engine")
    if not ref or not engine:
        raise ValueError("Say which model to try: a deployment, or a ref and its engine.")
    for dep in config.deployments().values():
        if dep["engine"] == engine and recommender.plain_ref(dep.get("model")) == recommender.plain_ref(ref):
            return {"deployment": dep["id"], "new": False}
    return getrun.prepare(job, ref, engine, use_case, wanted.get("context"))


def trial(job: Any, name: str, wanted: Dict[str, Any], use_case: Optional[str] = None) -> Dict[str, Any]:
    current = _deployment(name)
    use_case = use_case or use_case_of(name)
    questions = _questions(name, use_case)
    made = _candidate(job, use_case, wanted)
    candidate = made["deployment"]
    if candidate == current["id"]:
        raise ValueError(f"{name} uses that model already.")
    memory: Dict[str, Dict[str, Any]] = {}

    def loaded(dep_id: str) -> None:
        here = next((r for r in scheduler.residents() if r["dep_id"] == dep_id), {})
        memory[dep_id] = {"vram_mb": here.get("vram_mb"), "ram_mb": here.get("ram_mb")}

    try:
        answers = quality.ask_all(job, [current["id"], candidate], questions, loaded)
    except Exception:
        if made["new"]:  # it did not work out: leave the models as they were (the downloaded file stays in the library)
            _forget(candidate)
        raise

    def side(dep_id: str) -> Dict[str, Any]:
        # A one-word answer is over before its speed can be measured.
        speeds = [a["decode_tps"] for a in answers[dep_id] if a["decode_tps"] and a["tokens"] >= 16]
        return {"deployment": dep_id, "model": title(config.get_deployment(dep_id)), "new": dep_id == candidate and made["new"],
                "tps": round(statistics.median(speeds), 1) if speeds else None, **memory.get(dep_id, {})}

    result = {
        "name": name, "use_case": use_case, "at": time.time(), "own_questions": bool(state.questions(name)),
        "current": side(current["id"]), "candidate": side(candidate),
        "rows": [{"question": q.content, "title": q.name, "graded": q.grade is not None, "choice": None, "current": a, "candidate": b}
                 for q, a, b in zip(questions, answers[current["id"]], answers[candidate])],
    }
    state.save_trial(name, result)
    state.event("compared", f"{name}: {current['id']} with {candidate}", candidate)
    return last(name)


def _forget(dep_id: str) -> None:
    if dep_id in config.names().values():
        return  # someone gave it a name meanwhile: it is in use
    try:
        scheduler.stop(dep_id, "comparison ended")
        config.delete_deployment(dep_id)
    except EngineError:
        pass  # what ended the comparison is the error to show


# --- 3. what came out ---------------------------------------------------------------------------------------------

def judge(name: str, at: float, row: int, choice: Optional[str]) -> Dict[str, Any]:
    """A person's pick for one question. ``at`` names the comparison it was made for, so it never lands on a newer one."""
    if choice is not None and choice not in _CHOICES:
        raise ValueError(f"choice is one of: {', '.join(_CHOICES)}.")

    def change(value: Dict[str, Any]) -> None:
        if abs(value["at"] - at) > 0.001:
            raise ValueError("There is a newer comparison for this name. Reload to see it.")
        if not 0 <= row < len(value["rows"]) or value["rows"][row]["graded"]:
            raise ValueError("That question is not one to judge.")
        value["rows"][row]["choice"] = choice

    if state.change_trial(name, change) is None:
        raise ValueError(f"Nothing has been compared for '{name}' yet.")
    return last(name)


def last(name: str) -> Dict[str, Any]:
    found = state.trial(name)
    if not found:
        return {"trial": None}
    target = config.names().get(name)
    return {"trial": {**found, "summary": summary(found), "in_use": next((s for s in ("current", "candidate") if found[s]["deployment"] == target), None)}}


def _winner(row: Dict[str, Any]) -> Optional[str]:
    if not row["graded"]:
        return row["choice"]
    a, b = row["current"]["score"], row["candidate"]["score"]
    return "same" if a == b else "candidate" if b > a else "current"


def summary(found: Dict[str, Any]) -> Dict[str, Any]:
    """``verdict``: candidate, current, unsure (too few questions for a difference this small) or open (nothing judged yet)."""
    winners = [_winner(row) for row in found["rows"]]
    counts = {choice: winners.count(choice) for choice in _CHOICES}
    better, worse, judged = counts["candidate"], counts["current"], sum(counts.values())
    # How often two equally good models would differ this clearly in one direction (sign test).
    n, k = better + worse, max(better, worse)
    chance = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0
    verdict = "open" if not judged else "unsure" if chance > SURE else "candidate" if better > worse else "current"
    return {**counts, "judged": judged, "open": len(winners) - judged, "verdict": verdict,
            "message": " ".join(filter(None, [_quality_message(verdict, better, worse, judged),
                                              _cost_message(found, "It" if better or worse else "The new model")]))}


def _quality_message(verdict: str, better: int, worse: int, judged: int) -> str:
    if verdict == "open":
        return "Read the answers and choose the better one for each question."
    asked = f"{judged} question{'s' if judged != 1 else ''}"
    if not better and not worse:
        return f"Both did equally well on {asked}."
    counted = f"The new model was better on {better or 'none'} of {asked} and worse on {worse or 'none'}."
    return counted if verdict != "unsure" else f"{counted} That is not enough to be sure; add more questions of your own."


def _cost_message(found: Dict[str, Any], subject: str) -> str:
    now, new = found["current"], found["candidate"]
    parts = []
    if now.get("tps") and new.get("tps"):
        ratio = new["tps"] / now["tps"]
        parts.append("is about as fast" if 0.9 <= ratio <= 1.1 else f"writes {ratio:.1f} times as fast" if ratio > 1 else f"writes at {ratio:.0%} of the speed")
    for key, label in (("vram_mb", "GPU memory"), ("ram_mb", "RAM")):
        if now.get(key) is not None and new.get(key) is not None and abs(new[key] - now[key]) >= 200:
            parts.append(f"uses {abs(new[key] - now[key]) / 1024:.1f} GB {'more' if new[key] > now[key] else 'less'} {label}")
    if not parts:
        return ""
    return f"{subject} {parts[0]}." if len(parts) == 1 else f"{subject} {', '.join(parts[:-1])} and {parts[-1]}."

"""Changes that agents ask for through MCP, and what the person decided.

An agent may read everything, but a download can be many gigabytes and stopping a model affects every app that uses it. So
each kind of change has a rule: ask the person (the default), always allow it, or never. A request that waits is shown on
every page of the UI with what LocalDeploy itself knows about it; the agent's own words are only quoted.

Requests are kept like jobs: until LocalDeploy stops. After a restart, or an hour without an answer, nothing waits and the
agent asks again. What a request would do to other models and names can change while it waits, so that part is looked up
each time it is shown, and an answer to an outdated card is refused."""
from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from .. import jobs
from ..utils import env_bool
from . import config, downloads, estimator, getrun, recommender, scheduler, state
from .engines import get as get_engine

CHANGES = {"get_and_run": "Download and start models", "start_model": "Start models", "stop_model": "Stop models"}
RULES = ("ask", "allow", "never")
_DOWNLOAD = ("ref", "engine", "use_case", "name", "device", "quantize")  # what an agent may choose; all of it is shown or harmless
MAX_WAITING = 10  # an agent that asks in a loop cannot fill the page
WAITS_S = 3600  # an answer to a question nobody waits for any more would surprise the user
_KEPT = 40
_LOCK = threading.Lock()
_REQUESTS: Dict[str, Dict[str, Any]] = {}


# --- the rules -------------------------------------------------------------------------------------------

def rules(trusted: bool = False) -> Dict[str, str]:
    """The rule for each kind of change. LOCALDEPLOY_MCP_ALLOW_CHANGES=true (``trusted``: in the environment of the stdio
    server that asks) allows the ones without a rule of their own."""
    saved = config.hub_section().get("agents") or {}
    default = "allow" if trusted or env_bool("LOCALDEPLOY_MCP_ALLOW_CHANGES", False) else "ask"
    return {change: saved[change] if saved.get(change) in RULES else default for change in CHANGES}


def set_rule(change: str, rule: str) -> Dict[str, str]:
    if change not in CHANGES or rule not in RULES:
        raise ValueError(f"Choose one of {', '.join(CHANGES)} and one of {', '.join(RULES)}.")
    config.save_hub(lambda hub, _config: hub.setdefault("agents", {}).update({change: rule}), f"agents: {change} {rule}")
    return rules()


# --- what a request means ----------------------------------------------------------------------------------

class Meaning(NamedTuple):
    title: str
    fixed: List[str]  # what stays true while the request waits: which model, how large, from where
    now: Callable[[], List[str]]  # what it would do to the other models and names, looked up again each time it is shown


def _model(ref: str) -> str:
    """A file by its name; everything else whole, because what stands before the last slash says whose model it is."""
    ref = ref.removeprefix("ollama:")
    return re.split(r"[\\/]", ref)[-1][: -len(".gguf")] if ref.lower().endswith(".gguf") else ref


def _ollama_source(tag: str) -> str:
    owner, _, rest = tag.partition("/")
    if not rest:
        return "the Ollama library"
    if owner in ("hf.co", "huggingface.co"):
        return f"{rest.partition(':')[0]} on Hugging Face"
    return f"{owner}, which is not the Ollama library" if "." in owner or ":" in owner else f"{owner}'s models in the Ollama library"


def _download_fact(ref: str, steps: Dict[str, Any]) -> str:
    if steps.get("strata_entry"):
        return f"Downloads up to {steps['strata_entry'].get('download_gb')} GB through Strata, unless it is here already"
    download = steps["download"]
    if not download:
        return "The model is already on this computer"
    if download["kind"] == "hf":
        files = [*download["spec"]["files"], *filter(None, [download["spec"].get("projector")])]
        size = sum(int(file.get("size") or 0) for file in files)
        return f"Downloads {size / 1e9:.1f} GB from {download['spec']['repo']} on Hugging Face"
    ollama = download["kind"] == "ollama"
    size = downloads.expected_ollama_size(download["ref"]) if ollama else 0
    return f"Downloads {f'{size / 1e9:.1f} GB' if size else 'a model of unknown size'} from {_ollama_source(download['ref']) if ollama else f'{ref} on Hugging Face'}"


def _engine_fact(engine: str) -> str:
    from .engines.llamacpp import find_server

    missing = engine == "llamacpp" and find_server() is None
    return f"Runs on {get_engine(engine).title}{', which is downloaded and installed first' if missing else ''}"


def _answers_for(name: str) -> Optional[str]:
    """The model that answers a request for ``name`` now: through a name, a deployment's id, a profile or its own tag."""
    from .engines.ollama import installed

    known, profiles = config.deployments(include_disabled_profiles=True), config.load_profiles()
    dep_id = config.names().get(name) or name
    if dep_id.startswith(config.OLLAMA_MODEL):
        return dep_id[len(config.OLLAMA_MODEL):]
    if dep_id in known:
        return str(known[dep_id].get("model"))
    if name in profiles:
        return str(profiles[name].get("model_id"))
    return name if any(dep.get("model") == name for dep in known.values()) or installed(name) else None


def _name_facts(ref: str, use_case: str, name: Optional[str]) -> List[str]:
    facts, reach = [], []
    for given in getrun.names_for(ref, use_case, name):
        before = _answers_for(given)
        if before is None or before.removeprefix("ollama:") == ref.removeprefix("ollama:"):
            reach.append(given)
        else:
            facts.append(f"Requests for {given} go to it instead of {_model(before)}")
    return [*facts, *([f"Programs reach it as {', '.join(reach)}"] if reach else [])]


def _room_facts(dep: Dict[str, Any], estimate: Optional[Dict[str, Any]] = None) -> List[str]:
    if scheduler.is_running(dep["id"]):
        return ["It is running already"]
    room = scheduler.plan(dep, estimate=estimate)
    if not room["fits"]:
        return [room["reason"]]
    stops = ", ".join(resident["dep_id"] for resident in room["evict"])
    return [f"Stops {stops} to make room"] if stops else []


def _download_room(ref: str, use_case: str, steps: Dict[str, Any], device: Optional[str]) -> Callable[[], List[str]]:
    """What must stop for a model that may not be here yet. Its file's header says how much memory it takes."""
    here = not steps["download"] and not steps.get("strata_entry")
    try:
        header = None if here else recommender.header_for(ref)
    except Exception:  # noqa: BLE001 - offline, or a source that shows no header: then it is said that nobody knows
        header = None
    dep = getrun.expected_deployment(ref, use_case, steps, device, header)
    sized = estimator.estimate_remote(header, dep.get("context"), engine=dep["engine"], kind=dep["kind"], settings=dep.get("settings")) if header else None

    def now() -> List[str]:
        if here or sized or scheduler.runs_alone(dep):
            return _room_facts(dep, sized if sized or here else {})
        others = ", ".join(resident["dep_id"] for resident in scheduler.residents())
        return [f"May stop {others} to make room: how much memory it takes is not known yet"] if others else []

    return now


def _describe_download(params: Dict[str, Any]) -> Meaning:
    if not (params.get("ref") and params.get("engine")):
        raise ValueError("Name the model (ref) and the engine.")
    ref, engine, use_case = str(params["ref"]), str(params["engine"]), str(params.get("use_case") or "chat")
    steps = getrun.plan(ref, engine, use_case)  # refuses a file that does not exist before anyone is asked
    fixed = [_download_fact(ref, steps), _engine_fact(engine)]
    if params.get("quantize"):
        fixed.append(f"Makes a smaller {params['quantize']} file from it, once")
    room = _download_room(ref, use_case, steps, params.get("device"))
    entry = steps.get("strata_entry")
    model = entry.get("title") if entry else _model(ref)
    return Meaning(f"{'Download and start' if entry or steps['download'] else 'Start'} {model}", fixed,
                   lambda: [*room(), *_name_facts(ref, use_case, params.get("name"))])


def _describe_start(dep: Dict[str, Any], name: str) -> Meaning:
    if scheduler.is_running(dep["id"]):
        raise ValueError(f"{name} is running already.")
    room = scheduler.plan(dep)
    if not room["fits"]:
        raise ValueError(room["reason"])
    return Meaning(f"Start {name}", [_what(dep)], lambda: _room_facts(dep))


def _describe_stop(dep: Dict[str, Any], name: str) -> Meaning:
    if not scheduler.is_running(dep["id"]):
        raise ValueError(f"{name} is not running.")

    def now() -> List[str]:
        if not scheduler.is_running(dep["id"]):
            return ["It is not running any more"]
        names = sorted(n for n, target in config.names().items() if target == dep["id"])
        return [f"Apps that use {', '.join(names) or 'it'} wait for it to load again"]

    return Meaning(f"Stop {name}", [_what(dep)], now)


def _what(dep: Dict[str, Any]) -> str:
    return f"{_model(str(dep.get('model')))} on {get_engine(dep['engine']).title}"


# --- asking and answering ------------------------------------------------------------------------------------

def ask(change: str, params: Dict[str, Any], reason: str, run: Callable[[Dict[str, Any]], Dict[str, Any]],
        trusted: bool = False) -> Dict[str, Any]:
    """Records a change an agent asks for. ``run`` makes it, now when the rule allows it or when the person does; it gets
    the parameters as they were shown, with a name already turned into the deployment it meant."""
    if change not in CHANGES:
        raise ValueError(f"Agents can ask for: {', '.join(CHANGES)}.")
    rule = rules(trusted)[change]
    if rule == "never":
        raise ValueError(f"Agents may not do this here ({CHANGES[change].lower()}: never). The user can change it on the Clients page.")
    if change == "get_and_run":
        params = {key: params[key] for key in _DOWNLOAD if params.get(key) is not None}
        meaning = _describe_download(params)
    else:
        name = str(params.get("name") or "")
        dep = config.get_deployment(config.resolve(name) or name)
        params = {"deployment": dep["id"]}
        meaning = (_describe_start if change == "start_model" else _describe_stop)(dep, name)
    _expire()
    with _LOCK:
        # The same one again, for example after the agent's client gave up waiting?
        same = next((r for r in _REQUESTS.values() if (r["change"], r["params"]) == (change, params) and _open(r)), None)
        request = same or _new_request(change, params, reason, run, meaning, rule)
        begins = rule == "allow" and request["state"] == "waiting"  # also when it became the rule while this one waited
        if begins:
            request["state"] = "allowed"
    if begins:
        request["facts"] = _facts(request)
        _carry_out(request, "always allowed")
    elif not same:
        state.event("agent", f"An agent asks: {meaning.title}")
    return _public(request)


def _new_request(change: str, params: Dict[str, Any], reason: str, run: Callable[[Dict[str, Any]], Dict[str, Any]],
                 meaning: Meaning, rule: str) -> Dict[str, Any]:
    if rule == "ask" and sum(r["state"] == "waiting" for r in _REQUESTS.values()) >= MAX_WAITING:
        raise ValueError("Too many requests are waiting for the user's answer. Wait for them first.")
    for old in sorted((r for r in _REQUESTS.values() if not _open(r)), key=lambda r: r["asked_at"])[: max(0, len(_REQUESTS) - _KEPT)]:
        _REQUESTS.pop(old["id"], None)
    request = {"id": f"ask-{uuid.uuid4().hex[:10]}", "change": change, "title": meaning.title, "facts": meaning.fixed,
               "reason": " ".join(str(reason or "").split())[:300], "state": "waiting",
               "asked_at": time.time(), "result": None, "params": params, "run": run, "meaning": meaning, "job": None}
    _REQUESTS[request["id"]] = request
    return request


def _facts(request: Dict[str, Any]) -> List[str]:
    """What the request would do as things stand now."""
    try:
        return [*request["meaning"].fixed, *request["meaning"].now()]
    except Exception as exc:  # noqa: BLE001 - for example its deployment was deleted meanwhile
        return [*request["meaning"].fixed, str(exc)]


def answer(request_id: str, allow: bool, always: bool = False, seen: Optional[List[str]] = None) -> Dict[str, Any]:
    """The person's answer. The first one counts; ``always`` also makes it the rule for this kind of change. ``seen``: the
    facts that were on the screen. When they no longer hold, nothing is done and the person looks again."""
    request = _find(request_id)
    facts = _facts(request) if request["state"] == "waiting" else request["facts"]
    with _LOCK:
        if request["state"] != "waiting":
            raise ValueError(f"This request was answered already: {request['state']}." if request["state"] != "expired" else
                             "This request is too old. The agent can ask again.")
        if allow and seen is not None and seen != facts:
            raise ValueError("What this request would do has changed since you saw it. Look at it again.")
        if allow and always:
            set_rule(request["change"], "allow")
        request.update(state="allowed" if allow else "declined", facts=facts)
    if allow:
        _carry_out(request, "allowed")
    else:
        state.event("agent", f"{request['title']}: declined")
    return _public(request)


def _expire() -> None:
    with _LOCK:
        for request in _REQUESTS.values():
            if request["state"] == "waiting" and time.time() - request["asked_at"] > WAITS_S:
                request["state"] = "expired"


def waiting() -> List[Dict[str, Any]]:
    _expire()
    with _LOCK:
        found = [r for r in _REQUESTS.values() if r["state"] == "waiting"]
    return [_public(r) for r in sorted(found, key=lambda r: r["asked_at"])]


def get(request_id: str) -> Dict[str, Any]:
    return _public(_find(request_id))


def _find(request_id: str) -> Dict[str, Any]:
    _expire()
    with _LOCK:
        request = _REQUESTS.get(request_id)
    if not request:
        raise ValueError(f"No request '{request_id}'. LocalDeploy may have restarted since: ask again.")
    return request


def _carry_out(request: Dict[str, Any], how: str) -> None:
    state.event("agent", f"{request['title']}: {how}")
    try:
        result = request["run"](request["params"])
    except Exception as exc:  # noqa: BLE001 - the agent and the person both read why
        result = {"success": False, "error": str(exc) or exc.__class__.__name__}
    # The job itself, not its id: the list of jobs forgets old ones, and the agent may ask how it ended long after.
    request["job"] = jobs.get((result.get("job") or {}).get("id") or "")
    request["result"] = result


def _open(request: Dict[str, Any]) -> bool:
    """Whether the request still waits, or the work it started still goes on."""
    if request["state"] in ("declined", "expired"):
        return False
    return request["result"] is None or bool(request["job"] and not request["job"].finished)


def _public(request: Dict[str, Any]) -> Dict[str, Any]:
    out = {key: value for key, value in request.items() if key not in ("run", "params", "meaning", "job")}
    if request["state"] == "waiting":
        out["facts"] = _facts(request)
    if request["job"]:
        out["result"] = {**request["result"], "job": request["job"].to_dict(tail=20)}
    return out

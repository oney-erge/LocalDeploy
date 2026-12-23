"""Changes that agents ask for through MCP, and what the person decided.

An agent may read everything, but a download can be many gigabytes and stopping a model affects every app that uses it. So
each kind of change has a rule: ask the person (the default), always allow it, or never. A request that waits is shown on
every page of the UI with what LocalDeploy itself knows about it; the agent's own words are only quoted.

Requests are kept like jobs: until LocalDeploy stops. After a restart nothing waits, and the agent asks again."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import jobs
from ..utils import env_bool
from . import config, downloads, getrun, scheduler, state
from .engines import get as get_engine

CHANGES = {"get_and_run": "Download and start models", "start_model": "Start models", "stop_model": "Stop models"}
RULES = ("ask", "allow", "never")
_DOWNLOAD = ("ref", "engine", "use_case", "name", "device", "quantize")  # what an agent may choose; all of it is shown or harmless
MAX_WAITING = 10  # an agent that asks in a loop cannot fill the page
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

def _model(ref: str) -> str:
    return ref.removeprefix("ollama:").rsplit("/", 1)[-1].removesuffix(".gguf")


def _download_fact(ref: str, engine: str, use_case: str) -> str:
    steps = getrun.plan(ref, engine, use_case)  # refuses a file that does not exist before anyone is asked
    if steps.get("strata_entry"):
        return f"Downloads up to {steps['strata_entry'].get('download_gb')} GB through Strata, unless it is here already"
    download = steps["download"]
    if not download:
        return "It is already on this computer: nothing is downloaded"
    if download["kind"] == "hf":
        files = [*download["spec"]["files"], *filter(None, [download["spec"].get("projector")])]
        size = sum(int(file.get("size") or 0) for file in files)
        return f"Downloads {size / 1e9:.1f} GB from {download['spec']['repo']} on Hugging Face"
    size = downloads.expected_ollama_size(download["ref"]) if download["kind"] == "ollama" else 0
    source = "the Ollama library" if download["kind"] == "ollama" else f"{ref} on Hugging Face"
    return f"Downloads {f'{size / 1e9:.1f} GB' if size else 'a model of unknown size'} from {source}"


def _describe_download(params: Dict[str, Any]) -> Tuple[str, List[str]]:
    if not (params.get("ref") and params.get("engine")):
        raise ValueError("Name the model (ref) and the engine.")
    ref, engine, use_case = str(params["ref"]), str(params["engine"]), str(params.get("use_case") or "chat")
    facts = [_download_fact(ref, engine, use_case), f"Runs on {get_engine(engine).title}"]
    if params.get("quantize"):
        facts.append(f"Makes a smaller {params['quantize']} file from it, once")
    names, known = config.names(), config.deployments(include_disabled_profiles=True)
    for name in getrun.names_for(ref, use_case, params.get("name")):
        now = known.get(names.get(name) or "")
        if now and _model(str(now.get("model"))) != _model(ref):
            facts.append(f"{name} will use it instead of {_model(str(now['model']))}")
    return f"Download and start {_model(ref)}", facts


def _describe_start(dep: Dict[str, Any], name: str) -> Tuple[str, List[str]]:
    if scheduler.is_running(dep["id"]):
        raise ValueError(f"{name} is running already.")
    room = scheduler.plan(dep)
    if not room["fits"]:
        raise ValueError(room["reason"])
    stops = [resident["dep_id"] for resident in room["evict"]]
    return f"Start {name}", [_what(dep), *([f"Stops {', '.join(stops)} to make room"] if stops else [])]


def _describe_stop(dep: Dict[str, Any], name: str) -> Tuple[str, List[str]]:
    if not scheduler.is_running(dep["id"]):
        raise ValueError(f"{name} is not running.")
    names = sorted(n for n, target in config.names().items() if target == dep["id"])
    used = f"Apps that use {', '.join(names)} wait for it to load again" if names else "Apps that use it wait for it to load again"
    return f"Stop {name}", [_what(dep), used]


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
        title, facts = _describe_download(params)
    else:
        name = str(params.get("name") or "")
        dep = config.get_deployment(config.resolve(name) or name)
        params = {"deployment": dep["id"]}
        title, facts = (_describe_start if change == "start_model" else _describe_stop)(dep, name)
    with _LOCK:
        same = next((r for r in _REQUESTS.values() if (r["change"], r["params"]) == (change, params) and _open(r)), None)
        if same:  # asked again, for example after the agent's client gave up waiting
            return _public(same)
        if rule == "ask" and sum(r["state"] == "waiting" for r in _REQUESTS.values()) >= MAX_WAITING:
            raise ValueError("Too many requests are waiting for the user's answer. Wait for them first.")
        for old in sorted((r for r in _REQUESTS.values() if not _open(r)), key=lambda r: r["asked_at"])[: max(0, len(_REQUESTS) - _KEPT)]:
            _REQUESTS.pop(old["id"], None)
        request = {"id": f"ask-{uuid.uuid4().hex[:10]}", "change": change, "title": title, "facts": facts,
                   "reason": " ".join(str(reason or "").split())[:300], "state": "waiting" if rule == "ask" else "allowed",
                   "asked_at": time.time(), "result": None, "params": params, "run": run}
        _REQUESTS[request["id"]] = request
    if rule == "allow":
        _carry_out(request, "always allowed")
    else:
        state.event("agent", f"An agent asks: {title}")
    return _public(request)


def answer(request_id: str, allow: bool, always: bool = False) -> Dict[str, Any]:
    """The person's answer. The first one counts; ``always`` also makes it the rule for this kind of change."""
    request = _find(request_id)
    if allow and always:
        set_rule(request["change"], "allow")
    with _LOCK:
        if request["state"] != "waiting":
            raise ValueError(f"This request was answered already: {request['state']}.")
        request["state"] = "allowed" if allow else "declined"
    if allow:
        _carry_out(request, "allowed")
    else:
        state.event("agent", f"{request['title']}: declined")
    return _public(request)


def waiting() -> List[Dict[str, Any]]:
    with _LOCK:
        found = [r for r in _REQUESTS.values() if r["state"] == "waiting"]
    return [_public(r) for r in sorted(found, key=lambda r: r["asked_at"])]


def get(request_id: str) -> Dict[str, Any]:
    return _public(_find(request_id))


def _find(request_id: str) -> Dict[str, Any]:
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
    request["result"] = result


def _job_id(request: Dict[str, Any]) -> Optional[str]:
    return ((request["result"] or {}).get("job") or {}).get("id")


def _open(request: Dict[str, Any]) -> bool:
    """Whether the request still waits, or the work it started still goes on."""
    if request["state"] == "declined":
        return False
    job = jobs.get(_job_id(request) or "")
    return request["result"] is None or bool(job and not job.finished)


def _public(request: Dict[str, Any]) -> Dict[str, Any]:
    job = jobs.get(_job_id(request) or "")
    out = {key: value for key, value in request.items() if key not in ("run", "params")}
    if job:
        out["result"] = {**request["result"], "job": job.to_dict(tail=20)}
    return out

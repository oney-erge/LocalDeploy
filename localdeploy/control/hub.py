"""/hub/* routes: engines, library, deployments, names, groups, running models, doctor, clients,
Ollama settings, tuning and the quality check. Long operations run as jobs (GET /hub/jobs/{id})."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..hub import (accuracy, approvals, better, browse, clients, config, doctor, downloads, estimator, getrun, library, ollama_settings, presets, quality,
                   quickcheck, recommender, scheduler, state, tune)
from ..hub import catalog
from ..hub.engines import EngineError, get as get_engine, registry
from .. import jobs
from ..streaming import aclose_quietly, event_data

router = APIRouter(prefix="/hub")


def _warm_caches() -> None:
    """Read what is running once at startup (Strata's launch plan takes seconds the first time), so the first page
    load is fast. Read-only; skipped in tests."""
    import sys
    import threading

    from ..hub import system

    if system.ALLOW_CHANGES and "pytest" not in sys.modules:
        def warm() -> None:
            try:
                downloads.ensure_worker()  # resume downloads a restart interrupted
                scheduler.residents()
                library.items()  # the model stores, which Discover's recommendations read
            except Exception:  # noqa: BLE001 - only a cache warm-up
                pass

        threading.Thread(target=warm, name="localdeploy-hub-warmup", daemon=True).start()


_warm_caches()


def _safe(fn: Callable[[], Any]) -> Dict[str, Any]:
    try:
        result = fn()
        return {"success": True, **(result if isinstance(result, dict) else {"result": result})}
    except (EngineError, ValueError, RuntimeError, KeyError) as exc:
        return {"success": False, "error": str(exc)}


def _job(kind: str, label: str, target: Callable[[Any], Any], key: Optional[str] = None) -> Dict[str, Any]:
    busy = jobs.active(kind, key)
    if busy:
        return {"success": False, "error": f"Already running: {busy.label}", "job": busy.to_dict()}
    return {"success": True, "job": jobs.submit(kind, label, target, profile=key).to_dict()}


# --- overview ------------------------------------------------------------------------------------------

@router.get("/overview")
def overview() -> Dict[str, Any]:
    deps = config.deployments()
    running = scheduler.residents(deps)
    return {"success": True, "budget": estimator.budget(), "running": running, "names": config.names(),
            "groups": config.groups(), "events": state.events(20),
            "engines": {n: {"title": e.title, **e.detect()} for n, e in registry().items()}}


@router.get("/engines")
def engines() -> Dict[str, Any]:
    return {"success": True, "engines": [{"name": n, "title": e.title, "kinds": list(e.kinds), "managed": e.managed_process,
                                          "exclusive": e.exclusive_default, "sleep": e.supports_sleep, **e.detect()}
                                         for n, e in registry().items()]}


class InstallRequest(BaseModel):
    options: Optional[Dict[str, Any]] = None


@router.post("/engines/{name}/install")
def install_engine(name: str, req: InstallRequest) -> Dict[str, Any]:
    from ..utils import offline_mode

    try:
        engine = get_engine(name)
    except EngineError as exc:
        return {"success": False, "error": str(exc)}
    if offline_mode():
        return {"success": False, "error": f"OFFLINE=true: installing {engine.title} needs the internet, so it is switched off."}
    return _job("install", f"Install {engine.title}", lambda job: engine.install(job, req.options), name)


@router.post("/engines/{name}/look")
def look_for_engine(name: str) -> Dict[str, Any]:
    """Find out whether an engine is installed where GET /hub/engines may not look by itself: WSL is started for it."""
    def look() -> Dict[str, Any]:
        found = get_engine(name).look()
        library.forget()  # models inside WSL can be read now
        return {"engine": {"name": name, **found}}

    return _safe(look)


# --- library -------------------------------------------------------------------------------------------

@router.get("/library")
def library_list(refresh: bool = False) -> Dict[str, Any]:
    items = library.items(refresh=refresh)
    return {"success": True, "items": items, "summary": library.summary(items)}


class ItemRequest(BaseModel):
    id: str
    confirm: bool = False
    force: bool = False


@router.post("/library/delete-preview")
def library_delete_preview(req: ItemRequest) -> Dict[str, Any]:
    return _safe(lambda: library.delete_preview(req.id))


@router.post("/library/delete")
def library_delete(req: ItemRequest) -> Dict[str, Any]:
    return _safe(lambda: library.delete(req.id, confirm=req.confirm, force=req.force))


@router.get("/browse")
def browse_search(q: str, limit: int = 20) -> Dict[str, Any]:
    return _safe(lambda: {"results": browse.search(q, limit)})


@router.get("/browse/files")
def browse_files(repo: str) -> Dict[str, Any]:
    return _safe(lambda: browse.repo_files(repo))


class InspectRequest(BaseModel):
    repo: str
    path: str
    context: Optional[int] = None


@router.post("/browse/inspect")
def browse_inspect(req: InspectRequest) -> Dict[str, Any]:
    return _safe(lambda: browse.inspect(req.repo, req.path, req.context))


class DownloadRequest(BaseModel):
    repo: str
    files: List[Dict[str, Any]]
    projector: Optional[Dict[str, Any]] = None
    create_deployment: Optional[Dict[str, Any]] = None  # {id, kind, name}


@router.post("/browse/download")
def browse_download(req: DownloadRequest) -> Dict[str, Any]:
    def work(job: Any) -> Dict[str, Any]:
        got = browse.download_quant(job, req.repo, req.files, req.projector)
        if req.create_deployment:
            spec = req.create_deployment
            dep_id = spec.get("id") or presets._slug(req.repo.split("/")[-1])  # noqa: SLF001
            config.upsert_deployment(dep_id, {"engine": "llamacpp", "model": got["model_ref"], "kind": spec.get("kind", "chat"),
                                              "title": req.repo, "context": spec.get("context")})
            if spec.get("name"):
                config.set_name(spec["name"], dep_id)
            got["deployment"] = dep_id
        return got

    return _job("download", f"Download {req.repo}", work, req.repo)


# --- deployments, names, groups ------------------------------------------------------------------------

@router.get("/deployments")
def deployments_list() -> Dict[str, Any]:
    deps = config.deployments(include_disabled_profiles=False)
    running = {r["dep_id"]: r for r in scheduler.residents(deps)}
    machine = estimator.budget()
    out = []
    for dep in deps.values():
        item = {k: v for k, v in dep.items() if k != "profile"}
        item["running"] = running.get(dep["id"])
        try:
            item["estimate"] = estimator.estimate(dep, machine=machine)
        except Exception as exc:  # noqa: BLE001
            item["estimate"] = {"verdict": "unknown", "headline": str(exc)}
        item["quickcheck"] = quickcheck.latest(dep)
        out.append(item)
    return {"success": True, "deployments": out, "names": config.names(), "names_before": config.names_before(deps), "groups": config.groups(),
            "budget": machine}


class DeploymentRequest(BaseModel):
    id: str
    engine: str
    model: str
    kind: str = "chat"
    context: Optional[int] = None
    kv: Optional[str] = None
    settings: Optional[Dict[str, Any]] = None
    ttl_minutes: Optional[int] = None
    pin: bool = False
    exclusive: Optional[bool] = None
    title: Optional[str] = None
    request_defaults: Optional[Dict[str, Any]] = None
    name: Optional[str] = None  # also map this client-facing name to the deployment


@router.post("/deployments")
def deployments_upsert(req: DeploymentRequest) -> Dict[str, Any]:
    def work() -> Dict[str, Any]:
        fields = {k: v for k, v in req.model_dump().items() if k not in ("id", "name") and v is not None}
        dep = config.upsert_deployment(req.id, fields)
        if req.name:
            config.set_name(req.name, req.id)
        return {"deployment": {k: v for k, v in dep.items() if k != "profile"}}

    return _safe(work)


@router.delete("/deployments/{dep_id}")
def deployments_delete(dep_id: str) -> Dict[str, Any]:
    def work() -> Dict[str, Any]:
        if scheduler.is_running(dep_id):
            scheduler.stop(dep_id, "deployment deleted")
        config.delete_deployment(dep_id)
        return {"deleted": dep_id}

    return _safe(work)


@router.post("/deployments/{dep_id}/estimate")
def deployment_estimate(dep_id: str) -> Dict[str, Any]:
    return _safe(lambda: {"estimate": estimator.estimate(config.get_deployment(dep_id)), "plan": _plan_view(dep_id)})


def _plan_view(dep_id: str) -> Dict[str, Any]:
    decision = scheduler.plan(config.get_deployment(dep_id))
    return {"fits": decision["fits"], "reason": decision["reason"], "evict": [r["dep_id"] for r in decision["evict"]]}


@router.post("/deployments/{dep_id}/start")
def deployment_start(dep_id: str) -> Dict[str, Any]:
    return _start(dep_id, "started from the UI")


def _start(dep_id: str, why: str) -> Dict[str, Any]:
    return _job("start", f"Start {dep_id}", lambda job: scheduler.start(dep_id, job=job, reason=why), dep_id)


@router.post("/deployments/{dep_id}/stop")
def deployment_stop(dep_id: str) -> Dict[str, Any]:
    return _safe(lambda: scheduler.stop(dep_id, "stopped from the UI"))


class TuneRequest(BaseModel):
    experimental: bool = False  # also try young techniques (EAGLE-3, DFlash, FP8 or TurboQuant KV cache)
    only: Optional[List[str]] = None  # technique ids or candidate names


@router.post("/deployments/{dep_id}/tune")
def deployment_tune(dep_id: str, req: Optional[TuneRequest] = None) -> Dict[str, Any]:
    req = req or TuneRequest()
    return _job("tune", f"Tune {dep_id}", lambda job: tune.tune(job, dep_id, req.only, req.experimental), dep_id)


class SpeedupRequest(BaseModel):
    id: str
    on: bool


@router.get("/deployments/{dep_id}/speedups")
def deployment_speedups(dep_id: str) -> Dict[str, Any]:
    from ..hub import speedups

    return _safe(lambda: speedups.list_for(dep_id))


@router.post("/deployments/{dep_id}/speedups")
def deployment_speedup_set(dep_id: str, req: SpeedupRequest) -> Dict[str, Any]:
    from ..hub import speedups

    return _safe(lambda: speedups.set_technique(dep_id, req.id, req.on))


@router.post("/deployments/{dep_id}/measure")
def deployment_measure(dep_id: str) -> Dict[str, Any]:
    return _safe(lambda: {"measured": tune.measure(dep_id)})


class NameRequest(BaseModel):
    name: str
    deployment: Optional[str] = None


@router.post("/names")
def names_set(req: NameRequest) -> Dict[str, Any]:
    return _safe(lambda: (config.set_name(req.name, req.deployment), {"names": config.names()})[1])


@router.post("/names/undo")
def names_undo(req: NameRequest) -> Dict[str, Any]:
    """Point a name back at the deployment it had before its last change."""
    return _safe(lambda: {"deployment": config.restore_name(req.name), "names": config.names()})


class GroupRequest(BaseModel):
    name: str
    members: Optional[List[str]] = None
    mode: str = "shared"


@router.post("/groups")
def groups_set(req: GroupRequest) -> Dict[str, Any]:
    return _safe(lambda: (config.set_group(req.name, req.members, req.mode), {"groups": config.groups()})[1])


@router.post("/groups/{name}/start")
def group_start(name: str) -> Dict[str, Any]:
    return _job("group", f"Start group {name}", lambda job: scheduler.start_group(name, job), name)


@router.post("/groups/{name}/stop")
def group_stop(name: str) -> Dict[str, Any]:
    def work() -> Dict[str, Any]:
        members = (config.groups().get(name) or {}).get("members") or []
        running = {r["dep_id"] for r in scheduler.residents()}
        return {"stopped": [scheduler.stop(m, f"group {name} stopped")["stopped"] for m in members if m in running]}

    return _safe(work)


@router.get("/running")
def running_list() -> Dict[str, Any]:
    return {"success": True, "running": scheduler.residents(), "budget": estimator.budget(), "names": config.names()}


class BudgetRequest(BaseModel):
    vram_reserve_mb: Optional[int] = None
    ram_reserve_mb: Optional[int] = None
    reset: bool = False  # back to the defaults: 1.5 GB of VRAM, and 6 GB of RAM or a quarter of it


@router.post("/budget")
def budget_set(req: BudgetRequest) -> Dict[str, Any]:
    """The memory LocalDeploy leaves free for the desktop and other programs (``hub.budget`` in config.json). A smaller
    reserve lets bigger models start; the scheduler admits every start against what is left."""
    def work() -> Dict[str, Any]:
        machine = estimator.budget()
        for value, total, label in ((req.vram_reserve_mb, machine.get("vram_total_mb"), "VRAM"),
                                    (req.ram_reserve_mb, machine.get("ram_total_mb"), "RAM")):
            if value is not None and (value < 0 or (total and value >= int(total))):
                raise ValueError(f"The {label} reserve must be at least 0 and less than the {int(total or 0) / 1024:.1f} GB "
                                 f"this machine has.")

        def mutate(hub: Dict[str, Any], _config: Dict[str, Any]) -> None:
            budget = hub.setdefault("budget", {})
            for key in ("vram_reserve_mb", "ram_reserve_mb"):
                value = getattr(req, key)
                if req.reset:
                    budget.pop(key, None)
                elif value is not None:
                    budget[key] = int(value)

        config.save_hub(mutate, reason="memory budget")
        return {"budget": estimator.budget()}

    return _safe(work)


@router.post("/reap")
def reap() -> Dict[str, Any]:
    return {"success": True, "stopped": scheduler.reap_idle()}


# --- setup wizard, doctor, clients, Ollama settings ------------------------------------------------------

@router.get("/wizard")
def wizard_propose() -> Dict[str, Any]:
    return _safe(presets.propose)


class WizardApply(BaseModel):
    proposal: Dict[str, Any]


@router.post("/wizard/apply")
def wizard_apply(req: WizardApply) -> Dict[str, Any]:
    return _job("wizard", "Apply setup", lambda job: presets.apply(req.proposal, job))


@router.get("/doctor")
def doctor_run() -> Dict[str, Any]:
    return {"success": True, **doctor.run_checks()}


class FixRequest(BaseModel):
    fix: str


@router.post("/doctor/fix")
def doctor_fix(req: FixRequest) -> Dict[str, Any]:
    return _safe(lambda: doctor.apply_fix(req.fix))


@router.get("/clients")
def clients_list(request: Request) -> Dict[str, Any]:
    mcp = any(getattr(route, "path", None) == "/mcp" for route in request.app.routes)  # off with ENABLE_MCP=false
    return {"success": True, "clients": clients.status(), "gateway": clients.gateway_url(), "names": sorted(clients.model_entries()),
            "mcp": mcp}


class ClientRequest(BaseModel):
    default: Optional[str] = None


@router.post("/clients/test")
async def client_test(req: ClientRequest) -> Dict[str, Any]:
    from starlette.concurrency import run_in_threadpool

    from ..hub import proxy
    import json

    from ..hub import routing

    if not req.default:
        return {"success": False, "error": "Choose a model to test."}
    greeting = {"model": req.default, "messages": [{"role": "user", "content": "Reply with a short greeting. /no_think"}]}
    dep_id = proxy.target(req.default)
    routed_to = None
    if not dep_id and routing.is_router(req.default):
        # A router (local/auto) is tested the way clients use it: its decision model picks the model that answers.
        try:
            routed = await run_in_threadpool(routing.route, req.default, "chat", greeting)
        except (routing.Blocked, routing.RoutingError) as exc:
            return {"success": False, "error": str(exc)}
        dep_id, routed_to, greeting = routed["dep_id"], routed["target"], routed["body"]
    if not dep_id:
        return {"success": False, "error": "This model name is no longer available."}
    # A reasoning model may think before it greets, even when asked not to: give it room to reach the answer.
    try:
        reasoning = bool(clients._capabilities(config.get_deployment(dep_id))["reasoning"])  # noqa: SLF001
    except Exception:  # noqa: BLE001 - an unknown deployment shape only changes the budget
        reasoning = False
    # forward() blocks while it starts the model and waits for the engine's first bytes: keep it off the event loop.
    response = await run_in_threadpool(proxy.forward, dep_id, "chat", {
        **greeting, "max_tokens": 1024 if reasoning else 256, "stream": True})
    if response.status_code >= 400:
        return {"success": False, "error": proxy.error_text(response)}
    parts = []
    reasoned = False  # a model that ignores /no_think can spend the whole test budget reasoning: it still answered
    complete = False
    try:
        async for data in event_data(response.body_iterator):
            if data == "[DONE]":
                complete = True
            else:
                try:
                    parsed = json.loads(data)
                except ValueError:
                    return {"success": False, "error": "The model returned an invalid stream."}
                if not isinstance(parsed, dict):
                    return {"success": False, "error": "The model returned an invalid stream."}
                if parsed.get("error"):
                    return {"success": False, "error": proxy.error_message(parsed)}
                for choice in parsed.get("choices") or []:
                    delta = (choice.get("delta") if isinstance(choice, dict) else None) or {}
                    parts.append(delta.get("content") or "")
                    reasoned = reasoned or bool(delta.get("reasoning_content") or delta.get("reasoning"))
    finally:
        await aclose_quietly(response.body_iterator)
    answer = "".join(parts)
    if not complete:
        return {"success": False, "error": "The model stream ended early."}
    if not answer and not reasoned:
        return {"success": False, "error": "The model returned no text. Try another model."}
    return {"success": True, "model": req.default, "answer": answer, "reasoning_only": not answer, "routed_to": routed_to}


# --- routers (local/auto) -------------------------------------------------------------------------------------------

class RouterRequest(BaseModel):
    name: str
    spec: Optional[Dict[str, Any]] = None
    replace: bool = False


class RouterTestRequest(BaseModel):
    name: Optional[str] = None
    spec: Optional[Dict[str, Any]] = None  # an unsaved definition, tried before saving
    messages: List[str]


class RouterEvaluateRequest(BaseModel):
    name: Optional[str] = None  # a router: its decision model and question
    decision: Optional[str] = None  # or a decision name with an explicit question and options
    question: Optional[str] = None
    options: Optional[Dict[str, str]] = None
    items: List[Dict[str, str]]  # [{text, label}]


@router.get("/routers")
def routers_list() -> Dict[str, Any]:
    from ..hub import routing

    found = routing.routers()
    return {"success": True, "routers": {name: {**spec, "stats": routing.stats(name)} for name, spec in found.items()},
            "suggestion": routing.suggest() if not found else None}


@router.post("/routers")
def routers_save(req: RouterRequest) -> Dict[str, Any]:
    from ..hub import routing

    return _safe(lambda: {"router": routing.save(req.name, req.spec or {}, replace=req.replace)})


@router.post("/routers/delete")
def routers_delete(req: RouterRequest) -> Dict[str, Any]:
    from ..hub import routing

    return _safe(lambda: routing.delete(req.name) or {"deleted": req.name})


def _router_spec(name: Optional[str], spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from ..hub import routing

    if spec is not None:  # an unsaved definition: checked the same way as a saved one
        return routing.validate(name or "local/router-test", spec)
    found = routing.routers().get(name or "")
    if not found:
        raise ValueError(f"No router named {name}.")
    return found


@router.post("/routers/test")
def routers_test(req: RouterTestRequest) -> Dict[str, Any]:
    from ..hub import routing

    return _safe(lambda: {"results": routing.test(_router_spec(req.name, req.spec), [m for m in req.messages if m.strip()])})


@router.post("/routers/evaluate")
def routers_evaluate(req: RouterEvaluateRequest) -> Dict[str, Any]:
    from ..hub import routing

    def work(job: Any) -> Dict[str, Any]:
        if req.name:
            spec = _router_spec(req.name, None)
            decision, question = spec["decision"], spec["question"]
            options = {o: r["description"] for o, r in spec["routes"].items()}
        else:
            decision, question, options = req.decision or "", req.question or "", req.options or {}
        job.update(phase="evaluate", message=f"Asking {decision} about {len(req.items)} labeled messages")
        return routing.evaluate(decision, question, options, req.items)

    return _job("evaluate", f"Evaluate {req.name or req.decision}", work, req.name or req.decision)


@router.post("/clients/{client_id}/configure")
def client_configure(client_id: str, req: ClientRequest) -> Dict[str, Any]:
    return _safe(lambda: clients.configure(client_id, set_default=req.default))


@router.get("/ollama/settings")
def ollama_settings_get() -> Dict[str, Any]:
    return {"success": True, **ollama_settings.status()}


class OllamaSettingsRequest(BaseModel):
    values: Optional[Dict[str, str]] = None
    restart: bool = True


@router.post("/ollama/settings")
def ollama_settings_apply(req: OllamaSettingsRequest) -> Dict[str, Any]:
    return _safe(lambda: ollama_settings.apply(req.values, restart=req.restart))


class QualityRequest(BaseModel):
    reference: str
    candidate: str
    limit: int = 8
    max_tokens: int = 384


@router.post("/quality")
def quality_check(req: QualityRequest) -> Dict[str, Any]:
    return _job("quality", f"Quality {req.candidate} vs {req.reference}",
                lambda job: quality.run(job, req.reference, req.candidate, req.limit, req.max_tokens))


@router.get("/events")
def events_list(limit: int = 100) -> Dict[str, Any]:
    return {"success": True, "events": state.events(limit)}


@router.get("/measurements")
def measurements_list(deployment: Optional[str] = None) -> Dict[str, Any]:
    return {"success": True, "measurements": state.measurements(deployment)}


@router.get("/accuracy")
def accuracy_report() -> Dict[str, Any]:
    """Expected against measured memory and speed for every model measured here, and what a file of it would contain."""
    return _safe(accuracy.report)


@router.get("/jobs/{job_id}")
def job_get(job_id: str) -> Dict[str, Any]:
    job = jobs.get(job_id)
    return {"success": bool(job), "job": job.to_dict(tail=200) if job else None, "error": None if job else "Unknown job."}


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> Dict[str, Any]:
    return {"success": jobs.cancel(job_id)}


# --- discover, recommend, get & run, downloads, quick check -------------------------------------------------

@router.get("/discover")
def discover(q: str = "", source: Optional[str] = None, use_case: Optional[str] = None, format: Optional[str] = None,  # noqa: A002
             limit: int = 30) -> Dict[str, Any]:
    return _safe(lambda: catalog.search(q, source=source, use_case=use_case, fmt=format, limit=limit))


@router.get("/discover/{source}/{key:path}")
def discover_detail(source: str, key: str) -> Dict[str, Any]:
    return _safe(lambda: {"model": catalog.detail(source, key)})


@router.get("/discover-estimate")
def discover_estimate(ref: str, use_case: str = "chat", context: Optional[int] = None,
                      engine: Optional[str] = None) -> Dict[str, Any]:
    """Estimate GPU and system memory at several context lengths from a single GGUF header."""
    def work() -> Dict[str, Any]:
        if context is not None and context <= 0:
            raise ValueError("Context length must be positive.")
        info = recommender.header_for(ref)
        if not info:
            raise ValueError("No GGUF header for this reference (Strata and safetensors models are sized by their engine).")
        limit = int(info.get("context_length") or 0)
        default = recommender.CONTEXT.get(use_case, 16384)
        selected = context or (min(default, limit) if limit else default)
        # Keep the requested result for existing clients. Only suggest comparisons within the trained context.
        contexts = {selected}
        contexts.update(n for n in (8192, 32768, 131072) if n <= limit)
        machine = estimator.budget()
        runtime = engine or ("llamacpp" if ref.startswith("hf:") else "ollama")
        kind = getrun.KIND_FOR_USE_CASE.get(use_case, "chat")
        estimates = {n: estimator.estimate_remote(info, n, machine=machine, engine=runtime, kind=kind)
                     for n in sorted(contexts)}
        if runtime == "llamacpp":
            options = estimator.expert_options(info, selected, machine, kind)
            if options:
                estimates[selected]["expert_options"] = options
        return {"estimate": estimates[selected], "estimates": list(estimates.values()),
                "model": {k: info.get(k) for k in ("arch", "quant", "params_b", "layers", "experts", "experts_used", "mtp_layers", "context_length")}}

    return _safe(work)


@router.get("/recommend")
def recommend_route(use_case: str = "coding", prefer: str = "balanced", limit: int = 3, online: bool = True) -> Dict[str, Any]:
    return _safe(lambda: recommender.recommend(use_case, prefer=prefer, limit=limit, online=online))


class GetAndRunRequest(BaseModel):
    ref: str
    engine: str
    use_case: str = "chat"
    name: Optional[str] = None
    context: Optional[int] = None
    take_use_case_name: bool = False
    client_default: Optional[str] = None
    check: bool = True
    device: Optional[str] = None  # decision models: auto, cpu or gpu
    quantize: Optional[str] = None  # make this quantization once from a BF16/F16 GGUF (for example Q4_K_M)
    use_reserve: bool = False  # Start anyway: the model may use the RAM LocalDeploy keeps free for other programs
    reasoning: Optional[str] = None  # llama.cpp chat models: "off" answers without thinking unless a request asks
    title: Optional[str] = None  # the model's name for the job's label ("Get & run Qwen3.5 0.8B")


@router.post("/get-and-run")
def get_and_run_route(req: GetAndRunRequest) -> Dict[str, Any]:
    if req.reasoning not in (None, "on", "off", "auto"):
        return {"success": False, "error": "reasoning is on, off or auto."}
    return _job("get-and-run", f"Get & run {req.title or req.ref}",
                lambda job: getrun.get_and_run(job, req.ref, req.engine, req.use_case, req.name, req.context,
                                               req.take_use_case_name, req.client_default, req.check, req.device,
                                               req.quantize, req.use_reserve, req.reasoning), req.ref)


class PickBestRequest(BaseModel):
    use_case: str = "coding"
    prefer: str = "balanced"
    client_default: Optional[str] = None


@router.post("/pick-best")
def pick_best_route(req: PickBestRequest) -> Dict[str, Any]:
    return _job("get-and-run", f"Best {req.use_case} model for this machine",
                lambda job: getrun.pick_best(job, req.use_case, req.prefer, req.client_default), f"best:{req.use_case}")


# --- changes agents ask for (MCP) -----------------------------------------------------------------------

_AGENT_CHANGES: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "get_and_run": lambda params: get_and_run_route(GetAndRunRequest(**params)),
    "start_model": lambda params: _start(params["deployment"], "asked for by an agent"),
    "stop_model": lambda params: _safe(lambda: scheduler.stop(params["deployment"], "asked for by an agent")),
}


@router.get("/agents")
def agents_overview() -> Dict[str, Any]:
    """The requests that wait for the user's answer, and the rule for each kind of change (ask, allow or never)."""
    return {"success": True, "waiting": approvals.waiting(),
            "rules": [{"change": change, "title": approvals.CHANGES[change], "rule": rule} for change, rule in approvals.rules().items()]}


class AgentRule(BaseModel):
    change: str
    rule: str


@router.post("/agents/rules")
def agents_rule(req: AgentRule) -> Dict[str, Any]:
    return _safe(lambda: {"rules": approvals.set_rule(req.change, req.rule)})


class AgentAsk(BaseModel):
    change: str  # get_and_run, start_model or stop_model
    params: Dict[str, Any] = {}
    reason: str = ""  # the agent's own words, shown as such
    trusted: bool = False  # the stdio server's environment has LOCALDEPLOY_MCP_ALLOW_CHANGES=true


@router.post("/agents/requests")
def agents_ask(req: AgentAsk) -> Dict[str, Any]:
    """Ask for a change on an agent's behalf. It waits for the user unless a rule already answers it."""
    return _safe(lambda: {"request": approvals.ask(req.change, req.params, req.reason, _AGENT_CHANGES.get(req.change), req.trusted),
                          "answer_at": f"{clients.gateway_url()}/ui/"})


@router.get("/agents/requests/{request_id}")
def agents_request(request_id: str) -> Dict[str, Any]:
    return _safe(lambda: {"request": approvals.get(request_id), "answer_at": f"{clients.gateway_url()}/ui/"})


class AgentAnswer(BaseModel):
    allow: bool
    always: bool = False  # also allow this kind of change from now on
    seen: Optional[List[str]] = None  # the facts on the screen; when they no longer hold, nothing is done


@router.post("/agents/requests/{request_id}/answer")
def agents_answer(request_id: str, req: AgentAnswer) -> Dict[str, Any]:
    return _safe(lambda: {"request": approvals.answer(request_id, req.allow, req.always, req.seen)})


# --- is there something better? -------------------------------------------------------------------------

@router.get("/better")
def better_find(name: str, use_case: Optional[str] = None, prefer: str = "balanced", online: bool = True) -> Dict[str, Any]:
    """The model behind a name, ranked with the models that would run on this machine."""
    return _safe(lambda: better.find(name, use_case, prefer, online))


class BetterTrialRequest(BaseModel):
    name: str
    deployment: Optional[str] = None  # a model that is set up already, or
    ref: Optional[str] = None  # one to download when needed, as /hub/better and /hub/discover name it
    engine: Optional[str] = None
    context: Optional[int] = None
    use_case: Optional[str] = None


@router.post("/better/try")
def better_try(req: BetterTrialRequest) -> Dict[str, Any]:
    """Set the other model up next to the one in use and ask both the same questions. The name does not change."""
    wanted = req.model_dump(include={"deployment", "ref", "engine", "context"})
    return _job("better", f"Compare {req.name} with {req.deployment or req.ref}",
                lambda job: better.trial(job, req.name, wanted, req.use_case), f"better:{req.name}")


@router.get("/better/last")
def better_last(name: str) -> Dict[str, Any]:
    """The last comparison for a name and what came out of it, the questions for the next one, and the job of one that runs now."""
    running = jobs.active("better", f"better:{name}")
    return _safe(lambda: {**better.last(name), "questions": state.questions(name), "job": running.id if running else None})


class BetterJudgeRequest(BaseModel):
    name: str
    at: float  # the comparison's own time, so an answer never lands on a newer one
    row: int
    choice: Optional[str] = None  # current, candidate, same, or null to take it back


@router.post("/better/judge")
def better_judge(req: BetterJudgeRequest) -> Dict[str, Any]:
    return _safe(lambda: better.judge(req.name, req.at, req.row, req.choice))


class QuestionRequest(BaseModel):
    name: str
    content: Union[str, List[Dict[str, Any]]]  # text, or text and images as a chat message holds them
    expect: Optional[str] = None  # text a right answer contains; without it you judge


@router.post("/questions")
def question_add(req: QuestionRequest) -> Dict[str, Any]:
    """Save a question for a name's comparisons. It stays on this machine."""
    return _safe(lambda: {"questions": better.add_question(req.name, req.content, req.expect)})


@router.delete("/questions/{question_id}")
def question_delete(question_id: int) -> Dict[str, Any]:
    return _safe(lambda: {"deleted": state.delete_question(question_id)})


@router.get("/downloads")
def downloads_list() -> Dict[str, Any]:
    return {"success": True, "downloads": downloads.items()}


class DownloadEnqueue(BaseModel):
    ref: str
    engine: str = "ollama"
    use_case: str = "chat"


@router.post("/downloads")
def downloads_add(req: DownloadEnqueue) -> Dict[str, Any]:
    def work() -> Dict[str, Any]:
        steps = getrun.plan(req.ref, req.engine, req.use_case)
        if not steps.get("download"):
            return {"download": None, "message": "Already on this machine."}
        return {"download": downloads.enqueue(**steps["download"])}

    return _safe(work)


@router.post("/downloads/{item_id}/{action}")
def downloads_action(item_id: str, action: str) -> Dict[str, Any]:
    actions = {"pause": downloads.pause, "resume": downloads.resume, "cancel": downloads.cancel}
    if action not in actions:
        return {"success": False, "error": "action must be pause, resume or cancel"}
    return _safe(lambda: {"download": actions[action](item_id)})


@router.post("/quickcheck/{dep_id}")
def quickcheck_route(dep_id: str) -> Dict[str, Any]:
    return _job("quickcheck", f"Quick check {dep_id}", lambda job: quickcheck.run(dep_id, job=job), dep_id)


@router.get("/deployments/{dep_id}/logs")
def deployment_logs(dep_id: str, tail: int = 200) -> Dict[str, Any]:
    """The last lines of a deployment's server log, with a plain-language reason when it failed."""
    from ..hub import failures

    def work() -> Dict[str, Any]:
        dep = config.get_deployment(dep_id)
        run = state.get_run(dep_id) or {}
        path = failures.log_path_for(dep, run)
        lines = failures.tail(path, max(10, min(tail, 2000)))
        return {"path": path, "lines": lines, "status": run.get("status"), "why": (run.get("extra") or {}).get("why")
                or failures.explain("\n".join(lines[-80:]))}

    return _safe(work)


@router.get("/external")
def external_servers() -> Dict[str, Any]:
    """OpenAI-compatible servers you run yourself (LM Studio, Docker Model Runner, ...) found on this machine."""
    from ..hub.engines import external

    return {"success": True, "servers": external.discover()}


class CompareRequest(BaseModel):
    deployments: List[str]
    limit: int = 6
    max_tokens: int = 512
    prompts: Optional[List[str]] = None


@router.post("/compare")
def compare_route(req: CompareRequest) -> Dict[str, Any]:
    """Side by side: the same prompts (or graded benchmark tests) on two or more deployments or names."""
    deps = [config.resolve(d) or d for d in req.deployments]
    return _job("compare", f"Compare {', '.join(req.deployments)}",
                lambda job: quality.compare(job, deps, req.limit, req.max_tokens, req.prompts))

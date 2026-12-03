"""Strata control-plane routes (``/strata/*``).

Strata is a first-class backend next to Ollama and llama.cpp. These routes cover everything the UI
and scripts need: discovery (catalog + Hugging Face), memory estimate, download, deploy, stop,
switch, monitoring, speed benchmark and Kilo Code registration. Long operations are jobs:
POST returns a job id, poll ``GET /strata/jobs/{id}``. Existing routes (``/models/serve`` etc.)
dispatch here for profiles whose backend is ``strata``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter
from pydantic import BaseModel

from .. import jobs
from ..strata import catalog, cli, discover, downloads, fit, monitor, runtime
from ..strata.bench import run_speed
from ..strata.install import install_terminal
from ..strata.profile import build_profile, is_strata, strata_block, validate
from ._config import refuse_example, write_config_atomic
from .hardware import detect_hardware

router = APIRouter(prefix="/strata", tags=["strata"])


# ------------------------------------------------------------------ helpers --

def _profiles() -> Dict[str, Dict[str, Any]]:
    from api_server import load_config

    return {n: dict(p, name=p.get("name") or n) for n, p in (load_config().get("profiles") or {}).items() if is_strata(p)}


def _pick(name: Optional[str]) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """(name, profile, error). Without a name: the default profile if it is Strata, else the only/first enabled one."""
    from api_server import load_config

    found = _profiles()
    if name:
        if name in found:
            return name, found[name], None
        return None, None, f"'{name}' is not a Strata profile."
    config = load_config()
    default = config.get("default_profile")
    if default in found:
        return default, found[default], None
    enabled = [n for n, p in found.items() if p.get("enabled", True)]
    if enabled:
        return enabled[0], found[enabled[0]], None
    return None, None, "No Strata profile exists yet. Create one from the catalog (POST /strata/profiles)."


def _job_response(job: jobs.Job) -> Dict[str, Any]:
    return {"success": True, "job": job.to_dict()}


# --------------------------------------------------------------------- status --

@router.get("/status")
def strata_status(profile: Optional[str] = None) -> Dict[str, Any]:
    name, prof, _err = _pick(profile)
    installed = cli.find_strata() is not None
    launches = cli.running_launches() if installed else []
    return {
        "success": True,
        "installed": installed, "path": str(cli.find_strata()) if installed else None,
        "version": cli.version() if installed else None,
        "engine": cli.active_engine() if installed else None,
        "launches": launches,
        "serving_profiles": runtime.serving_profiles(_profiles(), launches) if launches else [],
        "profile": name, "monitor": monitor.snapshot(prof),
        "profiles": sorted(_profiles()),
        "jobs": [j.to_dict(tail=3) for j in jobs.all_jobs()[:6]],
    }


@router.get("/metrics")
def strata_metrics(profile: Optional[str] = None, raw: bool = False) -> Dict[str, Any]:
    _name, prof, _ = _pick(profile)
    return {"success": True, **monitor.snapshot(prof, include_raw=raw)}


# -------------------------------------------------------------------- catalog --

def _entry_view(entry: Dict[str, Any], hw: Dict[str, Any], state: Dict[str, Any], by_catalog: Dict[str, List[str]]) -> Dict[str, Any]:
    context = int(entry.get("default_context") or 131072)
    verdict = fit.estimate_for_hardware(entry, hw, context=context, installed=bool(state.get("complete")),
                                        disk_free_gb=runtime.disk_free_gb())
    return {**entry, "installed": bool(state.get("complete")), "files": state, "supported": catalog.is_supported(entry),
            "fit": verdict, "profiles": by_catalog.get(entry["id"], [])}


@router.get("/catalog")
def strata_catalog() -> Dict[str, Any]:
    hw = detect_hardware()
    entries = catalog.entries()
    by_catalog: Dict[str, List[str]] = {}
    for name, prof in _profiles().items():
        by_catalog.setdefault(strata_block(prof).get("catalog_id") or "", []).append(name)
    have_cli = cli.find_strata() is not None
    empty = {"found": False, "complete": False, "folder": None, "weights_gb": 0.0, "partial_gb": 0.0}
    with ThreadPoolExecutor(max_workers=6) as pool:
        states = list(pool.map(lambda e: catalog.installed_state(e.get("family"), e.get("model")) if have_cli else empty, entries))
    return {"success": True, "installed": have_cli, "source": catalog.load_catalog().get("source"),
            "entries": [_entry_view(e, hw, s, by_catalog) for e, s in zip(entries, states)]}


class DiscoverRequest(BaseModel):
    query: str
    limit: int = 10


@router.post("/discover")
def strata_discover(req: DiscoverRequest) -> Dict[str, Any]:
    return discover.search(req.query, req.limit)


class InspectRequest(BaseModel):
    source: str


@router.post("/inspect")
def strata_inspect(req: InspectRequest) -> Dict[str, Any]:
    return discover.inspect(req.source)


# ------------------------------------------------------------------- profiles --

class CreateProfileRequest(BaseModel):
    catalog_id: Optional[str] = None
    family: Optional[str] = None
    model: Optional[str] = None
    model_path: Optional[str] = None
    custom_label: Optional[str] = None
    overrides: Dict[str, Any] = {}


@router.post("/profiles")
def create_profile(req: CreateProfileRequest) -> Dict[str, Any]:
    """Create (or refresh) a Strata profile from a catalog entry, a family+model pair, or your own GGUF files."""
    from api_server import get_config_path, load_config

    entry = catalog.find(req.catalog_id, req.family, req.model) if not req.model_path else None
    if entry is None:
        if not (req.model_path or (req.family and req.model)):
            return {"success": False, "error": f"No catalog entry '{req.catalog_id or req.model}'. Pass family+model, or model_path for your own files."}
        entry = catalog.entry_from_block({"family": req.family, "model": req.model, "model_path": req.model_path, "custom_label": req.custom_label})
        entry["model_path"], entry["custom_label"] = req.model_path, req.custom_label
    name, profile = build_profile(entry, req.overrides)
    errors = validate(strata_block(profile))
    if errors:
        return {"success": False, "error": " ".join(errors)}
    path = get_config_path()
    refusal = refuse_example(path)
    if refusal:
        return {"success": False, "error": refusal}
    config = load_config()
    config.setdefault("profiles", {})[name] = profile
    err = write_config_atomic(config, path)
    if err:
        return {"success": False, "error": err}
    return {"success": True, "profile": name, "profile_data": profile, "estimate": runtime.estimate_profile(profile)}


class ProfileRequest(BaseModel):
    profile: Optional[str] = None


@router.post("/plan")
def strata_plan(req: ProfileRequest) -> Dict[str, Any]:
    """What Strata would do for this profile (download size, steps) plus LocalDeploy's memory estimate. Changes nothing."""
    name, prof, error = _pick(req.profile)
    if error:
        return {"success": False, "error": error}
    if cli.find_strata() is None:
        return {"success": False, "error": "Strata is not installed.", "estimate": runtime.estimate_profile(prof)}
    plan = downloads.plan_for(prof)
    return {"success": bool(plan.get("ok")), "profile": name, "plan": plan.get("plan"), "error": (plan.get("error") or {}).get("message"),
            "estimate": runtime.estimate_profile(prof)}


# ----------------------------------------------------------------------- jobs --

@router.post("/install")
def strata_install() -> Dict[str, Any]:
    if (busy := jobs.active("install")):
        return _job_response(busy)
    return _job_response(jobs.submit("install", "Install Strata", install_terminal))


@router.post("/download")
def strata_download(req: ProfileRequest) -> Dict[str, Any]:
    name, prof, error = _pick(req.profile)
    if error:
        return {"success": False, "error": error}
    if (busy := jobs.active("download", name)):
        return _job_response(busy)
    return _job_response(jobs.submit("download", f"Download {name}", lambda job: downloads.run_download(job, prof), profile=name))


class DeployRequest(BaseModel):
    profile: Optional[str] = None
    restart: bool = True
    force: bool = False
    sync_kilo: bool = True


@router.post("/deploy")
def strata_deploy(req: DeployRequest) -> Dict[str, Any]:
    name, prof, error = _pick(req.profile)
    if error:
        return {"success": False, "error": error}
    if (busy := jobs.active("deploy")):
        return {"success": False, "error": f"A deploy is already running ({busy.label}).", "job": busy.to_dict()}
    return _job_response(jobs.submit(
        "deploy", f"Deploy {name}",
        lambda job: runtime.deploy(job, name, prof, restart=req.restart, force=req.force, sync_kilo=req.sync_kilo), profile=name))


@router.post("/stop")
def strata_stop(req: ProfileRequest) -> Dict[str, Any]:
    _name, prof, _ = _pick(req.profile)
    return runtime.stop(None, prof)


class BenchRequest(BaseModel):
    profile: Optional[str] = None
    contexts: Optional[List[int]] = None
    max_tokens: int = 256
    repeats: int = 1
    needle: bool = True
    reasoning_effort: str = "none"


@router.post("/benchmark")
def strata_benchmark(req: BenchRequest) -> Dict[str, Any]:
    name, prof, error = _pick(req.profile)
    if error:
        return {"success": False, "error": error}
    if (busy := jobs.active("benchmark")):
        return {"success": False, "error": "A Strata benchmark is already running.", "job": busy.to_dict()}
    return _job_response(jobs.submit(
        "benchmark", f"Speed test {name}",
        lambda job: run_speed(job, name, prof, contexts=req.contexts, max_tokens=req.max_tokens, repeats=req.repeats,
                              needle=req.needle, reasoning_effort=req.reasoning_effort), profile=name))


@router.get("/jobs")
def list_jobs() -> Dict[str, Any]:
    return {"success": True, "jobs": [j.to_dict(tail=5) for j in jobs.all_jobs()]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, tail: int = 80) -> Dict[str, Any]:
    job = jobs.get(job_id)
    return {"success": True, "job": job.to_dict(tail=tail)} if job else {"success": False, "error": f"Unknown job '{job_id}'."}


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    ok = jobs.cancel(job_id)
    return {"success": ok, "message": "Cancel requested." if ok else "Job is not running."}


# ----------------------------------------------------------------------- kilo --

class KiloRequest(BaseModel):
    profiles: Optional[List[str]] = None
    set_default: bool = True


@router.get("/kilo")
def kilo_status() -> Dict[str, Any]:
    from ..hub import clients

    return {"success": True, **clients.kilo_status()}


@router.post("/kilo/sync")
def kilo_sync(req: KiloRequest) -> Dict[str, Any]:
    found = _profiles()
    names = req.profiles or [n for n, p in found.items() if p.get("enabled", True)]
    items = [(n, found[n]) for n in names if n in found]
    if not items:
        return {"success": False, "error": "No matching Strata profiles."}
    from ..hub import clients

    results = [clients.register_deployment(name, "kilo", set_default=req.set_default and i == 0) for i, (name, _p) in enumerate(items)]
    last = results[-1]
    return {"success": all(r.get("ok") for r in results), **last, "names": [r["name"] for r in results],
            "base_url": f"{clients.gateway_url()}/v1", "kilo_lists": last.get("verified")}


@router.post("/kilo/remove")
def kilo_remove() -> Dict[str, Any]:
    from ..hub import clients

    return {"success": True, **clients.unregister(list(_profiles()))}

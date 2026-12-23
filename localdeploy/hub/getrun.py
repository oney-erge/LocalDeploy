"""One click from a catalog entry to a model answering through a name.

``get_and_run`` downloads what is missing (through the download queue), creates the deployment, maps a name to
it, starts it, runs the quick check and, when asked, makes the name a client's default. It works the same for
an Ollama tag, a Hugging Face GGUF, a Strata catalog entry and a safetensors repository (vLLM or Afterimage).
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional

from . import config, downloads, library, paths, quickcheck, scheduler

NAME_FOR_USE_CASE = {"coding": "local/coder", "chat": "local/chat", "vision": "local/vision", "long": "local/long",
                     "fast": "local/fast", "embed": "local/embed", "rerank": "local/rerank", "decision": "local/router"}
KIND_FOR_USE_CASE = {"embed": "embed", "rerank": "rerank", "decision": "decision"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def _id_for(ref: str, engine: str, known: Dict[str, Dict[str, Any]]) -> str:
    """The deployment's id for a model: the one it has, or a new one. Two long file names can shorten to the same id,
    and the second model must not take over the first one's deployment."""
    wanted = slug(f"{engine}-{ref.split('/')[-1].replace('.gguf', '')}")
    for number in itertools.count(1):
        dep_id = wanted if number == 1 else f"{wanted[:44]}-{number}"
        if dep_id not in known or known[dep_id].get("model") == ref:
            return dep_id
    raise AssertionError("unreachable")


def _installed_ollama(tag: str) -> bool:
    from .engines.ollama import manifest_for_tag

    return manifest_for_tag(tag) is not None


def plan(ref: str, engine: str, use_case: str = "chat") -> Dict[str, Any]:
    """What get-and-run will do for a reference: the download (if any) and the deployment fields."""
    kind = KIND_FOR_USE_CASE.get(use_case, "chat")
    if ref.startswith("strata:"):
        from ..strata import catalog as strata_catalog

        entry = strata_catalog.find(entry_id=ref[len("strata:"):])
        if not entry:
            raise ValueError(f"No Strata catalog entry '{ref}'.")
        return {"download": None, "strata_entry": entry, "deployment": None}
    if ref.startswith("hf:"):
        repo = "/".join(ref[3:].split("/")[:2])
        path = "/".join(ref[3:].split("/")[2:])
        local = paths.models_dir() / repo / path
        download = None
        if not local.exists():
            from .browse import repo_files

            listing = repo_files(repo)
            quant = next((q for q in listing["quants"] if any(f["path"] == path for f in q["files"])), None)
            if not quant:
                raise ValueError(f"{path} is not a GGUF file in {repo}.")
            projector = listing["projectors"][0] if kind == "chat" and listing.get("projectors") else None
            download = {"kind": "hf", "ref": ref, "spec": {"repo": repo, "files": quant["files"], "projector": projector}}
        return {"download": download, "deployment": {"engine": "llamacpp", "model": ref, "kind": kind}}
    if engine in ("vllm", "afterimage"):
        return {"download": {"kind": "hf-repo", "ref": ref, "spec": {}},
                "deployment": {"engine": engine, "model": ref, "kind": kind}}
    tag = ref[len("ollama:"):] if ref.startswith("ollama:") else ref
    download = None if _installed_ollama(tag) else {"kind": "ollama", "ref": tag, "spec": {}}
    if engine == "llamacpp":
        return {"download": download, "deployment": {"engine": "llamacpp", "model": f"ollama:{tag}", "kind": kind}}
    return {"download": download, "deployment": {"engine": "ollama", "model": tag, "kind": kind}}


def _strata_profile_of(entry: Dict[str, Any]) -> Optional[str]:
    for name, profile in config.load_profiles().items():
        block = profile.get("strata") or {}
        if profile.get("backend") == "strata" and block.get("family") == entry.get("family") and block.get("model") == entry.get("model"):
            return name
    return None


def _strata_profile(entry: Dict[str, Any]) -> str:
    """The Strata profile for a catalog entry, created when missing."""
    from ..strata.profile import build_profile

    found = _strata_profile_of(entry)
    if found:
        return found
    name, profile = build_profile(entry, None)

    def mutate(_hub: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        cfg.setdefault("profiles", {})[name] = profile

    config.save_hub(mutate)
    return name


def ensure_engine(job: Any, dep_id: str) -> None:
    """A GGUF deployment needs llama.cpp: install the official build here rather than fail a new user's first run."""
    from ..utils import offline_mode
    from .engines import get as get_engine

    dep = config.deployments(include_disabled_profiles=True).get(dep_id) or {}
    if dep.get("engine") != "llamacpp":
        return
    llama = get_engine("llamacpp")
    if llama.detect().get("installed"):
        return
    if offline_mode():
        raise RuntimeError("llama.cpp is not installed, and OFFLINE=true blocks downloading it. Install it from Settings when online.")
    job.update(phase="engine", message="Installing llama.cpp, the official build for this machine")
    llama.install(job)


def fetch(job: Any, ref: str, download: Optional[Dict[str, Any]]) -> None:
    """Download what ``plan`` says is missing, through the download queue."""
    if download:
        job.update(phase="download", message=f"Downloading {ref}")
        item = downloads.enqueue(**download)
        job.log(f"queued download {item['id']}")
        downloads.wait(item["id"], job)


def default_context(use_case: str, run_ref: str) -> int:
    """The context the fit check and the recommendations assume for ``use_case``, at most the model's trained context.
    Without one llama.cpp takes the whole trained context (262K for Qwen3.5) and several times the memory shown."""
    from . import gguf, recommender

    wanted = int(recommender.CONTEXT.get(use_case, 16384))
    try:
        trained = int((gguf.read_cached(paths.models_dir() / run_ref[3:]) or {}).get("context_length") or 0) if run_ref.startswith("hf:") else 0
    except Exception:  # noqa: BLE001 - no header: the use case's context stands
        trained = 0
    return min(wanted, trained) if trained else wanted


def _fields(planned: Dict[str, Any], run_ref: str, use_case: str, existing: Dict[str, Any], context: Optional[int] = None,
            device: Optional[str] = None, info: Optional[Dict[str, Any]] = None, size: Optional[int] = None) -> Dict[str, Any]:
    """What a deployment for ``run_ref`` gets. ``info`` and ``size`` describe the file and place a decision model."""
    fields = {**planned, "model": run_ref, "title": run_ref, "ttl_minutes": 30}
    if context:
        fields["context"] = int(context)
    elif fields["engine"] == "llamacpp" and fields["kind"] == "chat" and not existing.get("context"):
        fields["context"] = default_context(use_case, run_ref)
    if fields["kind"] == "decision":
        from . import decisions

        chosen = decisions.choose_device(device, (info or {}).get("params_b"), size)
        if fields["engine"] in decisions.GPU_ONLY_ENGINES:
            chosen = "gpu"  # vLLM serves decision checkpoints on the GPU only
        fields["settings"] = {**(existing.get("settings") or {}), **decisions.deployment_settings(chosen)}
        # On the CPU it is asked on every request and holds about 1 GB of RAM: it stays loaded. On the GPU it keeps the
        # usual idle stop, so it does not hold GPU memory a language model could use.
        fields["ttl_minutes"] = 0 if chosen == "cpu" else 30
    return fields


def expected_deployment(ref: str, use_case: str, steps: Dict[str, Any], device: Optional[str] = None,
                        info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The deployment that ``steps`` (from ``plan``) will start, before anything is downloaded or saved. ``info``: the
    file's header."""
    known = config.deployments(include_disabled_profiles=True)
    if steps.get("strata_entry"):
        dep_id = _strata_profile_of(steps["strata_entry"]) or ""
        return known.get(dep_id) or {"id": ref, "engine": "strata", "kind": "chat", "model": steps["strata_entry"].get("title")}
    dep_id = _id_for(ref, steps["deployment"]["engine"], known)
    existing = known.get(dep_id) or {}
    return {**existing, **_fields(steps["deployment"], ref, use_case, existing, device=device, info=info), "id": dep_id}


def prepare(job: Any, ref: str, engine: str, use_case: str = "chat", context: Optional[int] = None,
            device: Optional[str] = None, quantize: Optional[str] = None, use_reserve: bool = False,
            reasoning: Optional[str] = None) -> Dict[str, Any]:
    """Download a model when it is not here, and set up a deployment for it, without starting it or giving it a name.
    Returns the deployment's id, and whether it is ``new``."""
    steps = plan(ref, engine, use_case)
    result: Dict[str, Any] = {"ref": ref, "engine": engine}
    if quantize and not (ref.startswith("hf:") and ref.endswith(".gguf")):
        raise ValueError("quantize applies to a Hugging Face GGUF file (hf:<repo>/<file>.gguf).")
    known = config.deployments(include_disabled_profiles=True)
    if steps.get("strata_entry"):
        from ..strata import catalog as strata_catalog

        entry = steps["strata_entry"]
        dep_id = _strata_profile(entry)
        state_files = strata_catalog.installed_state(entry.get("family"), entry.get("model"))
        if not state_files.get("complete"):
            job.update(phase="download", message=f"Downloading {entry.get('title')} through Strata")
            item = downloads.enqueue("strata", ref, {"profile": dep_id})
            downloads.wait(item["id"], job)
    else:
        fetch(job, ref, steps["download"])
        run_ref = ref
        if quantize:
            from . import decisions

            made = decisions.quantize(job, paths.models_dir() / ref[3:], quantize)
            run_ref = "hf:" + made.relative_to(paths.models_dir()).as_posix()
            result["quantized"] = run_ref
        dep_id = _id_for(run_ref, steps["deployment"]["engine"], known)
        existing = known.get(dep_id)
        info = size = None
        if run_ref.startswith("hf:") and steps["deployment"]["kind"] == "decision":
            from . import gguf

            try:
                info = gguf.read_cached(paths.models_dir() / run_ref[3:])
            except Exception:  # noqa: BLE001 - the size alone still decides
                info = None
            size = (paths.models_dir() / run_ref[3:]).stat().st_size
        fields = _fields(steps["deployment"], run_ref, use_case, existing or {}, context, device, info, size)
        if use_reserve:
            fields["use_reserve"] = True
        if reasoning and fields["engine"] == "llamacpp" and fields["kind"] == "chat":
            fields["settings"] = {**((existing or {}).get("settings") or {}), "reasoning": reasoning}
        if fields["kind"] == "decision":
            result["device"] = fields["settings"]["device"]
        if not existing or existing.get("source") == "hub":
            config.upsert_deployment(dep_id, {**(existing or {}), **fields} if existing else fields)
    library.forget()
    ensure_engine(job, dep_id)
    return {**result, "deployment": dep_id, "new": dep_id not in known}


def names_for(ref: str, use_case: str, name: Optional[str] = None, take_use_case_name: bool = False) -> List[str]:
    """The names a model gets: its own, and the use case's (local/coder) when that is free or asked for."""
    use_case_name = NAME_FOR_USE_CASE.get(use_case)
    takes_use_case = bool(use_case_name and (take_use_case_name or use_case_name not in config.names()))
    chosen: List[str] = []
    # A name of its own unless the use-case name is all that was asked for (pick-best).
    if name or not (take_use_case_name and takes_use_case):
        chosen.append(name or f"local/{slug(ref.split('/')[-1].replace('.gguf', ''))}")
    if takes_use_case and use_case_name not in chosen:
        chosen.append(str(use_case_name))
    return chosen


def get_and_run(job: Any, ref: str, engine: str, use_case: str = "chat", name: Optional[str] = None,
                context: Optional[int] = None, take_use_case_name: bool = False, client_default: Optional[str] = None,
                check: bool = True, device: Optional[str] = None, quantize: Optional[str] = None,
                use_reserve: bool = False, reasoning: Optional[str] = None) -> Dict[str, Any]:
    """``device`` (auto, cpu, gpu) places a decision model; ``quantize`` (for example Q4_K_M) makes that file once from
    a downloaded BF16/F16 GGUF and runs it. ``use_reserve`` (Start anyway) lets the model use LocalDeploy's RAM reserve;
    ``reasoning`` ("off") is a llama.cpp chat model's default for requests that do not ask to think."""
    result = prepare(job, ref, engine, use_case, context, device, quantize, use_reserve, reasoning)
    dep_id = result["deployment"]
    names = config.names()
    result["names"] = names_for(str(result.get("quantized") or ref), use_case, name, take_use_case_name)
    job.update(phase="start", message=f"Starting {dep_id}")
    if not scheduler.is_running(dep_id):
        try:
            scheduler.start(dep_id, job=job, reason="get and run")
        except scheduler.NoRoom as exc:
            if exc.use_reserve:
                job.update(metrics={"use_reserve": True})  # the UI offers Start anyway
            raise
    if check:
        job.update(phase="check", message="Quick check")
        result["quickcheck"] = quickcheck.run(dep_id, job=job)
    def assign_names(hub: Dict[str, Any], _cfg: Dict[str, Any]) -> None:
        current = hub.setdefault("names", {})
        for selected in result["names"]:
            if current.get(selected) != names.get(selected):
                raise RuntimeError(f"{selected} changed while the model was starting. Review the name and retry.")
        for selected in result["names"]:
            current[selected] = dep_id

    config.save_hub(assign_names)
    if client_default:
        from . import clients

        result["client"] = clients.configure(client_default, set_default=result["names"][-1])
    job.update(phase="ready", message=f"{result['names'][-1]} is ready", percent=100.0)
    return result


def pick_best(job: Any, use_case: str, prefer: str = "balanced", client_default: Optional[str] = None) -> Dict[str, Any]:
    from .recommender import recommend

    picks = recommend(use_case, prefer=prefer)["picks"]
    if not picks:
        raise RuntimeError(f"No model for '{use_case}' fits this machine.")
    best = next((pick for pick in picks if pick["fits_now"]), None)
    if best is None:  # say it before downloading gigabytes that could not start
        raise RuntimeError(f"{picks[0]['model']['name']} is the best model for '{use_case}' on this machine, but it "
                           f"{picks[0]['freeing']['message']}. Close what you can and try again.")
    job.log(f"best pick: {best['variant']['ref']} on {best['engine']}: {best['reason']}")
    result = get_and_run(job, best["variant"]["ref"], best["engine"], use_case, context=best["context"],
                         take_use_case_name=True, client_default=client_default)
    result["pick"] = best
    return result

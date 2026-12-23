"""A deployment written down, to set it up the same way on another computer.

A manifest has the model's reference and the digest of its file, the engine with its version, the deployment's settings,
and what was measured where it was written. ``check`` says what is different on this computer without changing anything;
``recreate`` downloads what is missing, applies the settings, starts the deployment and asks it a question."""
from __future__ import annotations

import itertools
import platform
import re
from typing import Any, Dict, List, Optional

from .. import __version__
from . import config, download, estimator, getrun, measurement, paths, quickcheck, recommender, scheduler
from .engines import EngineError, get as get_engine

VERSION = 2
# Not written down: what belongs to one computer (its port, a path) or to one person (titles, notes).
_SETTINGS = tuple(key for key in config.DEPLOYMENT_KEYS if key not in ("engine", "model", "kind", "port", "pin", "title", "notes", "served_name"))
_CONTEXTS = (131072, 65536, 32768, 16384, 8192, 4096)


def _digest(engine: str, ref: str) -> Optional[str]:
    """The SHA-256 of the file a model runs from; None when it is not on this computer."""
    if ref.startswith("hf:"):
        path = paths.models_dir() / ref[3:]
        return download.sha256_file(path) if path.is_file() else None
    if engine in ("ollama", "llamacpp"):
        from .engines.ollama import weights

        return (weights(ref.removeprefix("ollama:")) or "").removeprefix("sha256-") or None
    return None


def _here_only(key: str, value: Any) -> bool:
    """A program or a file of one computer. It is left out when a manifest is read too: whoever wrote it must not choose
    what this computer runs."""
    return key in ("binary", "base_url") or (isinstance(value, str) and bool(re.search(r"[\\/]", value)) and not value.startswith(("hf:", "ollama:")))


def _portable(dep: Dict[str, Any]) -> Dict[str, Any]:
    kept = {key: dep[key] for key in _SETTINGS if dep.get(key) not in (None, {}, [])}
    if "settings" in kept:
        kept["settings"] = {key: value for key, value in kept["settings"].items() if not _here_only(key, value)}
    return {key: value for key, value in kept.items() if value not in ({}, [])}


def _computer() -> Dict[str, Any]:
    machine = recommender.hardware()
    return {"gpu": machine.get("gpu"), "vram_mb": machine.get("vram_mb"), "ram_mb": machine.get("ram_mb"), "system": platform.system()}


def export(dep_id: str) -> Dict[str, Any]:
    dep = config.get_deployment(dep_id)
    engine, ref = get_engine(dep["engine"]), str(dep.get("model") or "")
    if dep["engine"] in ("external", "strata"):
        raise EngineError(f"{engine.title} sets up its own models, so there is nothing here to write down for {dep_id}.")
    if ref.lower().endswith(".gguf") and not ref.startswith("hf:"):
        raise EngineError(f"{dep_id} runs a file from a folder of yours, which another computer cannot download.")
    info = engine.model_info(dep) or {}
    measured = measurement.lookup(dep) or {}
    return {
        "schema_version": VERSION, "created_with": f"LocalDeploy {__version__}",
        "model": {"ref": ref, "kind": dep.get("kind", "chat"), "sha256": _digest(dep["engine"], ref),
                  **{key: info.get(key) for key in ("arch", "params_b", "quant")}},
        "engine": {"name": dep["engine"], "version": engine.detect().get("version")},
        "deployment": _portable(dep),
        "names": sorted(name for name, target in config.names().items() if target == dep_id),
        "computer": _computer(),
        "measured": {key: value for key, value in (("vram_mb", measured.get("vram_mb")), ("ram_mb", measured.get("ram_mb")),
                                                   ("tokens_per_second", recommender.measured_here(dep))) if value},
    }


def _read(manifest: Any) -> Dict[str, Any]:
    """A manifest in the current form. Version 1 described Ollama models only, and its digest was of Ollama's list of
    files, not of the model file."""
    model = manifest.get("model") if isinstance(manifest, dict) else None
    if not isinstance(model, dict) or not (model.get("ref") or model.get("name")):
        raise ValueError("This is not a deployment manifest: it does not name a model.")
    if "ref" in model:
        if int(manifest.get("schema_version") or 0) > VERSION:
            raise ValueError("This manifest was written by a newer LocalDeploy. Update this one first.")
        return {**manifest, "deployment": _portable(manifest.get("deployment") or {}), "engine": manifest.get("engine") or {}, "computer": manifest.get("computer") or {}}
    old, hardware = manifest.get("deployment") or {}, manifest.get("hardware") or {}
    return {"model": {"ref": str(model["name"]), "kind": "chat"}, "names": [],
            "engine": {"name": "ollama", "version": (manifest.get("runtime") or {}).get("version")},
            "deployment": {"context": old["context_length"]} if old.get("context_length") else {}, "computer": {"gpu": hardware.get("gpu")}}


def _row(symbol: str, text: str) -> Dict[str, str]:
    return {"symbol": symbol, "text": text}


def _engine_row(wanted: Dict[str, Any]) -> Dict[str, str]:
    engine = get_engine(str(wanted.get("name")))
    found = engine.detect()
    if found.get("installed") is False:
        return _row("info", f"{engine.title} is not installed here. It is installed first.") if engine.name == "llamacpp" else \
            _row("bad", f"{engine.title} is not installed here. Install it first.")
    version, here = wanted.get("version"), found.get("version")
    if version and here and version != here:
        return _row("info", f"{engine.title} is {here} here and was {version} there.")
    return _row("ok", f"{engine.title} is installed.")


def _plan(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return getrun.plan(manifest["model"]["ref"], manifest["engine"]["name"], manifest["model"].get("kind") or "chat")


def _model_row(manifest: Dict[str, Any]) -> Dict[str, str]:
    model, wanted = manifest["model"], (manifest["model"].get("sha256") or "").lower()
    try:
        fetch = _plan(manifest)["download"]
    except Exception as exc:  # noqa: BLE001 - it is not where it came from, or this computer is offline
        return _row("bad", f"{model['ref']} is not here and cannot be downloaded: {exc}")
    if not fetch or get_engine(manifest["engine"]["name"]).model_present({"engine": manifest["engine"]["name"], "model": model["ref"]}):
        here = _digest(manifest["engine"]["name"], model["ref"]) if wanted else None
        if here and here != wanted:
            return _row("warn", f"{model['ref']} is here, but it is another version of the file, so answers can differ.")
        return _row("ok", f"{model['ref']} is here{': the same file' if here else ''}.")
    files = (fetch.get("spec") or {}).get("files") or []
    size = sum(int(file.get("size") or 0) for file in files)
    if wanted and len(files) == 1 and files[0].get("sha256") and files[0]["sha256"].lower() != wanted:
        return _row("warn", f"{model['ref']} has changed at its source since then, so answers can differ.")
    return _row("info", f"{model['ref']} is not here yet: it is downloaded first{f' ({size / 1e9:.1f} GB)' if size else ''}.")


def _memory_rows(manifest: Dict[str, Any]) -> List[Dict[str, str]]:
    model, engine, settings = manifest["model"], manifest["engine"]["name"], manifest["deployment"]
    try:
        info = recommender.header_for(model["ref"])
    except Exception:  # noqa: BLE001 - offline, or a source without a header
        info = None
    if not info:
        return [_row("info", "How much memory it takes is not known before its first start.")]
    context = settings.get("context") or getrun.default_context("chat", model["ref"])

    def verdict(tokens: int) -> Dict[str, Any]:
        return estimator.estimate_remote(info, tokens, settings.get("kv"), engine=engine, kind=model.get("kind") or "chat", settings=settings.get("settings"))

    placed = verdict(int(context))
    needs = f"{placed['vram_mb'] / 1024:.1f} GB of GPU memory and {placed['ram_mb'] / 1024:.1f} GB of RAM with {int(context):,} tokens of context"
    if placed["verdict"] != "wont_fit":
        return [_row("ok", f"It fits: about {needs}.") if placed["verdict"] == "fits" else _row("info", f"It runs partly or fully on the CPU here: about {needs}.")]
    smaller = next((tokens for tokens in _CONTEXTS if tokens < int(context) and verdict(tokens)["verdict"] != "wont_fit"), None)
    return [_row("bad", f"It does not fit this computer: about {needs}."),
            *([_row("info", f"It would fit with a context of {smaller:,} tokens: change \"context\" in the manifest.")] if smaller else [])]


def check(manifest: Any) -> Dict[str, Any]:
    """What is the same and what is different here. Nothing is changed."""
    manifest = _read(manifest)
    rows = [_engine_row(manifest["engine"]), _model_row(manifest), *_memory_rows(manifest)]
    there, here = manifest["computer"].get("gpu"), _computer()["gpu"]
    if there and there != here:
        rows.append(_row("info", f"It was written on a computer with {there}; this one has {here or 'no GPU'}, so its speed differs."))
    options = (manifest["deployment"].get("settings") or {}).get("extra_args")
    if options:
        rows.append(_row("warn", f"It starts {get_engine(manifest['engine']['name']).title} with options of its own: "
                                 f"{' '.join(map(str, options))}. Recreate it only if you trust who wrote it."))
    taken = [name for name in manifest.get("names") or [] if name in config.names()]
    if taken:
        rows.append(_row("info", f"{', '.join(taken)} already means another model here and stays that way."))
    return {"diffs": rows, "can_recreate": not any(row["symbol"] == "bad" for row in rows)}


def _free_id(manifest: Dict[str, Any], wanted: Dict[str, Any]) -> str:
    """The id for the deployment: a new one, unless one with these very settings is here already."""
    known = config.deployments(include_disabled_profiles=True)
    base = getrun.slug(f"{wanted['engine']}-{wanted['model'].split('/')[-1].replace('.gguf', '')}")
    for number in itertools.count(1):
        dep_id = base if number == 1 else f"{base[:44]}-{number}"
        now = known.get(dep_id)
        if now is None or (now.get("model") == wanted["model"] and _portable(now) == manifest["deployment"]):
            return dep_id
    raise AssertionError("unreachable")


def recreate(job: Any, manifest: Any) -> Dict[str, Any]:
    report = check(manifest)
    if not report["can_recreate"]:
        raise RuntimeError(" ".join(row["text"] for row in report["diffs"] if row["symbol"] == "bad"))
    manifest = _read(manifest)
    if manifest["computer"].get("gpu") != _computer()["gpu"]:
        manifest["deployment"].pop("tuned", None)  # the fastest settings on one GPU are not those of another
    model, engine = manifest["model"], manifest["engine"]["name"]
    getrun.fetch(job, model["ref"], _plan(manifest)["download"])
    wanted = {"engine": engine, "model": model["ref"], "kind": model.get("kind") or "chat", **manifest["deployment"]}
    dep_id = _free_id(manifest, wanted)
    config.upsert_deployment(dep_id, {**wanted, "title": model["ref"]})
    getrun.ensure_engine(job, dep_id)
    job.update(phase="start", message=f"Starting {dep_id}")
    if not scheduler.is_running(dep_id):
        scheduler.start(dep_id, job=job, reason="recreated from a manifest")
    job.update(phase="check", message="Quick check")
    result = {"deployment": dep_id, "names": [name for name in manifest.get("names") or [] if name not in config.names()] or [f"local/{dep_id}"],
              "quickcheck": quickcheck.run(dep_id, job=job)}
    for name in result["names"]:
        config.set_name(name, dep_id)
    job.update(phase="ready", message=f"{result['names'][0]} is ready", percent=100.0)
    return result

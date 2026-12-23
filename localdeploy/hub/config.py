"""Hub configuration, kept in config.json next to the profiles:

    "hub": {
      "budget":      {"vram_reserve_mb": 1536, "ram_reserve_mb": 6144},  # RAM default: 6 GB, at most a quarter of RAM
      "ports":       {"start": 8100, "end": 8199},
      "model_dirs":  ["~/models"],
      "engines":     {"afterimage": {...}, "vllm": {...}},
      "ollama":      {"OLLAMA_MAX_LOADED_MODELS": "3", ...},
      "deployments": {"<id>": {"engine": "llamacpp", "model": "...", "kind": "chat", "context": 32768, ...}},
      "names":       {"local/coder": "<deployment id>"},
      "names_before": {"local/coder": "<the deployment it had before>"},  # what going back returns to
      "groups":      {"coding": {"members": ["<id>", ...], "mode": "shared" | "exclusive"}}
    }

Every enabled profile also appears as a deployment (``source: "profile"``) so the hub sees what the
older parts of LocalDeploy run. Profiles that run the same model files on the same engine are
reported as duplicates of one deployment.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils import read_shared
from .engines.base import EngineError

DEFAULTS: Dict[str, Any] = {
    "budget": {"vram_reserve_mb": 1536},  # ram_reserve_mb defaults to min(6 GB, a quarter of RAM): estimator.budget
    "ports": {"start": 8100, "end": 8199},
    "model_dirs": ["~/models"],
    "engines": {},
    "ollama": {},
    "deployments": {},
    "names": {},
    "names_before": {},
    "groups": {},
    "routers": {},
    "agents": {},  # what agents may change: approvals.py
}
_WRITE_LOCK = threading.Lock()
KEEP_CONFIG_BACKUPS = 30
DEPLOYMENT_KEYS = ("engine", "model", "kind", "context", "kv", "settings", "tuned", "ttl_minutes", "pin", "exclusive",
                   "title", "served_name", "request_defaults", "port", "notes", "restart", "use_reserve",
                   "max_prompt_chars", "max_output_tokens", "max_images", "timeout_seconds", "show_schema", "supports_vision")


def config_path() -> Path:
    from api_server import get_config_path

    return get_config_path()


def load_full() -> Dict[str, Any]:
    from api_server import load_config

    return load_config()


def load_profiles() -> Dict[str, Dict[str, Any]]:
    profiles = load_full().get("profiles") or {}
    return {name: dict(p, name=p.get("name") or name) for name, p in profiles.items()}


def hub_section(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw = (config if config is not None else load_full()).get("hub") or {}
    out = copy.deepcopy(DEFAULTS)
    for key, value in raw.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    return out


def engine_settings(engine: str) -> Dict[str, Any]:
    return dict((hub_section().get("engines") or {}).get(engine) or {})


def save_hub(mutate, reason: str = "hub change") -> Dict[str, Any]:
    """Apply ``mutate(hub_dict)`` to config.json's hub section atomically, keeping a backup of the old file."""
    from ..control._config import refuse_example, write_config_atomic

    path = config_path()
    refusal = refuse_example(path)
    if refusal:
        raise EngineError(refusal)
    with _WRITE_LOCK:
        config = json.loads(read_shared(path)) if path.exists() else {"profiles": {}}
        hub = config.setdefault("hub", {})
        before = _targets(hub)
        mutate(hub, config)
        _remember_names(hub, before)
        backups = path.parent / "logs" / "backups"
        backups.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.copy2(path, backups / f"config.{time.strftime('%Y%m%d-%H%M%S')}.json")
            for old in sorted(backups.glob("config.*.json"))[:-KEEP_CONFIG_BACKUPS]:
                old.unlink(missing_ok=True)
        error = write_config_atomic(config, path)
        if error:
            raise EngineError(error)
    return hub_section(config)


# --- deployments ------------------------------------------------------------------------------------

def _profile_deployment(name: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    backend = str(profile.get("backend") or "ollama").lower()
    dep: Dict[str, Any] = {
        "id": name, "engine": backend, "kind": "chat", "source": "profile", "profile_name": name,
        "title": profile.get("description") or name, "context": _profile_context(profile, backend),
        "enabled": bool(profile.get("enabled", False)),
    }
    if backend == "strata":
        dep.update({"model": name, "profile": profile, "exclusive": True, "ttl_minutes": 0})
    elif backend == "llamacpp" and profile.get("managed"):
        # LocalDeploy starts, switches and stops this profile's llama-server (see backends/llamacpp_managed.py).
        dep.update({"model": profile.get("model_id"), "settings": llamacpp_profile_settings(profile)})
        if profile.get("idle_stop_seconds"):
            dep["ttl_minutes"] = max(1, -(-int(profile["idle_stop_seconds"]) // 60))
        else:
            dep["ttl_minutes"] = 0  # a managed profile stays loaded until it is stopped, switched or evicted for room
        if profile.get("port"):
            dep["port"] = int(profile["port"])
    elif backend in _EXTERNAL_BACKENDS or _another_ollama(profile, backend):
        # A server someone else runs (a llama-server started by hand, LM Studio, vLLM, Docker Model Runner, ...):
        # reached at the profile's URL, never started or stopped by LocalDeploy.
        dep.update({"engine": "external", "model": profile.get("model_id"),
                    "settings": {"base_url": _profile_base_url(profile, backend) + "/v1"}})
    else:
        dep["model"] = profile.get("model_id")
    if backend != "strata":  # Strata's profile travels whole, and Strata reads its own fields
        dep.update(_profile_request_fields(profile, backend))
    return dep


def _profile_context(profile: Dict[str, Any], backend: str) -> Optional[int]:
    limits = [profile.get("context_limit") or profile.get("num_ctx"), profile.get("safe_context_limit") if backend == "ollama" else None]
    return min((int(limit) for limit in limits if limit), default=None)


def _another_ollama(profile: Dict[str, Any], backend: str) -> bool:
    """LocalDeploy manages one Ollama, the one at OLLAMA_BASE_URL. A profile can name a second one at an address of its own."""
    own = os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
    return backend == "ollama" and bool(profile.get("base_url")) and _port_of(_profile_base_url(profile, backend)) != _port_of(own)


def _profile_request_fields(profile: Dict[str, Any], backend: str) -> Dict[str, Any]:
    """What a profile says about requests rather than about the model: its limits, and what is sent when a client is silent."""
    fields = {k: profile[k] for k in ("max_prompt_chars", "max_output_tokens", "max_images", "timeout_seconds", "show_schema", "supports_vision")
              if profile.get(k) is not None}
    defaults = {k: profile[k] for k in ("temperature", "top_p", "repeat_penalty") if profile.get(k) is not None}
    if backend in ("llamacpp", "ollama") and isinstance(profile.get("think"), bool):
        defaults["chat_template_kwargs"] = {"enable_thinking": profile["think"]}
    return {**fields, "request_defaults": defaults}


_EXTERNAL_BACKENDS = {"llamacpp", "lmstudio", "vllm", "docker", "openai"}
_PROFILE_BACKENDS = {"ollama", "strata", *_EXTERNAL_BACKENDS}


def _profile_base_url(profile: Dict[str, Any], backend: str) -> str:
    from ..utils import BackendCallError, get_backend_base_url

    try:
        return get_backend_base_url(profile, backend)
    except BackendCallError:
        return ""  # a non-local URL: the external engine refuses it with a clear message


def llamacpp_profile_settings(profile: Dict[str, Any]) -> Dict[str, Any]:
    """A managed llama.cpp profile's fields as llama.cpp engine settings. Only what the profile sets is passed, so
    llama.cpp's own --fit places the layers when gpu_layers is left unset."""
    # llama.cpp's own defaults where the profile is silent: f16 KV cache, flash attention on where it is supported.
    settings: Dict[str, Any] = {"kv": "f16", "flash_attn": "auto"}
    if profile.get("flash_attention") is not None:
        settings["flash_attn"] = "on" if profile["flash_attention"] else "off"
    k, v = profile.get("kv_cache_type_k"), profile.get("kv_cache_type_v")
    extra = [str(item) for item in (profile.get("server_args") or []) if str(item) != ""]
    if k and (v in (None, k)):
        settings["kv"] = str(k)
    elif k or v:
        settings["kv"] = "f16"  # no shared flag; the two types go through as their own flags
        extra = [*(["-ctk", str(k)] if k else []), *(["-ctv", str(v)] if v else []), *extra]
    layers = profile.get("gpu_layers")
    if str(layers).lower() == "all":
        settings["gpu_layers"] = 99
    elif layers not in (None, ""):
        settings["gpu_layers"] = int(layers)
    if profile.get("batch_size"):
        settings["batch"] = int(profile["batch_size"])
    if profile.get("ubatch_size"):
        settings["ubatch"] = int(profile["ubatch_size"])
    if profile.get("threads"):
        extra = ["-t", str(int(profile["threads"])), *extra]
    if profile.get("mmap") is False:
        extra.append("--no-mmap")
    if profile.get("mlock") is True:
        extra.append("--mlock")
    if extra:
        settings["extra_args"] = extra
    if str(profile.get("server_path") or "").strip():
        settings["binary"] = str(profile["server_path"]).strip()
    if not profile.get("supports_vision") or "--mmproj" in extra:
        settings["no_mmproj"] = True  # a vision projector next to the model file is used only when the profile asks
    return settings


def _port_of(url: Optional[str]) -> Optional[int]:
    try:
        return int(str(url).rstrip("/").rsplit(":", 1)[-1])
    except (TypeError, ValueError):
        return None


def model_identity(dep: Dict[str, Any]) -> Tuple[str, str]:
    """(engine, what is actually loaded). Two Ollama tags with one blob are one model."""
    engine = dep.get("engine", "")
    model = str(dep.get("model") or "")
    if engine == "ollama":
        from .engines.ollama import ollama_blobs

        blob = ollama_blobs(model).get("model")
        if blob:
            return engine, blob.name
    return engine, model


def deployments(include_disabled_profiles: bool = False) -> Dict[str, Dict[str, Any]]:
    """All deployments: the hub's own plus one per profile. Duplicates of one model are listed in ``duplicates``."""
    config = load_full()
    hub = hub_section(config)
    out: Dict[str, Dict[str, Any]] = {}
    for dep_id, raw in (hub.get("deployments") or {}).items():
        dep = {k: v for k, v in raw.items() if k in DEPLOYMENT_KEYS or k == "enabled"}
        dep.update({"id": dep_id, "source": "hub"})
        dep.setdefault("kind", "chat")
        dep.setdefault("enabled", True)
        out[dep_id] = dep
    for name, profile in (config.get("profiles") or {}).items():
        if name in out or not (profile.get("enabled", False) or include_disabled_profiles):
            continue
        if str(profile.get("backend") or "").lower() not in _PROFILE_BACKENDS:
            continue  # decision models and other in-process backends are served by their own routes
        out[name] = _profile_deployment(name, dict(profile, name=profile.get("name") or name))
    seen: Dict[Tuple[str, str], str] = {}
    for dep_id, dep in out.items():
        if not dep.get("enabled", True):
            continue
        key = model_identity(dep)
        if key[1] and key in seen:
            out[seen[key]].setdefault("duplicates", []).append(dep_id)
            dep["duplicate_of"] = seen[key]
        else:
            seen[key] = dep_id
    return out


OLLAMA_MODEL = "ollama:"  # what the id of a model starts with that is in Ollama and that nobody set up


def _ollama_model(dep_id: str) -> Dict[str, Any]:
    """A model of Ollama's under its tag. It runs with the settings of the default profile when that is an Ollama model too."""
    settings = load_full()
    default = (settings.get("profiles") or {}).get(os.getenv("DEFAULT_MODEL_PROFILE") or settings.get("default_profile")) or {}
    inherited = {} if str(default.get("backend") or "ollama").lower() != "ollama" else {
        k: v for k, v in default.items() if k not in ("description", "supports_vision", "base_url")}
    tag = dep_id[len(OLLAMA_MODEL):]
    return {**_profile_deployment(dep_id, {**inherited, "backend": "ollama", "model_id": tag, "enabled": True}),
            "source": "installed", "title": tag, "profile_name": None}


def get_deployment(dep_id: str) -> Dict[str, Any]:
    deps = deployments(include_disabled_profiles=True)
    if dep_id in deps:
        return deps[dep_id]
    if dep_id.startswith(OLLAMA_MODEL):
        return _ollama_model(dep_id)
    raise EngineError(f"Unknown deployment '{dep_id}'.")


def _targets(hub: Dict[str, Any]) -> Dict[str, str]:
    return {k: (v.get("deployment") if isinstance(v, dict) else v) for k, v in (hub.get("names") or {}).items()}


def _remember_names(hub: Dict[str, Any], before: Dict[str, str]) -> None:
    """Keeps, for each name that was pointed at another deployment, the one it had. Called for every write, so going
    back works whichever part of LocalDeploy changed the name."""
    now = _targets(hub)
    kept = {name: old for name, old in (hub.get("names_before") or {}).items() if name in now}
    kept.update({name: old for name, old in before.items() if name in now and now[name] != old})
    if kept or "names_before" in hub:
        hub["names_before"] = kept


def names() -> Dict[str, str]:
    return _targets(hub_section())


def default_chat() -> Optional[str]:
    """The deployment that answers a request without a model when no default profile does: local/chat, the name Get & run
    gives a first model, else the first name that chats."""
    known = deployments()
    chats = {name: dep_id for name, dep_id in names().items()
             if dep_id.startswith(OLLAMA_MODEL) or (known.get(dep_id) or {}).get("kind", "") == "chat"}
    return chats.get("local/chat") or next(iter(chats.values()), None)


def names_before(known: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, str]:
    """For each name that can go back: the deployment it had before, when that still exists (``known``: all of them)."""
    known, now = known if known is not None else deployments(include_disabled_profiles=True), names()
    return {name: old for name, old in (hub_section().get("names_before") or {}).items() if old in known and now.get(name) != old}


def restore_name(name: str) -> str:
    """Point a name back at the deployment it had before; doing it twice returns to the newer one."""
    old = names_before().get(name)
    if not old:
        raise EngineError(f"There is nothing to go back to for '{name}'.")
    set_name(name, old)
    return old


def resolve(name: Optional[str]) -> Optional[str]:
    """The deployment a client-facing name (or a hub deployment id) refers to; None when the hub does not own it.

    Profile names are left to the existing routes, so older clients behave exactly as before.
    """
    if not name:
        return None
    mapping = names()
    if name in mapping:
        return mapping[name]
    hub_deps = hub_section().get("deployments") or {}
    return name if name in hub_deps else None


def groups() -> Dict[str, Dict[str, Any]]:
    return dict(hub_section().get("groups") or {})


def upsert_deployment(dep_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    from .engines import get as get_engine

    engine = get_engine(str(fields.get("engine")))
    kind = fields.get("kind", "chat")
    if kind not in engine.kinds:
        raise EngineError(f"{engine.title} cannot serve '{kind}' models (it serves: {', '.join(engine.kinds)}).")
    if not fields.get("model"):
        raise EngineError("A deployment needs a model.")
    clean = {k: v for k, v in fields.items() if k in DEPLOYMENT_KEYS or k == "enabled"}

    def mutate(hub: Dict[str, Any], _config: Dict[str, Any]) -> None:
        hub.setdefault("deployments", {})[dep_id] = clean

    save_hub(mutate)
    return get_deployment(dep_id)


def delete_deployment(dep_id: str) -> None:
    def mutate(hub: Dict[str, Any], _config: Dict[str, Any]) -> None:
        (hub.get("deployments") or {}).pop(dep_id, None)
        for name, target in list((hub.get("names") or {}).items()):
            if (target.get("deployment") if isinstance(target, dict) else target) == dep_id:
                hub["names"].pop(name)
        for group in (hub.get("groups") or {}).values():
            group["members"] = [m for m in group.get("members") or [] if m != dep_id]

    save_hub(mutate)


def set_name(name: str, dep_id: Optional[str]) -> None:
    if dep_id:
        get_deployment(dep_id)

    def mutate(hub: Dict[str, Any], _config: Dict[str, Any]) -> None:
        mapping = hub.setdefault("names", {})
        if dep_id:
            mapping[name] = dep_id
        else:
            mapping.pop(name, None)

    save_hub(mutate)


def set_group(name: str, members: Optional[List[str]], mode: str = "shared") -> None:
    if mode not in ("shared", "exclusive"):
        raise EngineError("Group mode must be 'shared' or 'exclusive'.")
    for member in members or []:
        get_deployment(member)

    def mutate(hub: Dict[str, Any], _config: Dict[str, Any]) -> None:
        mapping = hub.setdefault("groups", {})
        if members is None:
            mapping.pop(name, None)
        else:
            mapping[name] = {"members": list(members), "mode": mode}

    save_hub(mutate)


def model_dirs() -> List[Path]:
    from . import paths

    dirs = [paths.models_dir()]
    for raw in hub_section().get("model_dirs") or []:
        path = Path(str(raw)).expanduser()
        if path not in dirs:
            dirs.append(path)
    return dirs

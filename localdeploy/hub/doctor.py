"""Finds configuration problems and offers a fix for each one that can be fixed safely.

Every check is a function returning issues: {id, severity, title, detail, fix?}. Fixes edit
config.json / .env (with backups) or start a job; nothing is changed until a fix is applied.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .. import retired
from ..utils import app_home, env_int
from . import config, ollama_settings, paths, system
from .engines import get as get_engine

Issue = Dict[str, Any]


def _installed_ollama() -> set:
    from .engines.ollama import read_manifests

    return set(read_manifests())


def _model_present(profile: Dict[str, Any], ollama_tags: set) -> bool:
    backend = str(profile.get("backend") or "ollama")
    model = str(profile.get("model_id") or "")
    if backend == "ollama":
        return (model if ":" in model else f"{model}:latest") in ollama_tags
    if backend == "llamacpp":
        return Path(model).expanduser().exists()
    return True  # Strata checks its own files at deploy time


def _effective_default() -> Optional[str]:
    import os

    return os.getenv("DEFAULT_MODEL_PROFILE") or config.load_full().get("default_profile")


def check_default_profile() -> List[Issue]:
    name = _effective_default()
    if not name:
        # A fresh install has no default and nothing to make one of: the welcome card gets the first model.
        best = _best_default()
        if not best:
            return []
        return [{"id": "default-profile", "severity": "warning", "title": "No default profile is set",
                 "detail": "Requests without a profile (and the UI's default) fail until one is set.",
                 "fix": {"id": "default-profile", "label": f"Use {best}"}}]
    profiles = config.load_profiles()
    profile = profiles.get(str(name))
    if profile and profile.get("enabled") and _model_present(profile, _installed_ollama()):
        return []
    why = "does not exist" if not profile else "is disabled" if not profile.get("enabled") else f"uses {profile.get('model_id')}, which is not installed"
    return [{"id": "default-profile", "severity": "error", "title": f"The default profile '{name}' {why}",
             "detail": "Requests without a profile (and the UI's default) fail until it points at an installed model.",
             "fix": {"id": "default-profile", "label": f"Use {_best_default() or 'an installed model'}"}}]


def _best_default() -> Optional[str]:
    tags = _installed_ollama()
    candidates = []
    for name, profile in config.load_profiles().items():
        if profile.get("enabled") and str(profile.get("backend") or "ollama") == "ollama" and _model_present(profile, tags):
            info = get_engine("ollama").model_info({"model": profile.get("model_id")}) or {}
            vision_specialist = "vl" in str(info.get("arch") or "").lower()
            candidates.append((vision_specialist, info.get("params_b") or 999, name))
    general = [c for c in candidates if c[1] >= 7] or candidates
    return min(general)[2] if general else None


def check_missing_models() -> List[Issue]:
    tags = _installed_ollama()
    missing = [n for n, p in config.load_profiles().items() if p.get("enabled") and not _model_present(p, tags)]
    if not missing:
        return []
    return [{"id": "missing-models", "severity": "warning", "title": f"{len(missing)} enabled profile(s) point at models that are not installed",
             "detail": ", ".join(missing), "fix": {"id": "disable-missing", "label": "Disable them (pull the model later to re-enable)"}}]


def check_opencode_project() -> List[Issue]:
    path = app_home() / "opencode.json"
    if not path.is_file() or not config.names():
        return []  # before the first name exists there is nothing to point it at
    from .clients import kilo_binary

    if not (kilo_binary() or shutil.which("opencode")):
        return []  # only Kilo and OpenCode read this file
    data = json.loads(path.read_text(encoding="utf-8"))
    model = str(data.get("model") or "")
    provider, _, name = model.partition("/")
    ok = True
    if provider == "ollama":
        ok = (name if ":" in name else f"{name}:latest") in _installed_ollama()
    elif provider == "localdeploy":
        ok = name in config.names()
    if ok:
        return []
    return [{"id": "opencode-default", "severity": "warning", "title": f"The LocalDeploy folder's opencode.json defaults to {model}, which is not installed",
             "detail": "Kilo and OpenCode opened on this folder start with a missing model.",
             "fix": {"id": "opencode-default", "label": "Point it at local/coder (or an installed model)"}}]


def check_ports() -> List[Issue]:
    claims: Dict[int, List[str]] = {}
    for name, profile in config.load_profiles().items():
        backend = str(profile.get("backend") or "ollama")
        if backend not in ("llamacpp", "strata"):
            continue
        port = config._port_of(profile.get("base_url"))  # noqa: SLF001
        if port:
            claims.setdefault(port, [])
            if backend not in claims[port]:
                claims[port].append(backend)
    import os

    env_port = config._port_of(os.getenv("LLAMACPP_BASE_URL"))  # noqa: SLF001
    if env_port and "llamacpp" not in claims.get(env_port, []):
        claims.setdefault(env_port, []).append("llamacpp")
    clashes = {p: b for p, b in claims.items() if len(b) > 1}
    if not clashes:
        return []
    text = "; ".join(f"port {p}: {', '.join(b)}" for p, b in clashes.items())
    return [{"id": "port-clash", "severity": "warning", "title": "Two engines are set to the same port",
             "detail": f"{text}. Whichever starts second fails, or requests reach the wrong engine.",
             "fix": {"id": "port-clash", "label": "Move the llama.cpp profiles to a free port"}}]


def check_ollama_settings() -> List[Issue]:
    if not get_engine("ollama").detect().get("installed"):
        return []
    status = ollama_settings.status()
    if not status["differs"]:
        return []
    lines = [f"{k}: {v['current'] or 'unset'} → {v['desired']}" for k, v in status["differs"].items()]
    severity = "warning" if "OLLAMA_MAX_LOADED_MODELS" in status["differs"] else "info"
    return [{"id": "ollama-settings", "severity": severity, "title": "Ollama's settings differ from LocalDeploy's recommendation",
             "detail": "; ".join(lines) + ". With one loaded model at most, Ollama cannot run models side by side.",
             "fix": {"id": "ollama-settings", "label": "Apply and restart Ollama"}}]


def check_duplicates() -> List[Issue]:
    deps = config.deployments()
    groups = {d: dep["duplicates"] for d, dep in deps.items() if dep.get("duplicates") and dep.get("source") == "profile"}
    if not groups:
        return []
    text = "; ".join(f"{k} = {', '.join(v)}" for k, v in groups.items())
    return [{"id": "duplicates", "severity": "info", "title": f"{sum(len(v) for v in groups.values())} profile(s) run the same model as another profile",
             "detail": text, "fix": {"id": "merge-duplicates", "label": "Keep one profile each; the others become names for it"}}]


def check_names() -> List[Issue]:
    deps = config.deployments(include_disabled_profiles=True)
    broken = {n: d for n, d in config.names().items() if d not in deps}
    if not broken:
        return []
    return [{"id": "broken-names", "severity": "error", "title": f"{len(broken)} name(s) point at deployments that do not exist",
             "detail": ", ".join(f"{n} → {d}" for n, d in broken.items()), "fix": {"id": "broken-names", "label": "Remove them"}}]


def check_engines() -> List[Issue]:
    out = []
    if not get_engine("llamacpp").detect().get("installed"):
        out.append({"id": "llamacpp-missing", "severity": "info", "title": "llama.cpp is not installed",
                    "detail": "It runs any GGUF (including Ollama's own model files) with per-model settings, embeddings and rerank.",
                    "fix": {"id": "install-llamacpp", "label": "Install the official build for this GPU"}})
    return out


# What Claude Code 2 sends before the first question is 67,000 characters; a file it writes can take thousands of tokens.
AGENT_PROMPT_CHARS, AGENT_OUTPUT_TOKENS = 100_000, 8_192
_LIMITS = {"GLOBAL_MAX_PROMPT_CHARS": (AGENT_PROMPT_CHARS, "characters in a prompt"),
           "GLOBAL_MAX_OUTPUT_TOKENS": (AGENT_OUTPUT_TOKENS, "tokens in an answer")}


def _low_limits() -> Dict[str, int]:
    return {key: env_int(key, 0) for key, (needed, _what) in _LIMITS.items() if 0 < env_int(key, 0) < needed}


def check_request_limits() -> List[Issue]:
    """Limits older versions wrote into .env, made for short questions."""
    low = _low_limits()
    if not low or not any(dep.get("kind", "chat") == "chat" for dep in config.deployments().values()):
        return []
    return [{"id": "request-limits", "severity": "warning", "title": "The limits in .env are too low for coding agents",
             "detail": ", ".join(f"{key}: {value} {_LIMITS[key][1]}" for key, value in low.items())
                       + ". Claude Code, OpenCode and Kilo are refused or cut off. Without these lines each model's context window is the limit.",
             "fix": {"id": "request-limits", "label": "Use each model's context window"}}]


def check_older_routes() -> List[Issue]:
    """Programs that will stop working with the next version, while there is still time to update them."""
    calls = retired.calls()
    if not calls:
        return []
    return [{"id": "older-routes", "severity": "info", "title": f"A program uses routes that LocalDeploy {retired.GONE_IN} removes",
             "detail": "; ".join(f"{c['program']}: {c['route']}, {c['times']} time(s) since LocalDeploy started. Use {c['use']}" for c in calls)}]


def check_disk() -> List[Issue]:
    out = []
    for label, root in (("Ollama models", paths.ollama_models_dir()), ("LocalDeploy models", paths.models_dir())):
        free = system.disk_free_gb(root)
        if free is not None and free < 25:
            out.append({"id": f"disk-{label}", "severity": "warning", "title": f"Only {free} GB free on the drive with {label}",
                        "detail": "The Library page lists unused and duplicate models you can delete."})
    return out


CHECKS: List[Callable[[], List[Issue]]] = [check_default_profile, check_missing_models, check_opencode_project, check_ports,
                                          check_ollama_settings, check_duplicates, check_names, check_engines, check_request_limits, check_older_routes, check_disk]


def run_checks() -> Dict[str, Any]:
    issues: List[Issue] = []
    for check in CHECKS:
        try:
            issues.extend(check())
        except Exception as exc:  # noqa: BLE001 - one failing check must not hide the rest
            issues.append({"id": f"check-failed-{check.__name__}", "severity": "info", "title": f"{check.__name__} could not run", "detail": str(exc)})
    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: order.get(i["severity"], 3))
    return {"issues": issues, "ok": not any(i["severity"] in ("error", "warning") for i in issues), "checked_at": time.time()}


# --- fixes ---------------------------------------------------------------------------------------------

def _edit_profiles(mutate: Callable[[Dict[str, Any]], None]) -> None:
    def apply(hub: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        mutate(cfg)

    config.save_hub(apply)


def _set_env_line(key: str, value: str) -> bool:
    """Change one line of .env (kept private: the file is never printed). Returns True when the key existed."""
    import os

    if key in os.environ:
        os.environ[key] = value  # the running gateway sees the change at once
    env = app_home() / ".env"
    if not env.is_file():
        return False
    text = env.read_text(encoding="utf-8")
    if not re.search(rf"^{re.escape(key)}=", text, re.M):
        return False
    backups = app_home() / "logs" / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    shutil.copy2(env, backups / f".env.{time.strftime('%Y%m%d-%H%M%S')}")
    env.write_text(re.sub(rf"^{re.escape(key)}=.*$", f"{key}={value}", text, flags=re.M), encoding="utf-8")
    os.environ[key] = value
    return True


def fix_default_profile() -> Dict[str, Any]:
    best = _best_default()
    if not best:
        raise ValueError("No enabled profile has an installed model. Pull a model first.")
    _edit_profiles(lambda cfg: cfg.__setitem__("default_profile", best))
    env_changed = _set_env_line("DEFAULT_MODEL_PROFILE", best)
    return {"default_profile": best, "env_updated": env_changed}


def fix_disable_missing() -> Dict[str, Any]:
    tags = _installed_ollama()
    disabled = []

    def mutate(cfg: Dict[str, Any]) -> None:
        for name, profile in (cfg.get("profiles") or {}).items():
            if profile.get("enabled") and not _model_present(profile, tags):
                profile["enabled"] = False
                disabled.append(name)

    _edit_profiles(mutate)
    return {"disabled": disabled}


def fix_opencode_default() -> Dict[str, Any]:
    from . import clients

    path = app_home() / "opencode.json"
    if "local/coder" in config.names():
        return clients.configure("opencode-project", set_default="local/coder")
    data = json.loads(path.read_text(encoding="utf-8"))
    tags = _installed_ollama()
    listed = [m for m in ((data.get("provider") or {}).get("ollama") or {}).get("models", {}) if (m if ":" in m else f"{m}:latest") in tags]
    if not listed:
        raise ValueError("No installed model is listed in opencode.json; create local/coder first.")
    data["model"] = f"ollama/{listed[0]}"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {"model": data["model"]}


def fix_port_clash() -> Dict[str, Any]:
    used = {config._port_of(p.get("base_url")) for p in config.load_profiles().values()}  # noqa: SLF001
    port = next(p for p in range(8090, 8100) if p not in used and not system.port_in_use(p))
    moved = []

    def mutate(cfg: Dict[str, Any]) -> None:
        for name, profile in (cfg.get("profiles") or {}).items():
            if str(profile.get("backend")) == "llamacpp":
                profile["base_url"] = f"http://127.0.0.1:{port}"
                moved.append(name)

    _edit_profiles(mutate)
    env_changed = _set_env_line("LLAMACPP_BASE_URL", f"http://127.0.0.1:{port}")
    return {"port": port, "moved": moved, "env_updated": env_changed}


def fix_merge_duplicates() -> Dict[str, Any]:
    deps = config.deployments()
    merged: Dict[str, str] = {}
    for dep_id, dep in deps.items():
        if dep.get("source") == "profile":
            for dup in dep.get("duplicates") or []:
                if deps.get(dup, {}).get("source") == "profile":
                    merged[dup] = dep_id

    def mutate(hub: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        for dup, keep in merged.items():
            cfg["profiles"][dup]["enabled"] = False
            hub.setdefault("names", {})[dup] = keep

    config.save_hub(mutate)
    return {"merged": merged}


def fix_broken_names() -> Dict[str, Any]:
    deps = config.deployments(include_disabled_profiles=True)
    broken = [n for n, d in config.names().items() if d not in deps]

    def mutate(hub: Dict[str, Any], _cfg: Dict[str, Any]) -> None:
        for name in broken:
            (hub.get("names") or {}).pop(name, None)

    config.save_hub(mutate)
    return {"removed": broken}


def fix_ollama_settings() -> Dict[str, Any]:
    return ollama_settings.apply()


def fix_request_limits() -> Dict[str, Any]:
    low = _low_limits()
    return {"removed": low, "saved": all([_set_env_line(key, "") for key in low])}


def fix_install_llamacpp() -> Dict[str, Any]:
    from .. import jobs

    job = jobs.submit("install", "Install llama.cpp", lambda j: get_engine("llamacpp").install(j))
    return {"job": job.to_dict()}


FIXES: Dict[str, Callable[[], Dict[str, Any]]] = {
    "default-profile": fix_default_profile, "disable-missing": fix_disable_missing, "opencode-default": fix_opencode_default,
    "port-clash": fix_port_clash, "merge-duplicates": fix_merge_duplicates, "broken-names": fix_broken_names,
    "ollama-settings": fix_ollama_settings, "install-llamacpp": fix_install_llamacpp,
    "request-limits": fix_request_limits,
}


def apply_fix(fix_id: str) -> Dict[str, Any]:
    if fix_id not in FIXES:
        raise ValueError(f"Unknown fix '{fix_id}'.")
    result = FIXES[fix_id]()
    from . import state

    state.event("doctor", f"applied fix {fix_id}: {json.dumps(result, default=str)[:300]}")
    return {"fix": fix_id, "result": result}

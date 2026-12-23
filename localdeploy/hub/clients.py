"""Point coding agents and chat apps at LocalDeploy's names (local/coder, local/fast, ...).

Each client gets one ``localdeploy`` provider whose models are the hub names, so changing the
model behind a name never needs a client change. Files are merged, never replaced: other
providers stay, and a timestamped backup is kept. Kilo is verified with its own CLI.
Claude Code and Codex are not reconfigured globally; they are started for one session with
the gateway's address (sessions.py), by ``localdeploy connect`` or by a script written here.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils import api_token, app_home
from . import clientfiles, config, paths, sessions

PROVIDER = "localdeploy"
# Kilo compacts long sessions, but it ends a run with "Compaction exhausted" at the fourth compaction within one
# prompt. So each compaction has to free most of the window (Kilo 7.8 reads only the keys below):
# - reserved: tokens kept free below limit.input. model_entries() already leaves the output out of limit.input, so a
#   small margin is enough. Kilo's default, min(20000, output), reserved the output twice and compacted 20K early.
# - preserve_recent_tokens: recent turns kept verbatim. Kilo's default (15K, estimated from characters) kept large
#   tool outputs, so a compacted context could still be 70% full.
LONG_RUNNING_COMPACTION = {"auto": True, "reserved": 4096, "preserve_recent_tokens": 6000}
# Used only where the user has not set them. Kilo compacts at the lower of threshold_percent of the context and
# limit.input - reserved.
COMPACTION_DEFAULTS = {"threshold_percent": 75, "prune": True, "tail_turns": 1}
# Longer tool output goes to a file with a preview instead of into the context (Kilo's defaults: 2000 lines, 51200 bytes).
TOOL_OUTPUT_DEFAULTS = {"max_lines": 500, "max_bytes": 20480}
# Keys earlier LocalDeploy versions wrote; Kilo never read them.
STALE_COMPACTION_KEYS = ("keep", "buffer")


def kilo_config_path() -> Path:
    explicit = os.getenv("KILO_CONFIG_PATH")
    if explicit:
        return Path(explicit)
    base = Path(os.getenv("KILO_CONFIG_DIR") or Path.home() / ".config" / "kilo")
    for name in ("kilo.jsonc", "kilo.json"):
        if (base / name).is_file():
            return base / name
    return base / "kilo.jsonc"


def kilo_binary() -> Optional[Path]:
    explicit = os.getenv("KILO_BIN")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    pattern = str(Path.home() / ".vscode*" / "extensions" / "kilocode.kilo-code-*" / "bin" / ("kilo.exe" if os.name == "nt" else "kilo"))
    found = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return Path(found[0]) if found else None


def verify_models(provider: str = PROVIDER, timeout: float = 120.0) -> Dict[str, Any]:
    """Ask Kilo's own CLI which models it lists for a provider, so "registered" means Kilo really lists them."""
    exe = kilo_binary()
    if exe is None:
        return {"checked": False, "reason": "Kilo Code CLI not found (extension not installed?)."}
    try:
        # A neutral folder: Kilo also merges a project opencode.json from the working directory.
        done = subprocess.run([str(exe), "models", provider], capture_output=True, text=True, timeout=timeout, cwd=tempfile.gettempdir(),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"checked": False, "reason": str(exc)}
    models = [ln.strip() for ln in done.stdout.splitlines() if re.match(rf"^{re.escape(provider)}/\S+", ln.strip())]
    return {"checked": True, "models": models, "ok": bool(models), "binary": str(exe)}


def gateway_url() -> str:
    host = os.getenv("API_HOST", "127.0.0.1")
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return f"http://{host}:{os.getenv('API_PORT', '8000')}"


def _opencode_path() -> Path:
    base = Path(os.getenv("OPENCODE_CONFIG_DIR") or Path.home() / ".config" / "opencode")
    for name in ("opencode.jsonc", "opencode.json"):
        if (base / name).is_file():
            return base / name
    return base / "opencode.jsonc"


def _opencode_v2() -> bool:
    executable = shutil.which("opencode")
    if not executable:
        return False
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=5,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        match = re.search(r"\b(\d+)\.\d+", result.stdout)
        return bool(match and int(match.group(1)) >= 2)
    except (OSError, subprocess.SubprocessError):
        return False


def _continue_path() -> Path:
    return Path(os.getenv("CONTINUE_CONFIG_PATH") or Path.home() / ".continue" / "config.yaml")


def config_files() -> Dict[str, str]:
    out = {"Kilo Code": str(kilo_config_path()), "OpenCode": str(_opencode_path()),
           "OpenCode (LocalDeploy folder)": str(app_home() / "opencode.json")}
    return {k: v for k, v in out.items() if Path(v).is_file()}


# --- what each name looks like to a client ----------------------------------------------------------

def takes_images(dep: Dict[str, Any]) -> bool:
    """Whether a chat deployment can look at pictures: what is on disk decides, and a profile's own word otherwise."""
    from .engines import get as get_engine

    if dep.get("kind", "chat") != "chat":
        return False
    try:
        if dep["engine"] == "ollama":
            from .engines.ollama import ollama_blobs

            return bool(ollama_blobs(str(dep.get("model"))).get("projector"))
        if dep["engine"] == "llamacpp":
            return bool(get_engine("llamacpp").resolve_model(dep).get("mmproj"))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - the model is not on this machine
        return False
    return bool((dep.get("profile") or dep).get("supports_vision"))


def _capabilities(dep: Dict[str, Any]) -> Dict[str, Any]:
    from .engines import get as get_engine

    engine = get_engine(dep["engine"])
    info = None
    try:
        info = engine.model_info(dep)
    except Exception:  # noqa: BLE001
        pass
    from .estimator import context_for

    context = int(dep.get("context") or (engine.context(dep) if hasattr(engine, "context") else context_for(dep, info)))  # type: ignore[attr-defined]
    arch = str((info or {}).get("arch") or "")
    return {"context": context, "vision": takes_images(dep), "reasoning": arch.startswith(("qwen3", "qwen35", "qwen4", "deepseek", "gpt-oss")) or dep["engine"] == "strata"}


def client_names(standard_only: bool = False) -> Dict[str, str]:
    """Names offered to clients: namespaced ones such as local/coder. Bare names (old profile ids kept as aliases when
    duplicates were merged) keep working for clients that already use them but are not advertised again.
    ``standard_only`` limits them to the preset names, for config files that are shared through the repository."""
    from .presets import PRESETS

    standard = {n for p in PRESETS.values() for n in p["names"]} | {"local/coder-shared"}
    return {n: d for n, d in config.names().items() if "/" in n and (not standard_only or n in standard)}


def model_entries(standard_only: bool = False) -> Dict[str, Dict[str, Any]]:
    """OpenCode/Kilo model definitions for every chat name."""
    deps = config.deployments(include_disabled_profiles=True)
    out = {}
    for name, dep_id in sorted(client_names(standard_only).items()):
        dep = deps.get(dep_id)
        if not dep or dep.get("kind", "chat") != "chat":
            continue
        caps = _capabilities(dep)
        context = caps["context"]
        output = min(32768, max(4096, context // 4))
        entry = {
            "name": f"{name} → {dep.get('title') or dep_id} ({dep['engine']}, {context // 1024}K)",
            "tool_call": True, "reasoning": caps["reasoning"], "attachment": caps["vision"], "temperature": True,
            "limit": {"context": context, "input": max(context - output, context // 2), "output": output},
            "modalities": {"input": ["text", "image"] if caps["vision"] else ["text"], "output": ["text"]},
        }
        out[name] = entry
    if not standard_only:
        out.update(_router_entries(out))
    return out


def model_entries_names() -> Dict[str, Dict[str, Any]]:
    """The chat names' entries alone (no routers), which a router's entry is built from."""
    entries = model_entries()
    from .routing import routers

    return {k: v for k, v in entries.items() if k not in routers()}


def _router_entries(names: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Routers (local/auto) as models: any target may answer, so the window is the smallest target's, tools and
    reasoning follow the targets, and images are accepted when the router has an image target."""
    from .routing import routers

    out = {}
    for name, spec in sorted(routers().items()):
        targets = [r["target"] for r in spec["routes"].values()] + [spec["fallback"]]
        known = [names[t] for t in targets if t in names]
        if not known:
            continue
        context = min(e["limit"]["context"] for e in known)
        output = min(e["limit"]["output"] for e in known)
        vision = bool(spec.get("images")) and spec["images"] in names
        out[name] = {"name": f"{name} → router ({len(set(targets))} models, {context // 1024}K)", "tool_call": True,
                     "reasoning": any(e["reasoning"] for e in known), "attachment": vision, "temperature": True,
                     "limit": {"context": context, "input": max(context - output, context // 2), "output": output},
                     "modalities": {"input": ["text", "image"] if vision else ["text"], "output": ["text"]}}
    return out


def _provider(existing: Optional[Dict[str, Any]], standard_only: bool = False) -> Dict[str, Any]:
    provider = dict(existing or {})
    provider.update({"npm": "@ai-sdk/openai-compatible", "name": "LocalDeploy"})
    options = dict(provider.get("options") or {})
    # Loading a model on the first request and long reasoning must not time out; only a stalled stream does.
    options.update({"baseURL": f"{gateway_url()}/v1", "timeout": False, "headerTimeout": False, "chunkTimeout": 1_800_000})
    if api_token():
        options["apiKey"] = "{file:" + str(paths.token_file()).replace("\\", "/") + "}"
        write_token_file()
    else:
        options.pop("apiKey", None)
    provider["options"] = options
    # Entries this module wrote earlier (namespaced names) are replaced, so a removed name disappears; entries the
    # user added by hand are kept.
    models = {k: v for k, v in (provider.get("models") or {}).items() if "/" not in k}
    models.update(model_entries(standard_only))
    provider["models"] = models
    return provider


def write_token_file() -> None:
    path = paths.token_file()
    with open(path, "w", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
        handle.write(api_token())
    path.chmod(0o600)  # a file from an earlier version may be readable by everyone


def _merge_opencode_style(path: Path, set_default: Optional[str], standard_only: bool = False,
                          small_default: Optional[str] = None, long_running: bool = False, v2: bool = False) -> Dict[str, Any]:
    """Merge the localdeploy provider into an OpenCode-style file (Kilo uses the same format).

    A file that cannot be parsed is never overwritten; an unchanged result is not written."""
    try:
        before = clientfiles.read(path)
    except ValueError as exc:
        return {"ok": False, "path": str(path), "error": f"{path} could not be parsed ({exc}); it was left unchanged."}
    import copy

    data = copy.deepcopy(before)
    if v2:
        providers = dict(data.get("providers") or {})
        existing = dict(providers.get(PROVIDER) or {})
        old_provider = _provider(None, standard_only)
        entries = {}
        for model_name, entry in old_provider["models"].items():
            entries[model_name] = {"name": entry["name"], "limit": entry["limit"],
                                   "capabilities": {"tools": entry["tool_call"], "input": entry["modalities"]["input"],
                                                    "output": entry["modalities"]["output"]}}
        entries = {**{key: value for key, value in (existing.get("models") or {}).items() if "/" not in key}, **entries}
        settings = {**(existing.get("settings") or {}), **old_provider["options"]}
        if "apiKey" not in old_provider["options"]:
            settings.pop("apiKey", None)  # API_TOKEN was turned off: a stale {file:...} key would fail to resolve
        providers[PROVIDER] = {**existing, "name": "LocalDeploy", "package": "@opencode/ai/providers/openai-compatible",
                               "settings": settings, "models": entries}
        data["providers"] = providers
        enabled = data.get("enabled_providers")
        if isinstance(enabled, list) and PROVIDER not in enabled:
            data["enabled_providers"] = enabled + [PROVIDER]
        if set_default:
            data["model"] = f"{PROVIDER}/{set_default}"
        # v2 picks its own small model, so none is added; one this provider set earlier must not name a removed model.
        small = data.get("small_model")
        if isinstance(small, str) and small.startswith(f"{PROVIDER}/") and small[len(PROVIDER) + 1:] not in entries:
            current = data.get("model")
            if isinstance(current, str) and current.startswith(f"{PROVIDER}/") and current[len(PROVIDER) + 1:] in entries:
                data["small_model"] = current
            else:
                data.pop("small_model", None)
        saved = clientfiles.save(path, before, data)
        return {"ok": True, **saved, "models": sorted(entries), "default": data.get("model"), "small_model": data.get("small_model")}
    providers = dict(data.get("provider") or {})
    providers[PROVIDER] = _provider(providers.get(PROVIDER), standard_only)
    data["provider"] = providers
    enabled = data.get("enabled_providers")
    if isinstance(enabled, list) and PROVIDER not in enabled:
        data["enabled_providers"] = enabled + [PROVIDER]
    if set_default:
        data["model"] = f"{PROVIDER}/{set_default}"
        data["small_model"] = f"{PROVIDER}/{small_default or set_default}"
    if long_running:
        compaction = {k: v for k, v in (data.get("compaction") or {}).items() if k not in STALE_COMPACTION_KEYS}
        data["compaction"] = {**COMPACTION_DEFAULTS, **compaction, **LONG_RUNNING_COMPACTION}
        data["tool_output"] = {**TOOL_OUTPUT_DEFAULTS, **(data.get("tool_output") or {})}
    saved = clientfiles.save(path, before, data)
    return {"ok": True, **saved, "models": sorted(providers[PROVIDER]["models"]), "default": data.get("model"),
            "small_model": data.get("small_model")}


def status() -> List[Dict[str, Any]]:
    out = []
    names = sorted(model_entries())
    standard = sorted(model_entries(standard_only=True))
    for client_id, title, path, installed in (
        ("kilo", "Kilo Code", kilo_config_path(), kilo_binary() is not None),
        ("opencode", "OpenCode", _opencode_path(), _opencode_path().parent.exists() or bool(shutil.which("opencode"))),
        ("opencode-project", "OpenCode (LocalDeploy folder)", app_home() / "opencode.json", (app_home() / ".git").exists()),
        ("continue", "Continue", _continue_path(), _continue_path().parent.exists()),
    ):
        entry: Dict[str, Any] = {"id": client_id, "title": title, "installed": installed, "config_path": paths.shown(path)}
        if Path(path).is_file() and path.suffix in (".json", ".jsonc"):
            try:
                data = clientfiles.read(Path(path))
                registered = sorted((((data.get("providers") or {}).get(PROVIDER) or (data.get("provider") or {}).get(PROVIDER) or {}).get("models") or {}))
                wanted = standard if client_id == "opencode-project" else names
                entry.update({"registered": [n for n in wanted if n in registered], "missing": [n for n in wanted if n not in registered],
                              "default_model": data.get("model")})
            except ValueError as exc:
                entry["error"] = str(exc)
        out.append(entry)
    for app_id, app in sessions.APPS.items():
        found = sessions.program(app_id)
        out.append({"id": app_id, "title": app.title, "installed": bool(found), "binary": paths.shown(found) if found else None,
                    "session": True, "notes": f"Started for one session; {app.title}'s own settings are not changed."})
    out.append({"id": "other", "title": "Other OpenAI- or Ollama-compatible apps", "installed": None,
                "notes": f"OpenAI-compatible: base URL {gateway_url()}/v1 and any API key"
                         f"{' (use the LocalDeploy API token)' if os.getenv('API_TOKEN') else ''}. "
                         f"Ollama-compatible: host {gateway_url()}. The names appear as models."})
    return out


def configure(client_id: str, set_default: Optional[str] = None, small_default: Optional[str] = None) -> Dict[str, Any]:
    if not model_entries():
        raise ValueError("There is no chat model yet. Get one first: Discover in the web UI, or `localdeploy pick coding`.")
    if client_id == "kilo":
        result = _merge_opencode_style(kilo_config_path(), set_default, small_default=small_default, long_running=True)
        if result.get("ok"):
            result["verified"] = verify_models(PROVIDER)
        return result
    if client_id == "opencode":
        return _merge_opencode_style(_opencode_path(), set_default, v2=_opencode_v2())
    if client_id == "opencode-project":
        # This file is shared through the repository, so only the standard names go in it.
        return _merge_opencode_style(app_home() / "opencode.json", set_default, standard_only=True)
    if client_id == "continue":
        return _configure_continue()
    if client_id in sessions.APPS:
        return _session(client_id, set_default, small_default)
    raise ValueError(f"Unknown client '{client_id}'.")


def _continue_models() -> List[Dict[str, Any]]:
    """Continue model entries: every chat name (chat, edit, apply) and every embedding name (codebase indexing)."""
    base = f"{gateway_url()}/v1"
    out = [{"name": name, "provider": "openai", "model": name, "apiBase": base, "roles": ["chat", "edit", "apply"]}
           for name in sorted(model_entries())]
    deps = config.deployments(include_disabled_profiles=True)
    for name, dep_id in sorted(client_names().items()):
        if (deps.get(dep_id) or {}).get("kind") == "embed":
            out.append({"name": name, "provider": "openai", "model": name, "apiBase": base, "roles": ["embed"]})
    return out


def _configure_continue() -> Dict[str, Any]:
    """Merge the names into Continue's config.yaml. Entries pointing at this gateway are LocalDeploy's and are
    replaced; every other model and setting is kept (comments are not, so a backup is made first)."""
    import yaml

    path = _continue_path()
    if not path.parent.exists():
        raise ValueError("Continue is not installed (no ~/.continue folder).")
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    marker = "# --- LocalDeploy names"
    if marker in text:  # the block older versions appended as text
        text = text[: text.index(marker)]
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML, so it was not changed. Fix or remove it, then try again. ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a Continue configuration, so it was not changed.")
    data = {"name": "Local", "version": "1.0.0", "schema": "v1", **data}
    base = f"{gateway_url()}/v1"
    kept = [m for m in (data.get("models") or []) if not (isinstance(m, dict) and str(m.get("apiBase", "")).rstrip("/") == base)]
    added = _continue_models()
    data["models"] = kept + added
    backup = clientfiles.backup(path)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    result: Dict[str, Any] = {"path": str(path), "backup": str(backup) if backup else None,
                              "models": [m["name"] for m in added]}
    if api_token():
        result["note"] = ("API_TOKEN is set: add `apiKey: <the token>` to these models in Continue, or Continue's "
                          "requests are refused.")
    return result


def _session(app_id: str, model: Optional[str], small_model: Optional[str]) -> Dict[str, Any]:
    """What one session of an agent uses, and the script that starts it."""
    from .scheduler import runs_alone

    names = model_entries()
    model = model or ("local/coder" if "local/coder" in names else sorted(names)[0])
    small_model = small_model or ("local/fast" if "local/fast" in names else model)
    for name in (model, small_model):
        if name not in names:
            raise ValueError(f"Unknown chat model name: {name}. Names: {', '.join(sorted(names))}")
    target = config.resolve(model)
    dep = config.get_deployment(target) if target else {}
    if dep and runs_alone(dep):
        small_model = model  # a helper model would stop the main one, which runs alone
    context = int((names[model].get("limit") or {}).get("context") or 131072)
    session: Dict[str, Any] = {"model": model, "small_model": small_model, "context": context}
    if context < sessions.AGENT_CONTEXT:
        larger = (f"`localdeploy get {dep['model']} --engine {dep['engine']} --context {sessions.AGENT_CONTEXT}` enlarges it"
                  if dep.get("engine") in ("ollama", "llamacpp") else "`localdeploy pick coding` gets a model with a larger one")
        session["note"] = (f"{model} has a context window of {context:,} tokens, and {sessions.APPS[app_id].title}'s own instructions "
                           f"take most of 20,000. {larger}.")
    if api_token():
        write_token_file()
    return {**session, **sessions.write_script(app_id, paths.data_dir(), gateway_url(), session, paths.token_file() if api_token() else None)}


# --- deployments in clients (Strata deploys and the /strata/kilo routes use these) ------------------------

def name_for(dep_id: str) -> str:
    """The client-facing name of a deployment, created (local/<model>) when it has none."""
    names = {n: d for n, d in config.names().items() if "/" in n and d == dep_id}
    if names:
        return "local/coder" if "local/coder" in names else sorted(names)[0]
    dep = config.get_deployment(dep_id)
    label = str(dep.get("served_name") or (dep.get("profile") or {}).get("model_id") or dep_id)
    name = "local/" + re.sub(r"[^a-z0-9.]+", "-", label.lower()).strip("-")
    config.set_name(name, dep_id)
    return name


def register_deployment(dep_id: str, client: str = "kilo", set_default: bool = True) -> Dict[str, Any]:
    """Make a deployment selectable in a client through its name; optionally make it the client's default.
    A deployment that runs alone (Strata) is also the helper model, so background tasks never stop it."""
    from .scheduler import runs_alone

    name = name_for(dep_id)
    small = name if runs_alone(config.get_deployment(dep_id)) else None
    result = configure(client, set_default=name if set_default else None, small_default=small)
    return {**result, "name": name, "deployment": dep_id}


def unregister(dep_ids: List[str], client: str = "kilo") -> Dict[str, Any]:
    """Remove these deployments' names from a client (and the older direct ``strata`` provider), and clear
    defaults that pointed at them."""
    import copy

    path = kilo_config_path() if client == "kilo" else _opencode_path()
    try:
        before = clientfiles.read(path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    data = copy.deepcopy(before)
    gone = {n for n, d in config.names().items() if d in dep_ids}
    providers = dict(data.get("provider") or {})
    providers.pop("strata", None)
    if PROVIDER in providers:
        models = {k: v for k, v in (providers[PROVIDER].get("models") or {}).items() if k not in gone}
        providers[PROVIDER] = {**providers[PROVIDER], "models": models}
    data["provider"] = providers
    if isinstance(data.get("enabled_providers"), list):
        data["enabled_providers"] = [p for p in data["enabled_providers"] if p != "strata"]
    for key in ("model", "small_model"):
        value = str(data.get(key) or "")
        if value.startswith("strata/") or value.split("/", 1)[-1] in gone:
            data.pop(key, None)
    return {"ok": True, **clientfiles.save(path, before, data), "removed": sorted(gone)}


def kilo_status() -> Dict[str, Any]:
    path = kilo_config_path()
    info: Dict[str, Any] = {"path": str(path), "exists": path.is_file(), "kilo_installed": kilo_binary() is not None,
                            "base_url": f"{gateway_url()}/v1"}
    try:
        data = clientfiles.read(path)
    except ValueError as exc:
        return {**info, "error": str(exc)}
    provider = (data.get("provider") or {}).get(PROVIDER) or {}
    models = sorted(provider.get("models") or {})
    enabled = data.get("enabled_providers")
    return {**info, "registered": bool(models), "models": models, "default_model": data.get("model"),
            "small_model": data.get("small_model"), "enabled": enabled is None or PROVIDER in enabled}

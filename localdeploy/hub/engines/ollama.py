"""Ollama: a daemon that loads models on request. LocalDeploy reads Ollama's model store directly
(manifests and blobs), so it can list, size and de-duplicate models even when Ollama is stopped,
and hand an Ollama model's GGUF blob to llama.cpp without copying it."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from ...backends.ollama import full_tag, own_tag, without_own_tags
from ...control import _ollama
from ...machine import loopback
from .. import gguf, paths, system
from .base import Engine, EngineError

START_SECONDS = 20  # how long a started Ollama gets to answer
_MODEL = "application/vnd.ollama.image.model"
_PROJECTOR = "application/vnd.ollama.image.projector"


def _manifests_root() -> Path:
    return paths.ollama_models_dir() / "manifests"


def _blob_path(digest: str) -> Path:
    return paths.ollama_models_dir() / "blobs" / digest.replace(":", "-")


def tag_for_manifest(manifest: Path) -> str:
    parts = manifest.relative_to(_manifests_root()).parts
    registry, rest, tag = parts[0], parts[1:-1], parts[-1]
    if registry == "registry.ollama.ai" and rest and rest[0] == "library":
        name = "/".join(rest[1:])
    elif registry == "registry.ollama.ai":
        name = "/".join(rest)
    else:
        name = "/".join((registry,) + tuple(rest))
    return f"{name}:{tag}"


def manifest_for_tag(tag: str) -> Optional[Path]:
    name, _, version = tag.partition(":")
    version = version or "latest"
    root = _manifests_root()
    candidates = [root / "registry.ollama.ai" / "library" / name / version, root / "registry.ollama.ai" / name / version]
    if "/" in name and "." in name.split("/")[0]:
        candidates.insert(0, root / name / version)
    return next((c for c in candidates if c.is_file()), None)


def installed(tag: str) -> bool:
    """In the model store, or known to an Ollama whose store this program cannot read (another user's, another folder)."""
    return manifest_for_tag(tag) is not None or _ollama.installed(tag)


def weights(tag: str) -> Optional[str]:
    """Which file a model runs from. Ollama keeps one loaded copy of a file, however many models are made from it."""
    blob = ollama_blobs(tag).get("model")
    return blob.name if blob else _ollama.weights(tag)


def read_manifests() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    root = _manifests_root()
    if not root.exists():
        return out
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layers = list(data.get("layers") or [])
        if data.get("config"):
            layers.append(data["config"])
        out[tag_for_manifest(path)] = {"path": path, "layers": layers, "mtime": path.stat().st_mtime}
    return out


def ollama_blobs(tag: str) -> Dict[str, Optional[Path]]:
    """The GGUF model blob and vision projector of an installed Ollama model."""
    manifest = manifest_for_tag(tag)
    if not manifest:
        return {"model": None, "projector": None}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    found: Dict[str, Optional[Path]] = {"model": None, "projector": None}
    for layer in data.get("layers") or []:
        if layer.get("mediaType") == _MODEL:
            found["model"] = _blob_path(layer["digest"])
        elif layer.get("mediaType") == _PROJECTOR:
            found["projector"] = _blob_path(layer["digest"])
    return found


def _binary() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(candidate) if candidate.exists() else None


class OllamaEngine(Engine):
    name = "ollama"
    title = "Ollama"
    kinds = ("chat", "embed")
    managed_process = False
    supports_anthropic = True
    default_ttl_minutes = 30

    def detect(self) -> Dict[str, Any]:
        exe = _binary()
        info: Dict[str, Any] = {"installed": bool(exe), "path": exe}
        try:
            resp = loopback.get(f"{_ollama.base_url()}/api/version", timeout=(_ollama.CONNECT_SECONDS, 3))
            info.update({"running": resp.ok, "version": resp.json().get("version") if resp.ok else None})
        except requests.RequestException:
            info["running"] = False
        if not exe:
            info["notes"] = "Not installed. Install it from https://ollama.com/download (or the Setup tab)."
        return info

    # --- model files ---------------------------------------------------------------------------------
    def library_items(self) -> List[Dict[str, Any]]:
        found = read_manifests()
        manifests = {tag: found[tag] for tag in without_own_tags(found)}
        refcount: Dict[str, int] = {}
        for entry in manifests.values():
            for layer in entry["layers"]:
                refcount[layer["digest"]] = refcount.get(layer["digest"], 0) + 1
        items = []
        for tag, entry in sorted(manifests.items()):
            layers = entry["layers"]
            model_layer = next((ln for ln in layers if ln.get("mediaType") == _MODEL), None)
            projector = next((ln for ln in layers if ln.get("mediaType") == _PROJECTOR), None)
            info = gguf.read_cached(_blob_path(model_layer["digest"])) if model_layer else None
            total = sum(int(ln.get("size") or 0) for ln in layers)
            unique = sum(int(ln.get("size") or 0) for ln in layers if refcount.get(ln["digest"]) == 1)
            items.append({
                "id": f"ollama:{tag}", "store": "ollama", "name": tag, "format": "ollama",
                "path": str(_blob_path(model_layer["digest"])) if model_layer else None,
                "size_bytes": total, "frees_bytes": unique,
                "shares_files_with": sorted(
                    t for t, e in manifests.items() if t != tag and model_layer and any(ln["digest"] == model_layer["digest"] for ln in e["layers"])
                ),
                "digest": model_layer["digest"] if model_layer else None,
                "modified": entry["mtime"], "info": _brief(info), "vision": bool(projector),
                "owner": "ollama", "runs_on": ["ollama", "llamacpp"] if model_layer else ["ollama"],
            })
        return items

    def delete_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        tag = item["name"]
        try:
            _ollama.delete_model(tag)
        except requests.RequestException as exc:
            raise EngineError(f"Ollama could not delete {tag}: {exc}. Is Ollama running?") from exc
        return {"deleted": tag}

    def model_present(self, dep: Dict[str, Any]) -> bool:
        return installed(str(dep.get("model") or ""))

    def model_info(self, dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        blob = ollama_blobs(str(dep.get("model") or "")).get("model")
        return gguf.read_cached(blob) if blob else None

    # --- running -------------------------------------------------------------------------------------
    def _keep_alive(self, dep: Dict[str, Any]) -> Any:
        ttl = dep.get("ttl_minutes")
        if dep.get("pin") or ttl == 0:
            return -1
        return f"{int(ttl or self.default_ttl_minutes)}m"

    def ensure_running(self, job: Any = None) -> None:
        """Start an installed Ollama that is not running, rather than ask a person to start it and try again."""
        found = self.detect()
        if found.get("running"):
            return
        if not found.get("installed"):
            raise EngineError("Ollama is not installed. Install it from https://ollama.com/download, then try again.")
        if job is not None:
            job.update(message="Starting Ollama")
        _start_daemon()
        for _ in range(START_SECONDS * 4):
            time.sleep(0.25)
            if self.detect().get("running"):
                return
        raise EngineError(f"Ollama did not answer within {START_SECONDS} s of starting. Its log: {paths.logs_dir() / 'ollama-serve.log'}")

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        self.ensure_running(job)
        base = _ollama.base_url()
        model = self.upstream_model(dep, {})
        if model != dep["model"]:  # made again at every start, so it follows a newer download of the model
            try:
                _ollama.set_parameters(str(dep["model"]), self._parameters(dep), model)
            except requests.RequestException as exc:
                why = exc.response.text[:300] if exc.response is not None else exc
                settings = ", ".join(f"{key} {value}" for key, value in self._parameters(dep).items())
                raise EngineError(f"Ollama could not set {settings} for {dep['model']}: {why}") from exc
        if dep.get("kind") == "embed":
            resp = requests.post(f"{base}/api/embed", json={"model": model, "input": "warm up", "keep_alive": self._keep_alive(dep)}, timeout=600)
        else:
            resp = requests.post(f"{base}/api/generate", json={"model": model, "keep_alive": self._keep_alive(dep)}, timeout=1200)
        if not resp.ok:
            raise EngineError(f"Ollama could not load {dep['model']}: {resp.text[:300]}")
        return {"pid": None, "port": int(base.rsplit(":", 1)[-1]), "base_url": base}

    def running(self) -> List[Dict[str, Any]]:
        models, err = _ollama.list_running()
        if err:
            return []
        return [{"model": m.get("name"), "tag": m.get("tag"), "context": m.get("context_length"), "vram_mb": int((m.get("size_vram") or 0) / 1048576),
                 "ram_mb": int(max(0, (m.get("size") or 0) - (m.get("size_vram") or 0)) / 1048576)} for m in models]

    def same_model(self, dep: Dict[str, Any], loaded: Dict[str, Any]) -> bool:
        mine, other = full_tag(str(dep.get("model") or "")), str(loaded.get("model"))
        return mine == other or weights(mine) in {weights(other)} - {None}

    def holds(self, dep: Dict[str, Any], loaded: Dict[str, Any]) -> bool:
        tag = self.upstream_model(dep, {})
        if loaded.get("tag") == tag:
            return True
        if not self.same_model(dep, loaded) or not installed(tag):
            return False  # without its tag there is nothing to send a request to, even when the model itself is loaded
        # Loaded under another tag: one loaded copy answers for every tag with the same context.
        wanted, actual = int(dep.get("context") or 0), loaded.get("context")
        if not wanted or not actual:
            return True
        most = int((self.model_info(dep) or {}).get("context_length") or 0)  # Ollama stops at what the model was trained for
        return int(actual) == (min(wanted, most) if most else wanted)

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return any(self.holds(dep, m) for m in self.running())

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        try:
            _ollama.unload_model(str(dep["model"]))
        except requests.RequestException:
            pass

    def footprint(self, dep: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Optional[int]]:
        for m in self.running():
            if self.holds(dep, m):
                return {"vram_mb": m["vram_mb"], "ram_mb": m["ram_mb"], "context": m.get("context")}
        return {"vram_mb": None, "ram_mb": None}

    def base_url(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return _ollama.base_url()

    def upstream_model(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        parameters = self._parameters(dep)
        return own_tag(str(dep["model"]), parameters) if parameters else str(dep["model"])

    @staticmethod
    def _parameters(dep: Dict[str, Any]) -> Dict[str, Any]:
        """What the deployment sets that Ollama takes from a model's own parameters and not from a request."""
        penalty = (dep.get("request_defaults") or {}).get("repeat_penalty")
        return {**({"num_ctx": int(dep["context"])} if dep.get("context") else {}),
                **({"repeat_penalty": float(penalty)} if penalty else {})}

    def adapt(self, body: Dict[str, Any], api: str) -> None:
        kwargs = body.get("chat_template_kwargs")
        # Only "off" is passed on: asking a model that cannot think to think makes Ollama refuse.
        off = isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False
        if api == "messages":
            if off:
                body.setdefault("thinking", {"type": "disabled"})
        elif off and not body.get("reasoning_effort") and not body.get("reasoning"):
            body["reasoning_effort"] = "none"
        if body.get("max_completion_tokens") and not body.get("max_tokens"):
            body["max_tokens"] = body.pop("max_completion_tokens")
        choice = body.get("tool_choice")
        kind, name = (choice.get("type"), choice.get("name") or (choice.get("function") or {}).get("name")) if isinstance(choice, dict) else (choice, None)
        if kind == "none":
            body.pop("tools", None)
        elif name:
            named = [t for t in body.get("tools") or [] if isinstance(t, dict) and name in (t.get("name"), (t.get("function") or {}).get("name"))]
            body["tools"] = named or body.get("tools")

    def tune_candidates(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return []  # Ollama's speed settings are server-wide; see Settings → Ollama.


def _brief(info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not info:
        return None
    keys = ("arch", "quant", "params_b", "context_length", "experts", "experts_used", "mtp_layers", "layers", "pooling")
    out = {k: info.get(k) for k in keys}
    out["expert_gb"] = round(info.get("expert_bytes", 0) / 1e9, 2)
    return out


def _start_daemon(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    exe = _binary()
    if not exe:
        raise EngineError("Ollama is not installed.")
    tray = Path(exe).with_name("ollama app.exe")
    cmd = [str(tray)] if tray.exists() else [exe, "serve"]
    return {"started_pid": system.spawn(cmd, paths.logs_dir() / "ollama-serve.log", env=env), "command": cmd}


def restart_daemon(env: Dict[str, str]) -> Dict[str, Any]:
    """Restart Ollama with ``env`` applied. Only processes running Ollama's own executable are stopped, by PID."""
    import psutil

    exe = _binary()
    if not exe:
        raise EngineError("Ollama is not installed.")
    exe_dir = str(Path(exe).resolve().parent).lower()
    stopped = []
    for proc in psutil.process_iter(["pid", "name", "exe"]):
        try:
            path = (proc.info.get("exe") or "").lower()
        except Exception:  # noqa: BLE001
            continue
        if path and path.startswith(exe_dir) and (proc.info.get("name") or "").lower().startswith("ollama"):
            system.kill_tree(proc.info["pid"])
            stopped.append(proc.info["pid"])
    return {"stopped_pids": stopped, **_start_daemon(env)}


ENGINE = OllamaEngine()

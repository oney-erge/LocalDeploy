"""Afterimage: exact BF16 weights streamed through the GPU (seconds per token). Useful for exact-precision
jobs and as the reference in a quantization quality check. On Windows it runs inside WSL2, its
better-tested path; elsewhere it runs natively."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from .. import paths, system
from . import wsl
from .base import Engine, EngineError, http_ok

CANDIDATES = [
    "~/miniconda3/envs/afterimage/bin/afterimage",
    "~/anaconda3/envs/afterimage/bin/afterimage",
    "~/afterimage/.venv/bin/afterimage",
    "~/Afterimage/.venv/bin/afterimage",
    "afterimage",
]


def _settings(dep: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from ..config import engine_settings

    return {**engine_settings("afterimage"), **((dep or {}).get("settings") or {})}


def find(settings: Optional[Dict[str, Any]] = None, wake: bool = False) -> Optional[str]:
    """Where the program is. ``wake`` starts WSL to look, for something a person asked for."""
    settings = settings or _settings()
    if settings.get("command"):
        return str(settings["command"])
    if sys.platform != "win32":
        import shutil

        return shutil.which("afterimage")
    return wsl.find("afterimage", CANDIDATES, settings, wake)["path"]


class AfterimageEngine(Engine):
    name = "afterimage"
    title = "Afterimage (exact BF16)"
    kinds = ("chat",)
    managed_process = True
    default_ttl_minutes = 15
    loads_at_start = False  # the model is loaded by the first request; Afterimage reports peak VRAM per request

    def detect(self) -> Dict[str, Any]:
        exe = find()
        if not exe and sys.platform == "win32" and not wsl.find("afterimage", CANDIDATES, _settings())["looked"]:
            return {"installed": None, "notes": wsl.NOT_LOOKED}
        if not exe:
            return {"installed": False, "notes": "Not found. Install Afterimage (github.com/oney-erge/Afterimage) in WSL2, "
                                                  "or set hub.engines.afterimage.command."}
        return {"installed": True, "path": exe, "runtime": "wsl" if sys.platform == "win32" else "native"}

    def look(self) -> Dict[str, Any]:
        find(wake=True)
        return self.detect()

    def _run(self, name: str, body: str, timeout: float = 120, change: bool = False) -> Dict[str, Any]:
        if sys.platform == "win32":
            return wsl.run(name, body, _settings(), timeout=timeout, change=change)
        out = system.run(["bash", "-c", body], timeout=timeout, change=change)
        return {"code": out.returncode, "out": out.stdout + out.stderr}

    def library_items(self) -> List[Dict[str, Any]]:
        """Afterimage's compressed stores plus the Hugging Face cache it reads (inside WSL on Windows)."""
        if not find():
            return []
        script = r"""python3 - <<'PY'
import json, os
out = []
def size(root):
    total = 0
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            if not os.path.islink(p):
                try: total += os.lstat(p).st_size
                except OSError: pass
    return total
home = os.path.expanduser("~")
hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.join(home, ".cache", "huggingface")), "hub")
if os.path.isdir(hub):
    for name in sorted(os.listdir(hub)):
        if name.startswith("models--"):
            arch, chat = [], False
            for snap in sorted(__import__("glob").glob(os.path.join(hub, name, "snapshots", "*"))):
                try: arch = arch or json.load(open(os.path.join(snap, "config.json"))).get("architectures") or []
                except Exception: pass
                try: chat = chat or os.path.exists(os.path.join(snap, "chat_template.jinja")) or "chat_template" in open(os.path.join(snap, "tokenizer_config.json")).read()
                except Exception: pass
            out.append({"kind": "hf", "repo": name[8:].replace("--", "/"), "path": os.path.join(hub, name), "size": size(os.path.join(hub, name)),
                        "llm": any(a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration") for a in arch), "chat": chat})
stores = os.path.join(home, ".afterimage", "stores")
if os.path.isdir(stores):
    for name in sorted(os.listdir(stores)):
        out.append({"kind": "store", "repo": name.replace("--", "/"), "path": os.path.join(stores, name), "size": size(os.path.join(stores, name))})
print(json.dumps(out))
PY"""
        if sys.platform == "win32":
            result = wsl.look("afterimage-library", script, _settings(), timeout=300)
        else:
            result = self._run("afterimage-library", script, timeout=300)
        try:
            rows = json.loads(result["out"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            return []
        items = []
        for row in rows:
            store = row["kind"] == "store"
            items.append({
                "id": f"afterimage:{row['kind']}:{row['repo']}", "store": "afterimage" if store else "wsl-hf-cache",
                "name": row["repo"], "format": "afterimage-store" if store else "safetensors", "path": row["path"],
                "size_bytes": row["size"], "frees_bytes": row["size"], "owner": "afterimage" if store else "huggingface-cache",
                "runs_on": (["afterimage", "vllm"] if row.get("llm") else []) if not store else ["afterimage"],
                "llm": bool(row.get("llm")) or store, "chat": bool(row.get("chat")), "location": "wsl" if sys.platform == "win32" else "local",
            })
        return items

    def delete_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        path = str(item.get("path") or "")
        if not path.startswith("/") or path.count("/") < 4 or ".cache/huggingface/hub/models--" not in path and "/.afterimage/stores/" not in path:
            raise EngineError(f"Refusing to delete an unexpected path: {path}")
        result = self._run("afterimage-delete", f"rm -rf -- {json.dumps(path)}", timeout=600, change=True)
        if result["code"] != 0:
            raise EngineError(result["out"][-300:])
        return {"deleted": path}

    def prepare(self, dep: Dict[str, Any], job: Any = None) -> Dict[str, Any]:
        """Compress the model into an Afterimage store once (no download when it is in the HF cache)."""
        exe = find(_settings(dep), wake=True)
        if not exe:
            raise EngineError("Afterimage is not installed.")
        model = str(dep["model"])
        result = self._run(f"afterimage-compress-{dep['id']}", f"{exe} compress {json.dumps(model)} --yes", timeout=7200, change=True)
        if job:
            job.log(result["out"][-1500:])
        if result["code"] != 0:
            raise EngineError(f"afterimage compress failed: {result['out'][-400:]}")
        return {"prepared": model}

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        settings = _settings(dep)
        exe = find(settings, wake=True)
        if not exe:
            raise EngineError("Afterimage is not installed.")
        cmd = [exe, "serve", "--host", "127.0.0.1", "--port", str(port)]
        log_path = paths.logs_dir() / f"{dep['id']}.log"
        if sys.platform == "win32":
            started = wsl.spawn(dep["id"], cmd, log_path, settings)
            return {"pid": started["pid"], "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path),
                    "extra": {"pidfile": started["pidfile"], "command": cmd}}
        pid = system.spawn(cmd, log_path)
        return {"pid": pid, "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path)}

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return http_ok(f"{self.base_url(dep, run)}/health")

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        extra = run.get("extra") or {}
        if sys.platform == "win32":
            wsl.stop(dep["id"], extra.get("pidfile"), run.get("pid"), _settings(dep))
        else:
            super().stop(dep, run)

    def upstream_model(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return str(dep["model"])


ENGINE = AfterimageEngine()

"""vLLM: a high-throughput engine for safetensors models. On Windows it runs inside WSL2.

Defaults: prefix caching, FP8 KV cache, and sleep mode, so the scheduler can release a vLLM
deployment's VRAM while keeping its weights in RAM and wake it faster than a fresh load."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

import requests

from ...machine import loopback
from .. import paths, system
from . import wsl
from .base import Engine, EngineError, http_ok

ENV_DIR = "~/.local/share/localdeploy/vllm-env"
CANDIDATES = [f"{ENV_DIR}/bin/vllm", "~/.venv-vllm/bin/vllm", "vllm"]


def _settings(dep: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from ..config import engine_settings

    return {**engine_settings("vllm"), **((dep or {}).get("settings") or {})}


def find(settings: Optional[Dict[str, Any]] = None, wake: bool = False) -> Optional[str]:
    """Where the program is. ``wake`` starts WSL to look, for something a person asked for."""
    settings = settings or _settings()
    if settings.get("command"):
        return str(settings["command"])
    if sys.platform != "win32":
        import shutil

        return shutil.which("vllm")
    return wsl.find("vllm", CANDIDATES, settings, wake)["path"]


class VllmEngine(Engine):
    name = "vllm"
    title = "vLLM"
    kinds = ("chat", "embed", "decision")  # decision: vLLM serves /v1/systemone for checkpoints with decision_config.json
    managed_process = True
    supports_sleep = True
    supports_anthropic = False
    default_ttl_minutes = 30

    def default_settings(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """On unless a deployment turns them off: prefix caching, an FP8 KV cache, sleep mode."""
        return {"prefix_caching": True, "kv": "fp8", "sleep_mode": True}

    def tune_candidates(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if dep.get("kind", "chat") != "chat":
            return []
        from ..speedups import candidates

        return candidates(dep, info, self)

    def detect(self) -> Dict[str, Any]:
        exe = find()
        if not exe and sys.platform == "win32" and not wsl.find("vllm", CANDIDATES, _settings())["looked"]:
            return {"installed": None, "notes": wsl.NOT_LOOKED}
        if not exe:
            return {"installed": False, "notes": "Not installed. LocalDeploy can install it into WSL2 (several GB)."}
        return {"installed": True, "path": exe, "runtime": "wsl" if sys.platform == "win32" else "native"}

    def look(self) -> Dict[str, Any]:
        find(wake=True)
        return self.detect()

    def install(self, job: Any, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if sys.platform != "win32":
            raise EngineError("Install vLLM with `pip install vllm` and make sure `vllm` is on PATH.")
        version = (options or {}).get("version")
        spec = f"vllm=={version}" if version else "vllm"
        body = f"""
ENV={ENV_DIR.replace('~', '$HOME')}
mkdir -p "$(dirname "$ENV")"
if [ ! -x "$ENV/bin/python" ]; then
  if [ -x "$HOME/miniconda3/bin/conda" ]; then "$HOME/miniconda3/bin/conda" create -y -q -p "$ENV" python=3.12 pip;
  elif command -v uv >/dev/null; then uv venv --seed -p 3.12 "$ENV";
  else python3 -m venv "$ENV"; fi
fi
"$ENV/bin/python" -m pip install -q --upgrade pip
"$ENV/bin/python" -m pip install {spec} ninja
# Precompiled attention kernels, so the first start does not need to compile them (falls back to JIT with ninja).
"$ENV/bin/vllm" download-kernels || echo "kernel download unavailable; kernels compile on first start"
echo "VLLM_VERSION=$("$ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
"""
        job.update(phase="install", message="Installing vLLM in WSL2 (this downloads several GB)…")
        result = wsl.run("vllm-install", body, _settings(), timeout=7200, change=True)
        job.log(result["out"][-3000:])
        if result["code"] != 0:
            raise EngineError(f"vLLM install failed: {result['out'][-500:]}")
        wsl.forget()
        version = next((line.split("=", 1)[1] for line in result["out"].splitlines() if line.startswith("VLLM_VERSION=")), None)
        return {"installed": True, "version": version}

    def _gpu_fraction(self, dep: Dict[str, Any]) -> float:
        settings = _settings(dep)
        if settings.get("gpu_memory_utilization"):
            return float(settings["gpu_memory_utilization"])
        gpu = system.gpu_memory()
        want = settings.get("vram_mb")
        if gpu and want:
            return round(min(0.95, max(0.1, int(want) / gpu["total_mb"])), 3)
        return 0.5

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        settings = _settings(dep)
        exe = find(settings, wake=True)
        if not exe:
            raise EngineError("vLLM is not installed.")
        cmd: List[str] = [exe, "serve", str(dep["model"]), "--host", "127.0.0.1", "--port", str(port),
                          "--served-model-name", str(dep.get("served_name") or dep["id"]),
                          "--gpu-memory-utilization", str(self._gpu_fraction(dep))]
        if dep.get("context"):
            cmd += ["--max-model-len", str(int(dep["context"]))]
        if settings.get("prefix_caching", True):
            cmd.append("--enable-prefix-caching")
        if settings.get("kv", "fp8") not in (None, "auto"):
            cmd += ["--kv-cache-dtype", settings.get("kv", "fp8")]
        if settings.get("sleep_mode", True):
            cmd.append("--enable-sleep-mode")
        if settings.get("speculative"):  # speed-ups: n-gram (prompt lookup) or a draft model, checked by the model
            import json as _json

            cmd += ["--speculative-config", _json.dumps(settings["speculative"])]
        if settings.get("load_format"):  # speed-ups: runai_streamer reads safetensors with many readers at once
            cmd += ["--load-format", str(settings["load_format"])]
        if dep.get("kind") == "embed":
            cmd += ["--task", "embed"]
        cmd += [str(a) for a in settings.get("extra_args") or []]
        env = {"VLLM_SERVER_DEV_MODE": "1"} if settings.get("sleep_mode", True) else {}
        if sys.platform == "win32":
            # Kernels that compile on first use need ninja (installed in the environment) and nvcc.
            bin_dir = exe.rsplit("/", 1)[0]
            env["PATH"] = f"{bin_dir}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
            env["CUDA_HOME"] = "/usr/local/cuda"
        log_path = paths.logs_dir() / f"{dep['id']}.log"
        if sys.platform == "win32":
            started = wsl.spawn(dep["id"], cmd, log_path, settings, env=env)
            return {"pid": started["pid"], "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path),
                    "extra": {"pidfile": started["pidfile"], "command": cmd}}
        pid = system.spawn(cmd, log_path, env=env)
        return {"pid": pid, "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path), "extra": {"command": cmd}}

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return http_ok(f"{self.base_url(dep, run)}/health")

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        extra = run.get("extra") or {}
        if sys.platform == "win32":
            wsl.stop(dep["id"], extra.get("pidfile"), run.get("pid"), _settings(dep))
        else:
            super().stop(dep, run)

    def sleep_level(self, dep: Dict[str, Any], run: Dict[str, Any]) -> int:
        """Level 1 moves the weights to RAM and wakes fastest; level 2 drops them and reloads from disk. Auto picks level 1
        when RAM has room for the weights (about the model's GPU footprint) with LocalDeploy's reserve left over."""
        wanted = (dep.get("settings") or {}).get("sleep_level", "auto")
        if wanted in (1, 2, "1", "2"):
            return int(wanted)
        from .. import estimator

        machine = estimator.budget()
        free_ram = int(machine.get("ram_available_mb") or 0) - int(machine.get("ram_reserve_mb") or 0)
        weights = int(run.get("vram_mb") or 0)
        return 1 if weights and free_ram > weights * 1.1 else 2

    def sleep(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        resp = loopback.post(f"{self.base_url(dep, run)}/sleep?level={self.sleep_level(dep, run)}", timeout=300)
        if not resp.ok:
            raise EngineError(f"vLLM sleep failed: HTTP {resp.status_code} {resp.text[:200]}")

    def wake(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        resp = loopback.post(f"{self.base_url(dep, run)}/wake_up", timeout=600)
        if not resp.ok:
            raise EngineError(f"vLLM wake failed: HTTP {resp.status_code} {resp.text[:200]}")

    def is_sleeping(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        try:
            return bool(loopback.get(f"{self.base_url(dep, run)}/is_sleeping", timeout=5).json().get("is_sleeping"))
        except (requests.RequestException, ValueError):
            return False


ENGINE = VllmEngine()

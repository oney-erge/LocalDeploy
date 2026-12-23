"""The engine plug-in interface. Each inference engine implements the same small set of
operations so the scheduler, library, proxy and UI never branch on the engine's name."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

import requests

from ...machine import loopback
from .. import system


class EngineError(RuntimeError):
    pass


class Engine:
    name = "base"
    title = "Engine"
    kinds = ("chat",)               # chat | embed | rerank | decision
    managed_process = False         # LocalDeploy starts one process per deployment
    exclusive_default = False       # takes the whole machine (Strata)
    supports_anthropic = False      # serves /v1/messages natively
    takes_repeat_penalty = False    # knows the field of that name, which is not in the OpenAI API
    supports_sleep = False          # can release VRAM without unloading the weights (vLLM)
    default_ttl_minutes = 30
    loads_at_start = True           # False when weights load on the first request (start-time memory means nothing)
    systemone_model = True          # /v1/systemone requests name the model (False: the server hosts one, llama-server)

    # --- discovery -------------------------------------------------------------------------------
    def detect(self) -> Dict[str, Any]:
        """{installed, version, path, notes}. Must be cheap and never change the machine or start anything, so
        ``installed`` is None when finding out would (WSL is off): ``look`` finds out."""
        return {"installed": False}

    def look(self) -> Dict[str, Any]:
        """``detect`` for a person who asked, allowed to start what it has to look in."""
        return self.detect()

    def install(self, job: Any, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        raise EngineError(f"{self.title} cannot be installed from LocalDeploy.")

    # --- model files -----------------------------------------------------------------------------
    def library_items(self) -> List[Dict[str, Any]]:
        """Model files this engine's own store holds (see library.py for the item shape)."""
        return []

    def delete_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        raise EngineError(f"{self.title} cannot delete models.")

    def model_present(self, dep: Dict[str, Any]) -> bool:
        """Whether the deployment's model files are on this machine (True when the engine cannot tell)."""
        return True

    def model_info(self, dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """GGUF summary (gguf.summarize) of the model a deployment runs, when it can be read."""
        return None

    # --- running -----------------------------------------------------------------------------------
    def as_planned(self, dep: Dict[str, Any], placement: str, reserve_mb: int) -> Dict[str, Any]:
        """The deployment for one start whose model does not fit on the GPU, set to what the scheduler planned.
        Engines that place a model by themselves must be told, or they take memory kept free for other programs."""
        return dep

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        """Start the deployment. Returns run fields: pid, port, base_url (the engine's root URL)."""
        raise NotImplementedError

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return False

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        pid = run.get("pid")
        if pid and system.pid_alive(pid):
            system.kill_tree(int(pid))

    def sleep(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        raise EngineError(f"{self.title} cannot sleep.")

    def wake(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        raise EngineError(f"{self.title} cannot sleep.")

    def running(self) -> List[Dict[str, Any]]:
        """Deployments this engine reports as loaded right now, including ones LocalDeploy did not start:
        [{model, vram_mb, ram_mb}]."""
        return []

    def holds(self, dep: Dict[str, Any], loaded: Dict[str, Any]) -> bool:
        """Whether ``loaded``, one entry of running(), is this deployment as it is set up."""
        return str(loaded.get("model")) == str(dep.get("model"))

    def footprint(self, dep: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Optional[int]]:
        """Measured memory of a running deployment when the engine can report it exactly."""
        return {"vram_mb": None, "ram_mb": system.process_rss_mb(run.get("pid"))}

    # --- serving ---------------------------------------------------------------------------------
    def base_url(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return str(run.get("base_url") or f"http://127.0.0.1:{run.get('port')}")

    def upstream_model(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return str(dep.get("served_name") or dep["id"])

    def request_headers(self, dep: Dict[str, Any]) -> Dict[str, str]:
        return {}

    def adapt(self, body: Dict[str, Any], api: str) -> None:
        """Say in this engine's own words what its API would otherwise ignore in a request ("chat" or "messages")."""

    # --- defaults ----------------------------------------------------------------------------------
    def default_settings(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Settings that are on by default for this engine (each can be switched off per deployment)."""
        return {}

    def tune_candidates(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Setting changes worth measuring on this machine: [{name, settings, metric}]."""
        return []


def settings_hash(dep: Dict[str, Any]) -> str:
    """Identifies a deployment's memory-relevant configuration, so measurements are reused only when they still apply."""
    relevant = {k: dep.get(k) for k in ("engine", "model", "context", "kv", "kind", "settings", "tuned")}
    if dep.get("engine") == "ollama":
        from ..ollama_settings import current

        # The server chooses its context, cache and parallelism outside the deployment settings.
        relevant["server"] = current()
    try:  # the engine's own defaults change what runs too, so a new default invalidates old measurements
        from . import get as get_engine

        relevant["defaults"] = get_engine(str(dep.get("engine"))).default_settings(dep, None)
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha1(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:12]


def http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        return loopback.get(url, timeout=timeout).status_code == 200
    except requests.RequestException:
        return False

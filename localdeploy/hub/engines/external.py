"""Servers you run yourself that speak the OpenAI API: LM Studio, Docker Model Runner, TabbyAPI (ExLlama),
llamafile, KoboldCpp and others. LocalDeploy does not start or stop them; it finds them on their usual ports,
lists their models, and lets a name point at one, so clients reach every server through the same gateway."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from .. import system
from .base import Engine, EngineError, http_ok

# Usual loopback addresses of popular local servers (the OpenAI path each one uses).
KNOWN = [
    {"name": "LM Studio", "url": "http://127.0.0.1:1234/v1"},
    {"name": "Docker Model Runner", "url": "http://127.0.0.1:12434/engines/v1"},
    {"name": "TabbyAPI (ExLlama)", "url": "http://127.0.0.1:5000/v1"},
    {"name": "KoboldCpp", "url": "http://127.0.0.1:5001/v1"},
    {"name": "Jan", "url": "http://127.0.0.1:1337/v1"},
    {"name": "llamafile", "url": "http://127.0.0.1:8081/v1"},
]


def _models(url: str, timeout: float = 1.5) -> Optional[List[str]]:
    try:
        resp = requests.get(f"{url}/models", timeout=timeout)
        if not resp.ok:
            return None
        return [m.get("id") for m in resp.json().get("data") or [] if m.get("id")]
    except (requests.RequestException, ValueError):
        return None


def discover() -> List[Dict[str, Any]]:
    """Known servers that answer right now, with their models. Only ports that are open are probed."""
    from ..config import engine_settings

    extra = [{"name": s.get("name", s["url"]), "url": s["url"].rstrip("/")} for s in engine_settings("external").get("servers") or []]
    found = []
    for server in KNOWN + extra:
        port = int(server["url"].split(":")[2].split("/")[0])
        if not system.port_in_use(port):
            continue
        models = _models(server["url"])
        if models is not None:
            found.append({**server, "models": models})
    return found


class ExternalEngine(Engine):
    name = "external"
    title = "Your own OpenAI-compatible server"
    kinds = ("chat", "embed", "rerank")
    managed_process = False
    supports_anthropic = False
    takes_repeat_penalty = True     # passed on as the client sent it; these servers skip fields they do not know
    default_ttl_minutes = 0

    def detect(self) -> Dict[str, Any]:
        servers = discover()
        notes = ", ".join(f"{s['name']} ({len(s['models'])} models)" for s in servers) or "none running now"
        return {"installed": True, "running": bool(servers), "servers": servers, "notes": f"Found: {notes}"}

    def _url(self, dep: Dict[str, Any]) -> str:
        url = str((dep.get("settings") or {}).get("base_url") or "").rstrip("/")
        if not url:
            raise EngineError("An external deployment needs settings.base_url, for example http://127.0.0.1:1234/v1.")
        from ...utils import is_loopback_url

        if not is_loopback_url(url):
            raise EngineError(f"Refusing a non-local server URL: {url}")
        return url

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        url = self._url(dep)
        if _models(url, timeout=5) is None:
            raise EngineError(f"Nothing answers at {url}. Start that server first; LocalDeploy does not manage it.")
        return {"pid": None, "port": None, "base_url": url}

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return http_ok(f"{self._url(dep)}/models")

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        return None  # someone else runs it

    def base_url(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        # The proxy appends /v1/...; external servers are configured with their OpenAI base path.
        url = self._url(dep)
        return url[: -len("/v1")] if url.endswith("/v1") else url.replace("/engines/v1", "/engines")

    def upstream_model(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return str(dep["model"])

    def request_headers(self, dep: Dict[str, Any]) -> Dict[str, str]:
        if dep.get("source") != "profile":
            return {}
        from ..config import load_profiles  # its key is read when needed, so no list of deployments can show it

        key = str((load_profiles().get(str(dep.get("profile_name"))) or {}).get("api_key") or "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def model_present(self, dep: Dict[str, Any]) -> bool:
        return True


ENGINE = ExternalEngine()

from __future__ import annotations

import threading
import time
from typing import Any, Dict

import requests

from ..machine import loopback
from ..utils import (
    is_loopback_url,
    strip_trailing_slash,
)


#: How long /health trusts a look at llama.cpp. A port nobody listens on is refused at once on Linux and macOS but takes about two
#: seconds on Windows, and /health looked every call (see ollama_models_cached for the same reason).
LLAMA_PROBE_TTL_SECONDS = 10.0
_probe_lock = threading.Lock()
_probe_cache: Dict[str, "tuple[float, Dict[str, Any]]"] = {}


def llama_health_cached(base_url: str) -> Dict[str, Any]:
    now = time.monotonic()
    with _probe_lock:
        cached = _probe_cache.get(base_url)
        if cached is not None and now - cached[0] < LLAMA_PROBE_TTL_SECONDS:
            return cached[1]
    result = llama_health(base_url)
    with _probe_lock:
        _probe_cache[base_url] = (time.monotonic(), result)
    return result


def llama_health(base_url: str) -> Dict[str, Any]:
    if not is_loopback_url(base_url):
        return {"reachable": False, "error": f"Refusing non-local llama.cpp URL: {base_url}"}
    base_url = strip_trailing_slash(base_url)
    for path in ("/health", "/v1/models"):
        try:
            response = loopback.get(f"{base_url}{path}", timeout=(0.5, 2))
            if response.ok:
                return {"reachable": True, "endpoint": f"{base_url}{path}"}
        except requests.ConnectionError:
            return {"reachable": False, "error": f"llama.cpp is not reachable at {base_url}."}
        except requests.Timeout:
            return {"reachable": False, "error": f"llama.cpp health check timed out at {base_url}."}
    return {"reachable": False, "error": f"llama.cpp did not answer /health or /v1/models at {base_url}."}

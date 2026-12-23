from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from ..machine import loopback
from ..utils import BackendCallError, get_backend_base_url


def _headers(profile: Dict[str, Any]) -> Dict[str, str]:
    token = str(profile.get("api_key") or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _error(response: requests.Response, provider: str) -> str:
    body = response.text.strip()
    try:
        data = response.json()
        error = data.get("error")
        if isinstance(error, dict):
            body = str(error.get("message") or body)
        elif error:
            body = str(error)
    except Exception:
        pass
    return f"{provider} request failed with HTTP {response.status_code}. Details: {body[:1000]}"


def embed_openai_compatible(
    profile: Dict[str, Any], backend: str, model: str, inputs: List[str], timeout: int
) -> Dict[str, Any]:
    base_url = get_backend_base_url(profile, backend)
    if backend == "llamacpp" and model.lower().endswith(".gguf"):
        model = Path(model).stem
    try:
        response = loopback.post(
            f"{base_url}/v1/embeddings",
            json={"model": model, "input": inputs, "encoding_format": "float"},
            headers=_headers(profile),
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise BackendCallError(f"{backend} embedding request timed out after {timeout} seconds.") from exc
    except requests.ConnectionError as exc:
        raise BackendCallError(f"{backend} is not reachable at {base_url}.") from exc
    if not response.ok:
        raise BackendCallError(_error(response, backend))
    data = response.json()
    rows = sorted(data.get("data") or [], key=lambda item: int(item.get("index", 0)))
    return {"embeddings": [item.get("embedding") or [] for item in rows], "usage": data.get("usage") or {}}


def list_openai_models(
    base_url: str, provider: str, headers: Optional[Dict[str, str]] = None
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        response = loopback.get(f"{base_url.rstrip('/')}/v1/models", headers=headers or {}, timeout=3)
    except (requests.ConnectionError, requests.Timeout):
        return [], f"{provider} is not reachable at {base_url}."
    if not response.ok:
        return [], _error(response, provider)
    try:
        return [item for item in response.json().get("data", []) if item.get("id")], None
    except Exception as exc:
        return [], f"{provider} returned invalid model inventory: {exc}"

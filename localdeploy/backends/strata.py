"""Strata adapter: Strata serves an OpenAI/Anthropic-compatible API on loopback.

Everything here talks to an already-running Strata server. Starting, stopping
and installing it lives in ``localdeploy.strata`` (control plane). Like the other
backends, only loopback URLs are ever contacted.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from ..machine import loopback
from ..utils import BackendCallError, get_backend_base_url, is_loopback_url, strip_trailing_slash

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
# Strata's /health answers while the model is still loading; these words mean "not yet".
_NOT_READY_WORDS = {"loading", "starting", "unloaded", "initializing", "initialising", "warming", "error", "failed"}


def api_key(profile: Optional[Dict[str, Any]] = None) -> str:
    """Optional bearer key. Strata is keyless on loopback unless it was started with one."""
    env_name = str((profile or {}).get("api_key_env") or "STRATA_API_KEY")
    return (os.getenv(env_name) or "").strip()


def auth_headers(profile: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    key = api_key(profile)
    return {"Authorization": f"Bearer {key}"} if key else {}


def _body(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text.strip()


def _looks_ready(body: Any) -> bool:
    if isinstance(body, dict):
        for key in ("status", "state"):
            value = body.get(key)
            if isinstance(value, str) and value.strip().lower() in _NOT_READY_WORDS:
                return False
        for key in ("loaded", "model_loaded", "ready"):
            if key in body and body[key] is False:
                return False
    return True


def strata_health(base_url: str, profile: Optional[Dict[str, Any]] = None, timeout: float = 2.0) -> Dict[str, Any]:
    """Cheap liveness probe. ``reachable``: something answers; ``ready``: the model can take requests."""
    if not is_loopback_url(base_url):
        return {"reachable": False, "ready": False, "error": f"Refusing non-local Strata URL: {base_url}"}
    base = strip_trailing_slash(base_url)
    try:
        response = loopback.get(f"{base}/health", headers=auth_headers(profile), timeout=timeout)
    except requests.ConnectionError:
        return {"reachable": False, "ready": False, "error": f"Strata is not running at {base}."}
    except requests.Timeout:
        return {"reachable": True, "ready": False, "error": f"Strata did not answer /health within {timeout:g}s (still loading?)."}
    body = _body(response)
    return {
        "reachable": True,
        "ready": bool(response.ok and _looks_ready(body)),
        "status_code": response.status_code,
        "health": body,
    }


_health_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_health_lock = threading.Lock()
HEALTH_TTL_SECONDS = 10.0


def strata_health_cached(base_url: str) -> Dict[str, Any]:
    """``strata_health`` remembered for a few seconds per address, so /health stays fast while nothing answers."""
    now = time.monotonic()
    with _health_lock:
        cached = _health_cache.get(base_url)
        if cached is not None and now - cached[0] < HEALTH_TTL_SECONDS:
            return cached[1]
    result = strata_health(base_url)
    with _health_lock:
        _health_cache[base_url] = (time.monotonic(), result)
    return result


def strata_models(base_url: str, profile: Optional[Dict[str, Any]] = None, timeout: float = 3.0) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The loaded model(s) as Strata lists them (``/v1/models`` carries the context limit too)."""
    if not is_loopback_url(base_url):
        return [], f"Refusing non-local Strata URL: {base_url}"
    base = strip_trailing_slash(base_url)
    try:
        response = loopback.get(f"{base}/v1/models", headers=auth_headers(profile), timeout=timeout)
        response.raise_for_status()
        data = response.json().get("data", [])
    except requests.ConnectionError:
        return [], f"Strata is not running at {base}."
    except Exception as exc:  # noqa: BLE001 - surface any parse/HTTP problem as text
        return [], str(exc)
    return [item for item in data if isinstance(item, dict)], None


def served_model_id(base_url: str, profile: Optional[Dict[str, Any]] = None) -> Optional[str]:
    models, _ = strata_models(base_url, profile)
    return str(models[0].get("id")) if models and models[0].get("id") else None


def fetch_json(base_url: str, path: str, profile: Optional[Dict[str, Any]] = None, timeout: float = 3.0) -> Optional[Any]:
    """GET a Strata JSON endpoint (/metrics, /status, /slots, /props). None when unavailable."""
    if not is_loopback_url(base_url):
        return None
    try:
        response = loopback.get(f"{strip_trailing_slash(base_url)}{path}", headers=auth_headers(profile), timeout=timeout)
        if not response.ok:
            return None
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def strata_error_message(response: requests.Response) -> str:
    body = _body(response)
    message = body
    if isinstance(body, dict):
        error = body.get("error")
        message = (error.get("message") if isinstance(error, dict) else error) or body.get("message") or body
    text = str(message)
    lowered = text.lower()
    if any(term in lowered for term in ("context length", "context window", "context size", "too long", "exceed")):
        return f"Strata rejected the request: it does not fit the context window. Details: {text}"
    if "out of memory" in lowered or "cuda" in lowered:
        return f"Strata reported a GPU memory failure. Lower the context or free VRAM. Details: {text}"
    return f"Strata request failed with HTTP {response.status_code}. Details: {text}"


def _mime_for_b64(data: str) -> str:
    try:
        head = base64.b64decode(data[:32] + "=" * (-len(data[:32]) % 4))
    except Exception:  # noqa: BLE001
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def reasoning_fields(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Map the profile's reasoning policy onto Strata's request fields.

    ``think`` False -> answer at once; a named ``reasoning_effort`` -> that level;
    otherwise nothing is sent and the model keeps its own default (thinking on).
    """
    fields: Dict[str, Any] = {}
    if profile.get("think") is False:
        fields["reasoning_effort"] = "none"
    elif profile.get("reasoning_effort"):
        fields["reasoning_effort"] = str(profile["reasoning_effort"])
    if profile.get("reasoning_budget_tokens"):
        fields["reasoning_budget_tokens"] = int(profile["reasoning_budget_tokens"])
    return fields


def build_payload(prepared: Dict[str, Any], stream: bool = False) -> Dict[str, Any]:
    profile = prepared["profile"]
    messages: List[Dict[str, Any]] = []
    if prepared.get("system_prompt"):
        messages.append({"role": "system", "content": prepared["system_prompt"]})
    images = prepared.get("images_base64") or []
    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prepared["prompt"]}]
        for image in images:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{_mime_for_b64(image)};base64,{image}"}})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": prepared["prompt"]})
    payload: Dict[str, Any] = {
        "model": str(prepared.get("model") or profile.get("model_id") or "strata"),
        "messages": messages,
        "max_tokens": prepared["max_output_tokens_used"],
        "stream": stream,
    }
    for key in ("temperature", "top_p"):
        if prepared.get(key) is not None:
            payload[key] = prepared[key]
    if prepared.get("response_format"):
        payload["response_format"] = prepared["response_format"]
    payload.update(reasoning_fields(profile))
    # A thinking model can spend a small output budget before it writes the answer. Keep thinking on, but ask for
    # the lowest effort when the caller allowed fewer than 2048 tokens and the profile named no level of its own.
    if "reasoning_effort" not in payload and profile.get("think") is not False and int(prepared["max_output_tokens_used"]) < 2048:
        payload["reasoning_effort"] = "low"
        prepared["warning"] = (str(prepared.get("warning") or "") + " Reasoning effort lowered to 'low' because the output limit is under 2048 tokens.").strip()
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def call_strata(prepared: Dict[str, Any]) -> str:
    """One non-streaming chat turn. Reasoning stays out of the returned text; usage lands in prepared['usage']."""
    profile = prepared["profile"]
    base_url = get_backend_base_url(profile, "strata")
    try:
        response = requests.post(
            f"{base_url}/v1/chat/completions",
            json=build_payload(prepared),
            headers=auth_headers(profile),
            timeout=prepared["timeout_seconds"],
        )
    except requests.Timeout as exc:
        raise BackendCallError(
            f"Strata request timed out after {prepared['timeout_seconds']} seconds. Lower the output limit, or raise the profile's timeout_seconds."
        ) from exc
    except requests.ConnectionError as exc:
        raise BackendCallError(
            f"Strata is not running at {base_url}. Deploy a Strata profile from the Setup tab (or POST /strata/deploy)."
        ) from exc
    if not response.ok:
        raise BackendCallError(strata_error_message(response))
    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise BackendCallError(f"Strata returned an unexpected response: {response.text[:500]}") from exc
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prepared["usage"] = usage
    content = str(message.get("content") or "")
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not content.strip() and reasoning:
        tokens = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or usage.get("completion_tokens")
        raise BackendCallError(
            f"Strata used the whole output budget thinking ({tokens} tokens) and gave no answer. "
            "Raise max_output_tokens, or set the profile's reasoning_effort to a lower level (or think=false)."
        )
    return content


def iter_sse(response: requests.Response) -> Iterator[Dict[str, Any]]:
    """Yield decoded ``data:`` JSON events from an OpenAI-style SSE stream; stop at [DONE]."""
    for raw in response.iter_lines(decode_unicode=False):
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue  # comments / keep-alives (": keep-alive")
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event

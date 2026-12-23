"""Routes for deployment manifests (hub/manifest.py) and for the snippets that connect an app.

POST /system/manifest/export, /validate and /recreate: write a deployment down, see what is different on this computer,
and set it up here as a background job. GET /system/integration-snippets: what to paste into Open WebUI's, Continue's or
another app's settings, or into code."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import requests
import yaml
from fastapi import APIRouter, Request
from pydantic import BaseModel

from .. import jobs
from ..hub import manifest
from ..hub.engines import EngineError

router = APIRouter()


class ManifestExportRequest(BaseModel):
    profile: str  # a deployment's or a profile's id


@router.post("/system/manifest/export")
def manifest_export(req: ManifestExportRequest) -> Dict[str, Any]:
    try:
        written = manifest.export(req.profile)
    except (EngineError, OSError) as exc:
        return {"success": False, "error": str(exc)}
    return {"success": True, "manifest": written, "yaml": yaml.safe_dump(written, sort_keys=False), "json": json.dumps(written, indent=2)}


class ManifestRequest(BaseModel):
    manifest: Dict[str, Any]


@router.post("/system/manifest/validate")
def manifest_validate(req: ManifestRequest) -> Dict[str, Any]:
    try:
        return {"success": True, **manifest.check(req.manifest)}
    except (EngineError, ValueError, requests.RequestException) as exc:
        return {"success": False, "error": str(exc)}


@router.post("/system/manifest/recreate")
def manifest_recreate(req: ManifestRequest) -> Dict[str, Any]:
    """Set the deployment up here, as a job: follow it at ``/hub/jobs/{id}``."""
    if (busy := jobs.active("manifest")):
        return {"success": False, "error": f"Already running: {busy.label}", "job": busy.to_dict()}
    model = (req.manifest.get("model") or {}) if isinstance(req.manifest, dict) else {}
    label = f"Recreate {model.get('ref') or model.get('name') or 'a deployment'}"
    return {"success": True, "job": jobs.submit("manifest", label, lambda job: manifest.recreate(job, req.manifest)).to_dict()}


# --- integration snippets ------------------------------------------------------

_INTEGRATIONS = ["anythingllm", "continue", "cline", "curl", "python", "javascript", "docker-compose"]


def _api_base(request_host: Optional[str] = None) -> str:
    from ..utils import api_client_base_url

    return api_client_base_url()


def _integration_snippet(kind: str, base_url: str, model_id: str, context: int, has_token: bool) -> Dict[str, str]:
    v1 = f"{base_url}/v1"
    api_key_line = "YOUR_API_TOKEN" if has_token else "not-needed"
    if kind == "anythingllm":
        return {
            "label": "AnythingLLM",
            "snippet": f"LLM Provider: Generic OpenAI\nBase URL: {v1}\nAPI Key: {api_key_line}\nChat Model: {model_id}\nMax tokens: {context}",
        }
    if kind == "continue":
        return {
            "label": "Continue (VS Code)",
            "snippet": (
                'Add to ~/.continue/config.yaml under models:\n'
                '- name: "' + model_id + '"\n  provider: openai\n  model: "' + model_id + '"\n'
                '  apiBase: "' + v1 + '"\n  apiKey: "' + api_key_line + '"\n  roles: [chat, edit, apply]'
            ),
        }
    if kind == "cline":
        return {
            "label": "Cline",
            "snippet": f"API Provider: OpenAI Compatible\nBase URL: {v1}\nAPI Key: {api_key_line}\nModel ID: {model_id}",
        }
    if kind == "curl":
        token_flag = ' -H "X-API-Token: YOUR_API_TOKEN"' if has_token else ""
        return {
            "label": "curl",
            "snippet": (
                f'curl {base_url}/v1/chat/completions{token_flag} \\\n'
                f'  -H "Content-Type: application/json" \\\n'
                f'  -d \'{{"model": "{model_id}", "messages": [{{"role": "user", "content": "Hello"}}]}}\''
            ),
        }
    if kind == "python":
        return {
            "label": "Python (openai SDK)",
            "snippet": (
                "from openai import OpenAI\n"
                f'client = OpenAI(base_url="{v1}", api_key="{api_key_line}")\n'
                f'resp = client.chat.completions.create(model="{model_id}", messages=[{{"role": "user", "content": "Hello"}}])\n'
                "print(resp.choices[0].message.content)"
            ),
        }
    if kind == "javascript":
        return {
            "label": "JavaScript (openai SDK)",
            "snippet": (
                "import OpenAI from \"openai\";\n"
                f'const client = new OpenAI({{ baseURL: "{v1}", apiKey: "{api_key_line}" }});\n'
                f'const resp = await client.chat.completions.create({{ model: "{model_id}", messages: [{{ role: "user", content: "Hello" }}] }});\n'
                "console.log(resp.choices[0].message.content);"
            ),
        }
    if kind == "docker-compose":
        return {
            "label": "Docker Compose (external service)",
            "snippet": (
                "# A container cannot reach the host's loopback address directly.\n"
                "# Configure an accessible gateway address for your Docker network.\n"
                "services:\n  my-app:\n    environment:\n"
                f'      - OPENAI_BASE_URL=http://YOUR_GATEWAY_HOST:PORT/v1\n      - OPENAI_API_KEY={api_key_line}\n'
                f'      - OPENAI_MODEL={model_id}\n'
                "    # Configure network access to the gateway for this service."
            ),
        }
    return {"label": kind, "snippet": ""}


@router.get("/system/integration-snippets")
def integration_snippets(request: Request, model: str, context: int = 8192) -> Dict[str, Any]:
    from ..utils import api_token, is_loopback_url

    requested_base = str(request.base_url).rstrip("/")
    base_url = requested_base if is_loopback_url(requested_base) else _api_base()
    has_token = bool(api_token())
    cards = [_integration_snippet(kind, base_url, model, context, has_token) for kind in _INTEGRATIONS]
    return {
        "success": True,
        "base_url": base_url,
        "model": model,
        "context": context,
        "cards": cards,
    }

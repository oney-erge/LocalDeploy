from __future__ import annotations

import base64
import codecs
import hmac
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import localdeploy
from localdeploy.backends import decision
from localdeploy.backends import llamacpp_managed
from localdeploy.backends.llamacpp import call_llamacpp, llama_health_cached
from localdeploy.backends.ollama import (
    call_ollama_detailed,
    embed_ollama,
    encode_embedding_base64,
    ollama_models,
    ollama_models_cached,
    stream_ollama_events,
)
from localdeploy.backends.openai_compatible import (
    call_openai_compatible,
    embed_openai_compatible,
    stream_openai_compatible,
)
from localdeploy.backends.strata import call_strata, strata_health_cached
from localdeploy.streaming import ClosingStreamingResponse, aclose_quietly
from localdeploy.utils import (
    BackendCallError,
    api_token,
    app_home,
    enable_strata,
    enable_web_ui,
    env_bool,
    env_float,
    env_int,
    get_backend_base_url,
    model_dump_compat,
    model_validate_compat,
    require_gpu_only,
    web_dir,
)


# The repo root in a source checkout (this file is localdeploy/server.py).
APP_DIR = Path(__file__).resolve().parents[1]
# Runtime state (.env, config.json, logs/, reports/) lives in the app home:
# the repo root for a source checkout, ~/.localdeploy for pip installs.
APP_HOME = app_home()
load_dotenv(APP_HOME / ".env")

SUPPORTED_BACKENDS = {"ollama", "llamacpp", "strata", "lmstudio", "vllm", "docker", "openai", decision.DECISION_BACKEND}


class ChatRequest(BaseModel):
    profile: Optional[str] = None
    model: Optional[str] = None
    backend: Optional[str] = None
    # Ollama keep-alive for this request (e.g. "5m", "1h", "-1" = until unloaded).
    keep_alive: Optional[str] = None
    prompt: str = ""
    system_prompt: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    max_output_tokens: Optional[int] = None
    context_limit: Optional[int] = None
    safe_mode: bool = True
    allow_clamp: bool = False
    timeout_seconds: Optional[int] = None
    # Advanced: pin GPU layers for this request (0 = force CPU, large = force GPU).
    # Threaded into the Ollama options so a CPU/GPU benchmark measures the device it
    # asked for instead of letting Ollama silently re-place the model.
    num_gpu: Optional[int] = None
    # Passed to backends that support grammar/schema-constrained generation.
    # Native and OpenAI-compatible callers use the same response-format shape.
    response_format: Optional[Dict[str, Any]] = None
    messages: Optional[List[Dict[str, Any]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None


class VisionRequest(ChatRequest):
    images_base64: Optional[List[str]] = None


class BenchmarkRequest(ChatRequest):
    all_profiles: bool = False
    prompts: Optional[List[str]] = None
    image_path: Optional[str] = None
    images_base64: Optional[List[str]] = None


class EstimateRequest(VisionRequest):
    pass


class OpenAIChatMessage(BaseModel):
    model_config = {"extra": "allow"}  # keep fields such as reasoning_content when a client echoes history back

    role: str
    content: Any = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class OpenAIChatCompletionRequest(BaseModel):
    # Unknown fields (reasoning_effort, top_k, stop, parallel_tool_calls, ...) are kept so Strata-backed
    # profiles can be served by a transparent proxy; other backends simply ignore them.
    model_config = {"extra": "allow"}

    model: str = Field(default="gemma3_4b_ollama_safe")
    messages: List[OpenAIChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stream: bool = False
    response_format: Optional[Dict[str, Any]] = None
    profile: Optional[str] = None
    keep_alive: Optional[str] = None
    context_limit: Optional[int] = None
    safe_mode: bool = True
    allow_clamp: bool = False
    timeout_seconds: Optional[int] = None
    repeat_penalty: Optional[float] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    parallel_tool_calls: Optional[bool] = None
    stream_options: Optional[Dict[str, Any]] = None


class OpenAIEmbeddingRequest(BaseModel):
    input: Any
    model: str
    encoding_format: str = "float"
    dimensions: Optional[int] = None
    user: Optional[str] = None


class SystemOneRequest(BaseModel):
    """Typed questions about one piece of text, answered by a decision model."""

    state: Any = None
    questions: Dict[str, Any]
    model: Optional[str] = None
    profile: Optional[str] = None


class OpenAIResponseRequest(BaseModel):
    model: str
    input: Any
    instructions: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stream: bool = False
    profile: Optional[str] = None


class LocalLLMResponse(BaseModel):
    success: bool
    backend: Optional[str] = None
    profile: Optional[str] = None
    model: Optional[str] = None
    response: Optional[Any] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    metrics: Optional[Dict[str, Any]] = None
    elapsed_seconds: float = 0.0
    estimated_prompt_chars: int = 0
    estimated_prompt_tokens: int = 0
    context_limit_used: Optional[int] = None
    max_output_tokens_used: Optional[int] = None
    warning: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None  # backend-reported token counts when available (Strata)


def get_config_path() -> Path:
    configured = os.getenv("CONFIG_PATH", "config.json")
    path = Path(configured)
    if not path.is_absolute():
        path = APP_HOME / path
    return path


def load_config() -> Dict[str, Any]:
    """Load the live config, or a minimal empty one when none exists yet.

    A fresh clone deliberately starts with zero profiles: config.json mirrors
    what the user actually has, and pulling a model auto-creates its profile.
    (config.example.json is documentation/reference only - falling back to it
    here would show a dozen models the user never pulled.)
    """
    path = get_config_path()
    if not path.exists():
        return {
            "version": 1,
            "default_profile": None,
            "global_defaults": {"safe_mode": True, "stream": False, "require_gpu_only": False},
            "profiles": {},
        }
    # utf-8-sig: a file saved with a byte-order mark (Windows PowerShell 5.1, Notepad) reads the same.
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def get_global_limits() -> Dict[str, Any]:
    return {
        "max_prompt_chars": env_int("GLOBAL_MAX_PROMPT_CHARS", 20000),
        # The size of a `response_format` JSON schema. The backend enforces it while the model writes (llama.cpp builds a
        # grammar from it, Ollama takes it as `format`), so it is not prompt text and has its own, larger bound.
        "max_response_schema_chars": env_int("GLOBAL_MAX_RESPONSE_SCHEMA_CHARS", 400000),
        "max_output_tokens": env_int("GLOBAL_MAX_OUTPUT_TOKENS", 2048),
        # Per-profile limits still default to one for existing profiles. This is
        # only the hard server ceiling, allowing qualified vision profiles to opt
        # into evidence bundles without weakening legacy 8 GB defaults.
        "max_images": env_int("GLOBAL_MAX_IMAGES", 8),
        "max_image_mb": env_float("GLOBAL_MAX_IMAGE_MB", 10.0),
        "request_timeout_seconds": env_int("REQUEST_TIMEOUT_SECONDS", 180),
        "slow_response_seconds": env_int("SLOW_RESPONSE_SECONDS", 60),
    }


def profile_warning(profile: Dict[str, Any]) -> Optional[str]:
    recommended = profile.get("recommended_for_8gb_vram")
    notes = str(profile.get("notes", "")).lower()
    name = profile.get("name", "selected profile")
    if recommended == "experimental" or "experimental" in notes:
        return f"{name} is experimental on 8 GB VRAM; benchmark stability before relying on it."
    if recommended == "fallback":
        return f"{name} is a fallback profile and may be much slower due to partial CPU offload."
    if recommended is False:
        return f"{name} is not the recommended 8 GB VRAM default; use safe mode and conservative context."
    return None


def estimate_tokens_from_chars(char_count: int) -> int:
    return max(1, math.ceil(char_count / 4))


def normalize_images(images: Optional[Any]) -> List[str]:
    if images is None:
        return []
    if isinstance(images, str):
        return [images]
    return [str(item) for item in images if item is not None]


def extract_openai_content(content: Any) -> Tuple[str, List[str]]:
    if isinstance(content, str):
        return content, []

    if not isinstance(content, list):
        return str(content), []

    text_parts: List[str] = []
    images: List[str] = []
    for item in content:
        if isinstance(item, str):
            text_parts.append(item)
            continue
        if not isinstance(item, dict):
            text_parts.append(str(item))
            continue

        item_type = item.get("type")
        if item_type == "text":
            text_parts.append(str(item.get("text", "")))
        elif item_type == "image_url":
            image_url = item.get("image_url")
            if isinstance(image_url, dict):
                url = str(image_url.get("url", ""))
            else:
                url = str(image_url or "")
            if url.startswith("data:") and "," in url:
                images.append(url)
        elif item_type == "input_text":
            text_parts.append(str(item.get("text", "")))
        elif item_type == "input_image":
            image_value = str(item.get("image_url") or item.get("image_base64") or "")
            if image_value:
                images.append(image_value)

    return "\n".join(part for part in text_parts if part), images


def clean_base64_image(value: str) -> str:
    cleaned = "".join(str(value).split())
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    return cleaned


def decoded_image_size_bytes(value: str) -> int:
    cleaned = clean_base64_image(value)
    try:
        return len(base64.b64decode(cleaned, validate=True))
    except Exception as exc:
        raise ValueError("Image input is not valid base64.") from exc


def clamp_or_error(
    requested: int,
    allowed: int,
    field_name: str,
    allow_clamp: bool,
    errors: List[str],
) -> int:
    if requested <= 0:
        errors.append(f"{field_name} must be greater than zero.")
        return requested
    if requested > allowed:
        if allow_clamp:
            return allowed
        errors.append(f"{field_name} {requested} exceeds configured limit {allowed}. Set allow_clamp=true to clamp safely.")
    return requested


def llamacpp_enabled() -> bool:
    """On when LocalDeploy's llama.cpp is installed, unless ENABLE_LLAMA_CPP says otherwise."""
    if os.getenv("ENABLE_LLAMA_CPP") is not None:
        return env_bool("ENABLE_LLAMA_CPP", False)
    try:
        from localdeploy.hub.engines.llamacpp import find_server

        return find_server() is not None
    except Exception:  # noqa: BLE001
        return False


def resolve_profile(
    config: Dict[str, Any],
    request_data: Dict[str, Any],
    require_enabled: bool = True,
) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    profiles = config.get("profiles", {})
    if not profiles:
        return None, None, (
            "No model profiles configured yet. Pull a model first (UI → Get a model, "
            "or POST /models/pull) - a profile is created automatically."
        )
    profile_name = (
        request_data.get("profile")
        or os.getenv("DEFAULT_MODEL_PROFILE")
        or config.get("default_profile")
        or "gemma3_4b_ollama_safe"
    )
    if profile_name not in profiles:
        return None, None, f"Unknown profile '{profile_name}'. Check config.json."

    profile = dict(profiles[profile_name])
    profile["name"] = profile.get("name") or profile_name

    if require_enabled and not profile.get("enabled", False):
        return profile_name, profile, f"Profile '{profile_name}' is disabled in config.json."

    requested_backend = request_data.get("backend")
    if requested_backend:
        original_backend = str(profile.get("backend") or "ollama").strip().lower()
        backend = str(requested_backend).strip().lower()
        if backend not in SUPPORTED_BACKENDS:
            return profile_name, profile, f"backend must be one of: {', '.join(sorted(SUPPORTED_BACKENDS))}."
        profile["backend"] = backend
        if backend != original_backend:
            profile.pop("base_url", None)

    requested_model = request_data.get("model")
    if requested_model:
        profile["model_id"] = str(requested_model)

    backend = str(profile.get("backend", "")).lower()
    if backend not in SUPPORTED_BACKENDS:
        return profile_name, profile, f"Unsupported backend '{backend}' in profile '{profile_name}'."

    if require_gpu_only() and backend == decision.DECISION_BACKEND:
        if str(profile.get("device") or "auto").lower() != "cuda":
            return profile_name, profile, (
                f"GPU-only mode is enabled, but decision profile '{profile_name}' does not set device to 'cuda'."
            )
    elif require_gpu_only():
        gpu_layers = str(profile.get("gpu_layers") or "").strip().lower()
        if backend == "strata":
            return profile_name, profile, "GPU-only mode is enabled; Strata splits models across GPU, RAM and SSD, so it is refused."
        if backend != "llamacpp":
            return profile_name, profile, (
                f"GPU-only mode is enabled, but profile '{profile_name}' uses backend '{backend}'. "
                "Select a llama.cpp profile with gpu_layers=all."
            )
        if gpu_layers != "all":
            return profile_name, profile, (
                f"GPU-only mode is enabled, but profile '{profile_name}' has gpu_layers={profile.get('gpu_layers')!r}. "
                "Set gpu_layers to 'all' so startup fails instead of falling back to CPU."
            )

    if backend == "strata" and not enable_strata():
        return profile_name, profile, "Strata backend is disabled. Set ENABLE_STRATA=true."

    if backend == "llamacpp" and not llamacpp_enabled():
        return (
            profile_name,
            profile,
            "llama.cpp backend is disabled. Install llama.cpp from Settings → Engines (or set ENABLE_LLAMA_CPP=true).",
        )

    if backend != decision.DECISION_BACKEND:  # decision models run in-process; the HTTP adapter checks its own URL
        try:
            profile["base_url"] = get_backend_base_url(profile, backend)
        except BackendCallError as exc:
            return profile_name, profile, str(exc)

    return profile_name, profile, None


def profile_for_openai_model(config: Dict[str, Any], model_name: str) -> Tuple[str, Optional[str]]:
    profiles = config.get("profiles", {})
    if model_name in profiles:
        return model_name, None

    for profile_name, profile in profiles.items():
        if str(profile.get("model_id")) == model_name:
            return profile_name, None

    default_profile = (
        os.getenv("DEFAULT_MODEL_PROFILE")
        or config.get("default_profile")
        or "gemma3_4b_ollama_safe"
    )
    return default_profile, model_name


def openai_request_to_local_payload(request_model: OpenAIChatCompletionRequest) -> Tuple[Dict[str, Any], bool]:
    config = load_config()
    requested_profile, model_override = profile_for_openai_model(config, request_model.profile or request_model.model)
    system_parts: List[str] = []
    conversation_parts: List[str] = []
    images: List[str] = []

    for message in request_model.messages:
        role = message.role.lower()
        text, message_images = extract_openai_content(message.content)
        images.extend(message_images)
        if role == "system":
            if text:
                system_parts.append(text)
        else:
            if text:
                conversation_parts.append(f"{role}: {text}" if role != "user" else text)

    prompt = "\n\n".join(conversation_parts).strip()
    if request_model.response_format:
        prompt = f"{prompt}\n\n{response_format_instruction(request_model.response_format)}".strip()

    payload: Dict[str, Any] = {
        "profile": requested_profile,
        "prompt": prompt,
        "system_prompt": "\n\n".join(system_parts).strip() or None,
        "temperature": request_model.temperature,
        "top_p": request_model.top_p,
        "repeat_penalty": request_model.repeat_penalty,
        "max_output_tokens": request_model.max_tokens or request_model.max_completion_tokens,
        "context_limit": request_model.context_limit,
        "safe_mode": request_model.safe_mode,
        "allow_clamp": request_model.allow_clamp,
        "timeout_seconds": request_model.timeout_seconds,
        "response_format": request_model.response_format,
        "keep_alive": request_model.keep_alive,
        "messages": [model_dump_compat(message) for message in request_model.messages],
        "tools": request_model.tools,
        "tool_choice": request_model.tool_choice,
    }
    if model_override:
        payload["model"] = model_override
    if images:
        payload["images_base64"] = images
    template = (request_model.model_extra or {}).get("chat_template_kwargs")
    if isinstance(template, dict) and isinstance(template.get("enable_thinking"), bool):
        payload["think"] = template["enable_thinking"]
    return payload, bool(images)


def response_format_instruction(response_format: Dict[str, Any]) -> str:
    format_type = response_format.get("type")
    if format_type == "json_schema":
        json_schema = response_format.get("json_schema") or {}
        schema = json_schema.get("schema") or {}
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        property_lines = []
        for key, details in properties.items():
            if isinstance(details, dict):
                value_type = details.get("type", "value")
                description = details.get("description")
                suffix = f" - {description}" if description else ""
                property_lines.append(f"- {key}: {value_type}{suffix}")
            else:
                property_lines.append(f"- {key}")
        return (
            "Return only valid JSON. Do not use markdown or code fences. "
            "Return a data object that conforms to this schema; do not return the schema itself. "
            f"Required keys: {', '.join(required) if required else 'use the schema properties'}. "
            f"Properties:\n{chr(10).join(property_lines) if property_lines else json.dumps(properties, ensure_ascii=False)}"
        )
    if format_type == "json_object":
        return "Return only one valid JSON object. Do not use markdown or code fences."
    return (
        "Return only valid JSON when possible. Do not use markdown or code fences. "
        f"Response format request: {json.dumps(response_format, ensure_ascii=False)}"
    )


def prepare_request(
    kind: str,
    request_data: Dict[str, Any],
    require_enabled: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    config = load_config()
    limits = get_global_limits()
    errors: List[str] = []

    model_cls = VisionRequest if kind == "vision" else ChatRequest
    if kind == "benchmark":
        model_cls = BenchmarkRequest
    if kind == "estimate":
        model_cls = EstimateRequest

    try:
        request_model = model_validate_compat(model_cls, request_data)
    except Exception as exc:
        return None, make_error_response(error=f"Invalid request schema: {exc}")

    data = model_dump_compat(request_model)
    data["images_base64"] = normalize_images(data.get("images_base64"))
    profile_name, profile, profile_error = resolve_profile(config, data, require_enabled=require_enabled)
    if profile_error:
        return None, make_error_response(
            error=profile_error,
            backend=profile.get("backend") if profile else data.get("backend"),
            profile=profile_name,
            model=profile.get("model_id") if profile else data.get("model"),
            warning=profile_warning(profile) if profile else None,
        )

    if profile is None:
        return None, make_error_response(error="Profile resolution returned no profile.")
    backend = str(profile.get("backend")).lower()
    if backend == decision.DECISION_BACKEND:
        return None, make_error_response(
            error=(
                f"Invalid request: profile '{profile_name}' is a decision model. It answers typed questions at "
                "POST /v1/systemone and does not generate text."
            ),
            backend=backend,
            profile=profile_name,
            model=profile.get("model_id"),
        )
    prompt = data.get("prompt") or ""
    system_prompt = data.get("system_prompt") or ""
    response_format = data.get("response_format")
    response_format_chars = len(json.dumps(response_format, ensure_ascii=False)) if response_format else 0
    # The schema is enforced by the backend, not read by the model, so it does not count as prompt. It used to: an agent
    # that held every tool call to its own argument schema (about 75,000 characters) was refused as "Prompt is too large".
    estimated_prompt_chars = len(prompt) + len(system_prompt)
    estimated_prompt_tokens = estimate_tokens_from_chars(estimated_prompt_chars)
    allow_clamp = bool(data.get("allow_clamp", False))
    safe_mode = bool(data.get("safe_mode", True))

    profile_prompt_limit = int(profile.get("max_prompt_chars") or limits["max_prompt_chars"])
    prompt_limit = min(profile_prompt_limit, int(limits["max_prompt_chars"]))
    if estimated_prompt_chars > prompt_limit:
        errors.append(
            f"Prompt is too large: {estimated_prompt_chars} characters exceeds configured limit {prompt_limit}."
        )
    schema_limit = int(limits["max_response_schema_chars"])
    if response_format_chars > schema_limit:
        errors.append(
            f"Response schema is too large: {response_format_chars} characters exceeds configured limit {schema_limit}."
        )

    profile_context_limit = int(profile.get("context_limit") or 2048)
    profile_safe_context_limit = int(profile.get("safe_context_limit") or profile_context_limit)
    allowed_context = min(profile_context_limit, profile_safe_context_limit) if safe_mode else profile_context_limit
    # `or` would silently replace an explicit 0 with the default instead of
    # letting the "must be greater than zero" validation below catch it.
    requested_context_raw = data.get("context_limit")
    requested_context = int(requested_context_raw if requested_context_raw is not None else allowed_context)
    context_limit_used = clamp_or_error(
        requested_context,
        allowed_context,
        "context_limit",
        allow_clamp,
        errors,
    )

    profile_output_limit = int(profile.get("max_output_tokens") or limits["max_output_tokens"])
    allowed_output = min(profile_output_limit, int(limits["max_output_tokens"]))
    requested_output_raw = data.get("max_output_tokens")
    requested_output = int(requested_output_raw if requested_output_raw is not None else allowed_output)
    max_output_tokens_used = clamp_or_error(
        requested_output,
        allowed_output,
        "max_output_tokens",
        allow_clamp,
        errors,
    )

    images = data.get("images_base64") or []
    if images:
        if not profile.get("supports_vision", False):
            errors.append(f"Profile '{profile_name}' does not support vision requests.")
        raw_profile_image_limit = profile.get("max_images")
        profile_image_limit = int(raw_profile_image_limit if raw_profile_image_limit is not None else 1)
        image_limit = min(profile_image_limit, int(limits["max_images"]))
        if image_limit <= 0:
            errors.append(f"Profile '{profile_name}' max_images must be greater than zero.")
        elif len(images) > image_limit:
            errors.append(f"Too many images: {len(images)} exceeds configured limit {image_limit}.")
        max_image_bytes = float(limits["max_image_mb"]) * 1024 * 1024
        cleaned_images: List[str] = []
        for idx, image in enumerate(images, start=1):
            try:
                image_size = decoded_image_size_bytes(image)
            except ValueError as exc:
                errors.append(f"Image {idx}: {exc}")
                continue
            if image_size > max_image_bytes:
                errors.append(
                    f"Image {idx} is too large: {image_size / (1024 * 1024):.2f} MB exceeds "
                    f"configured limit {limits['max_image_mb']} MB."
                )
            cleaned_images.append(clean_base64_image(image))
        data["images_base64"] = cleaned_images

    requested_timeout_raw = data.get("timeout_seconds")
    default_timeout = profile.get("timeout_seconds") or limits["request_timeout_seconds"]
    timeout_seconds = int(requested_timeout_raw if requested_timeout_raw is not None else default_timeout)
    if timeout_seconds <= 0:
        errors.append("timeout_seconds must be greater than zero.")

    if errors:
        return None, make_error_response(
            error=" ".join(errors),
            backend=backend,
            profile=profile_name,
            model=str(profile.get("model_id")),
            estimated_prompt_chars=estimated_prompt_chars,
            estimated_prompt_tokens=estimated_prompt_tokens,
            context_limit_used=context_limit_used,
            max_output_tokens_used=max_output_tokens_used,
            warning=profile_warning(profile),
        )

    prepared = {
        "kind": kind,
        "profile_name": profile_name,
        "profile": profile,
        "backend": backend,
        "model": str(profile.get("model_id")),
        "prompt": prompt,
        "system_prompt": system_prompt,
        "temperature": data.get("temperature") if data.get("temperature") is not None else profile.get("temperature"),
        "top_p": data.get("top_p") if data.get("top_p") is not None else profile.get("top_p"),
        "repeat_penalty": data.get("repeat_penalty")
        if data.get("repeat_penalty") is not None
        else profile.get("repeat_penalty"),
        "context_limit_used": context_limit_used,
        "max_output_tokens_used": max_output_tokens_used,
        "num_gpu": data.get("num_gpu"),
        "timeout_seconds": timeout_seconds,
        "estimated_prompt_chars": estimated_prompt_chars,
        "estimated_prompt_tokens": estimated_prompt_tokens,
        "images_base64": data.get("images_base64") or [],
        "response_format": response_format,
        "keep_alive": data.get("keep_alive"),
        "think": request_data.get("think") if isinstance(request_data.get("think"), bool) else profile.get("think"),
        "messages": data.get("messages") or [],
        "tools": data.get("tools") or [],
        "tool_choice": data.get("tool_choice"),
        "safe_mode": safe_mode,
        "warning": profile_warning(profile),
        "slow_response_seconds": int(profile.get("slow_response_seconds") or limits["slow_response_seconds"]),
    }
    return prepared, None


def make_error_response(
    error: str,
    backend: Optional[str] = None,
    profile: Optional[str] = None,
    model: Optional[str] = None,
    elapsed_seconds: float = 0.0,
    estimated_prompt_chars: int = 0,
    estimated_prompt_tokens: int = 0,
    context_limit_used: Optional[int] = None,
    max_output_tokens_used: Optional[int] = None,
    warning: Optional[str] = None,
) -> Dict[str, Any]:
    return model_dump_compat(
        LocalLLMResponse(
            success=False,
            backend=backend,
            profile=profile,
            model=model,
            response=None,
            elapsed_seconds=round(elapsed_seconds, 3),
            estimated_prompt_chars=estimated_prompt_chars,
            estimated_prompt_tokens=estimated_prompt_tokens,
            context_limit_used=context_limit_used,
            max_output_tokens_used=max_output_tokens_used,
            warning=warning,
            error=error,
        )
    )


def make_success_response(
    prepared: Dict[str, Any], content: Any, elapsed_seconds: float, details: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    warning = prepared.get("warning")
    if elapsed_seconds >= prepared.get("slow_response_seconds", 60):
        slow_warning = f"Response exceeded slow threshold of {prepared.get('slow_response_seconds')} seconds."
        warning = f"{warning} {slow_warning}" if warning else slow_warning
    return model_dump_compat(
        LocalLLMResponse(
            success=True,
            backend=prepared["backend"],
            profile=prepared["profile_name"],
            model=prepared["model"],
            response=content,
            tool_calls=(details or {}).get("tool_calls") or None,
            metrics=(details or {}).get("metrics") or None,
            elapsed_seconds=round(elapsed_seconds, 3),
            estimated_prompt_chars=prepared["estimated_prompt_chars"],
            estimated_prompt_tokens=prepared["estimated_prompt_tokens"],
            context_limit_used=prepared["context_limit_used"],
            max_output_tokens_used=prepared["max_output_tokens_used"],
            warning=warning,
            error=None,
            usage=prepared.get("usage"),
        )
    )


def _note_monitor_request(
    prepared: Dict[str, Any], kind: str, success: bool, elapsed: float,
    details: Optional[Dict[str, Any]] = None, error: Optional[str] = None,
) -> None:
    """Best-effort numeric-only request record for the Monitor tab (Release
    R3). Never raises - monitoring must never affect the actual response."""
    monitor_mod = None
    try:
        from .control import monitor as monitor_mod

        monitor_mod.record_request(
            profile=prepared.get("profile_name"),
            model=prepared.get("model"),
            backend=prepared.get("backend"),
            kind=kind,
            success=success,
            elapsed_seconds=elapsed,
            metrics=(details or {}).get("metrics"),
            context_limit=prepared.get("context_limit_used"),
            error=error,
        )
    except Exception:
        pass
    finally:
        if monitor_mod is not None:
            try:
                monitor_mod.note_request_end(prepared.get("model"), prepared.get("_monitor_request_id"))
            except Exception:
                pass


def _note_monitor_request_started(prepared: Dict[str, Any]) -> None:
    """Best-effort in-flight counter paired with ``_note_monitor_request``."""
    try:
        from .control import monitor as monitor_mod

        prepared["_monitor_request_id"] = monitor_mod.note_request_start(prepared.get("model"))
    except Exception:
        pass


def run_local_request(kind: str, request_data: Dict[str, Any]) -> Dict[str, Any]:
    prepared, error_response = prepare_request(kind, request_data, require_enabled=True)
    if error_response:
        return error_response
    if prepared is None:
        return make_error_response(error="Request preparation returned no request.")

    _note_monitor_request_started(prepared)
    start = time.perf_counter()
    try:
        if prepared["backend"] == "ollama":
            details = call_ollama_detailed(prepared)
            content = details.get("content") or ""
        elif prepared["backend"] == "llamacpp":
            if prepared.get("tools"):
                details = call_openai_compatible(prepared)
                content = details.get("content") or ""
            else:
                content = call_llamacpp(prepared)
                details = {"content": content, "tool_calls": [], "metrics": {}}
        elif prepared["backend"] in {"lmstudio", "vllm", "docker", "openai"}:
            details = call_openai_compatible(prepared)
            content = details.get("content") or ""
        elif prepared["backend"] == "strata":
            content = call_strata(prepared)
            details = {"content": content, "tool_calls": [], "metrics": {}}
        else:
            raise BackendCallError(f"Unsupported backend '{prepared['backend']}'.")
    except BackendCallError as exc:
        elapsed = time.perf_counter() - start
        _note_monitor_request(prepared, kind, False, elapsed, error=str(exc))
        return make_error_response(
            error=str(exc),
            backend=prepared["backend"],
            profile=prepared["profile_name"],
            model=prepared["model"],
            elapsed_seconds=elapsed,
            estimated_prompt_chars=prepared["estimated_prompt_chars"],
            estimated_prompt_tokens=prepared["estimated_prompt_tokens"],
            context_limit_used=prepared["context_limit_used"],
            max_output_tokens_used=prepared["max_output_tokens_used"],
            warning=prepared.get("warning"),
        )
    except Exception as exc:  # noqa: BLE001 - last-resort guard
        # Any unexpected backend error degrades to a graceful failure response
        # instead of a raw 500 (e.g. an unwrapped JSON/parse error from a backend).
        elapsed = time.perf_counter() - start
        _note_monitor_request(prepared, kind, False, elapsed, error=str(exc))
        return make_error_response(
            error=f"Unexpected backend error: {exc}",
            backend=prepared["backend"],
            profile=prepared["profile_name"],
            model=prepared["model"],
            elapsed_seconds=elapsed,
            estimated_prompt_chars=prepared["estimated_prompt_chars"],
            estimated_prompt_tokens=prepared["estimated_prompt_tokens"],
            context_limit_used=prepared["context_limit_used"],
            max_output_tokens_used=prepared["max_output_tokens_used"],
            warning=prepared.get("warning"),
        )
    elapsed = time.perf_counter() - start
    _note_monitor_request(prepared, kind, True, elapsed, details=details)
    return make_success_response(prepared, content, elapsed, details)


def estimate_request_safety(request_data: Dict[str, Any]) -> Dict[str, Any]:
    prepared, error_response = prepare_request("estimate", request_data, require_enabled=False)
    if error_response:
        error_response["response"] = {
            "likely_safe": False,
            "errors": [error_response.get("error")],
            "warnings": [error_response.get("warning")] if error_response.get("warning") else [],
        }
        return error_response

    if prepared is None:
        response = make_error_response(error="Request preparation returned no request.")
        response["response"] = {
            "likely_safe": False,
            "errors": ["Request preparation returned no request."],
            "warnings": [],
        }
        return response
    warnings: List[str] = []
    profile = prepared["profile"]
    limits = get_global_limits()
    profile_prompt_limit = min(int(profile.get("max_prompt_chars") or limits["max_prompt_chars"]), limits["max_prompt_chars"])
    prompt_ratio = prepared["estimated_prompt_chars"] / max(1, profile_prompt_limit)
    if prompt_ratio >= 0.8:
        warnings.append("Prompt is close to the configured character limit.")

    estimated_total_tokens = prepared["estimated_prompt_tokens"] + prepared["max_output_tokens_used"]
    if estimated_total_tokens > prepared["context_limit_used"]:
        warnings.append(
            "Estimated prompt plus output tokens may exceed the selected context. Tokenization is approximate; lower prompt size or output tokens if generation fails."
        )
    if prepared.get("warning"):
        warnings.append(prepared["warning"])

    response = {
        "likely_safe": True,
        "errors": [],
        "warnings": warnings,
        "selected_profile": prepared["profile_name"],
        "backend": prepared["backend"],
        "model": prepared["model"],
        "safe_mode": prepared["safe_mode"],
        "estimated_prompt_chars": prepared["estimated_prompt_chars"],
        "estimated_prompt_tokens": prepared["estimated_prompt_tokens"],
        "estimated_total_tokens_with_output": estimated_total_tokens,
        "context_limit_used": prepared["context_limit_used"],
        "max_output_tokens_used": prepared["max_output_tokens_used"],
        "global_limits": limits,
    }
    return make_success_response(prepared, response, 0.0)


def benchmark_prompts() -> List[str]:
    return [
        "Explain what this local LLM server is doing in 3 bullet points.",
        "A laptop can process 18 images per minute. How long will it take to process 153 images? Show your reasoning briefly.",
        "Return only valid JSON with keys: model_capability, strengths, weaknesses, recommended_use. No markdown.",
    ]


def run_benchmark(request_data: Dict[str, Any]) -> Dict[str, Any]:
    config = load_config()
    request_model = model_validate_compat(BenchmarkRequest, request_data)
    data = model_dump_compat(request_model)
    prompts = data.get("prompts") or ([data["prompt"]] if data.get("prompt") else benchmark_prompts())
    if data.get("all_profiles"):
        profile_names = [
            name
            for name, profile in config.get("profiles", {}).items()
            if profile.get("enabled", False) and profile.get("backend") != decision.DECISION_BACKEND
        ]
    else:
        profile_names = [
            data.get("profile")
            or os.getenv("DEFAULT_MODEL_PROFILE")
            or config.get("default_profile")
            or "gemma3_4b_ollama_safe"
        ]

    if not profile_names:
        return make_error_response(error="No enabled profiles are available in config.json.", profile="all")

    started = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for profile_name in profile_names:
        profile_results: List[Dict[str, Any]] = []
        for prompt in prompts:
            call_data = dict(data)
            call_data["profile"] = profile_name
            call_data["prompt"] = prompt
            call_data["images_base64"] = data.get("images_base64") or []
            result = run_local_request("vision" if call_data["images_base64"] else "chat", call_data)
            profile_results.append(
                {
                    "prompt": prompt[:120],
                    "success": result.get("success"),
                    "elapsed_seconds": result.get("elapsed_seconds"),
                    "response_length": len(str(result.get("response") or "")),
                    "warning": result.get("warning"),
                    "error": result.get("error"),
                }
            )
        successes = sum(1 for item in profile_results if item["success"])
        failures = len(profile_results) - successes
        elapsed_values = [float(item["elapsed_seconds"] or 0.0) for item in profile_results if item["success"]]
        average_elapsed = sum(elapsed_values) / len(elapsed_values) if elapsed_values else None
        results.append(
            {
                "profile": profile_name,
                "successes": successes,
                "failures": failures,
                "average_elapsed_seconds": round(average_elapsed, 3) if average_elapsed is not None else None,
                "tests": profile_results,
            }
        )

    elapsed = time.perf_counter() - started
    response = {
        "profiles_tested": profile_names,
        "results": results,
    }
    if len(profile_names) > 1:
        top_backend = "mixed"
    else:
        top_backend = (config.get("profiles", {}).get(profile_names[0]) or {}).get("backend")
    return model_dump_compat(
        LocalLLMResponse(
            success=any(item["successes"] > 0 for item in results),
            backend=top_backend,
            profile="all" if len(profile_names) > 1 else profile_names[0],
            model=None,
            response=response,
            elapsed_seconds=round(elapsed, 3),
            estimated_prompt_chars=sum(len(prompt) for prompt in prompts),
            estimated_prompt_tokens=estimate_tokens_from_chars(sum(len(prompt) for prompt in prompts)),
            context_limit_used=None,
            max_output_tokens_used=data.get("max_output_tokens"),
            warning=None,
            error=None,
        )
    )


def sanitize_profiles(config: Dict[str, Any]) -> Dict[str, Any]:
    sanitized: Dict[str, Any] = {}
    for name, profile in config.get("profiles", {}).items():
        item = dict(profile)
        item["warning"] = profile_warning(item)
        # llama.cpp profiles reference a local GGUF path the browser can't
        # verify; report file presence so the UI can flag/hide dead profiles
        # the same way it does for un-pulled Ollama models.
        if str(item.get("backend", "")).lower() == "llamacpp":
            try:
                item["model_file_exists"] = Path(str(item.get("model_id") or "")).is_file()
            except OSError:
                item["model_file_exists"] = False
        sanitized[name] = item
    return sanitized


def openai_error_status(error: str) -> int:
    lowered = error.lower()
    if (
        "too large" in lowered
        or "exceeds configured limit" in lowered
        or "invalid" in lowered
        or "streaming is not implemented" in lowered
    ):
        return 400
    if "not running" in lowered or "unreachable" in lowered or "not reachable" in lowered:
        return 503
    if "not available" in lowered or "not found" in lowered or "disabled" in lowered:
        return 404
    return 502


_CONTEXT_OVERFLOW_TERMS = (
    "context length", "context window", "context size", "context_length_exceeded",
    "prompt is too long", "exceed_context_size", "input is too long",
)


def is_context_overflow(error: str) -> bool:
    """A backend's "the prompt does not fit the context" message, which agent clients answer by compacting history."""
    lowered = error.lower()
    return any(term in lowered for term in _CONTEXT_OVERFLOW_TERMS)


def openai_error_response(result: Dict[str, Any]) -> JSONResponse:
    error = str(result.get("error") or "LocalDeploy request failed.")
    if is_context_overflow(error):
        # A recognizable 400, so agent clients compact their history instead of losing messages.
        return JSONResponse(
            status_code=400,
            content={"error": {"message": f"Maximum context length exceeded: {error}",
                               "type": "invalid_request_error", "param": None, "code": "context_length_exceeded"}},
        )
    return JSONResponse(
        status_code=openai_error_status(error),
        content={
            "error": {
                "message": error,
                "type": "localdeploy_error",
                "param": None,
                "code": "localdeploy_request_failed",
            },
            "localdeploy": {
                "backend": result.get("backend"),
                "profile": result.get("profile"),
                "model": result.get("model"),
                "warning": result.get("warning"),
                "context_limit_used": result.get("context_limit_used"),
                "max_output_tokens_used": result.get("max_output_tokens_used"),
            },
        },
    )


def openai_sse_chunk(completion_id: str, model_name: str, delta: Dict[str, Any], finish_reason: Optional[str]) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def openai_sse_error(completion_id: str, model_name: str, message: str) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        "error": {
            "message": message,
            "type": "localdeploy_error",
            "code": "localdeploy_request_failed",
        },
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def openai_stream_response(request_model: OpenAIChatCompletionRequest) -> StreamingResponse:
    completion_id = f"chatcmpl-localdeploy-{int(time.time() * 1000)}"
    model_name = request_model.model

    payload, has_images = openai_request_to_local_payload(request_model)
    prepared, error_response = prepare_request("vision" if has_images else "chat", payload, require_enabled=True)

    def emit_prepared() -> Iterator[str]:
        if error_response:
            yield openai_sse_error(completion_id, model_name, str(error_response.get("error") or "LocalDeploy request failed."))
            yield "data: [DONE]\n\n"
            return
        if prepared is None:
            yield openai_sse_error(completion_id, model_name, "Request preparation returned no request.")
            yield "data: [DONE]\n\n"
            return

        started = time.perf_counter()

        if prepared["backend"] == "llamacpp" and not prepared.get("tools"):
            try:
                content = call_llamacpp(prepared)
            except BackendCallError as exc:
                _note_monitor_request(prepared, prepared["kind"], False, time.perf_counter() - started, error=str(exc))
                yield openai_sse_error(completion_id, model_name, str(exc))
                yield "data: [DONE]\n\n"
                return
            except Exception as exc:
                _note_monitor_request(prepared, prepared["kind"], False, time.perf_counter() - started, error=str(exc))
                yield openai_sse_error(completion_id, model_name, f"Unexpected error: {exc}")
                yield "data: [DONE]\n\n"
                return
            _note_monitor_request(prepared, prepared["kind"], True, time.perf_counter() - started)
            yield openai_sse_chunk(completion_id, model_name, {"role": "assistant"}, None)
            if content:
                yield openai_sse_chunk(completion_id, model_name, {"content": content}, None)
            yield openai_sse_chunk(completion_id, model_name, {}, "stop")
            yield "data: [DONE]\n\n"
            return

        yield openai_sse_chunk(completion_id, model_name, {"role": "assistant"}, None)
        finish_reason = "stop"
        metrics_seen: Dict[str, Any] = {}
        try:
            events = (
                stream_ollama_events(prepared)
                if prepared["backend"] == "ollama"
                else stream_openai_compatible(prepared)
            )
            for event in events:
                if event.get("reasoning_content"):
                    yield openai_sse_chunk(completion_id, model_name, {"reasoning_content": event["reasoning_content"]}, None)
                if event.get("content"):
                    yield openai_sse_chunk(completion_id, model_name, {"content": event["content"]}, None)
                if event.get("tool_calls"):
                    finish_reason = "tool_calls"
                    streamed_tool_calls = (
                        normalize_tool_calls(event["tool_calls"])
                        if prepared["backend"] == "ollama"
                        else event["tool_calls"]
                    )
                    if prepared["backend"] == "ollama":
                        streamed_tool_calls = [
                            {**tool_call, "index": index}
                            for index, tool_call in enumerate(streamed_tool_calls)
                        ]
                    yield openai_sse_chunk(
                        completion_id, model_name, {"tool_calls": streamed_tool_calls}, None
                    )
                if event.get("done_reason") in {"tool_calls", "length"}:
                    finish_reason = event["done_reason"]
                if isinstance(event.get("metrics"), dict):
                    metrics_seen.update(event["metrics"])
        except BackendCallError as exc:
            _note_monitor_request(prepared, prepared["kind"], False, time.perf_counter() - started, error=str(exc))
            yield openai_sse_error(completion_id, model_name, str(exc))
            yield "data: [DONE]\n\n"
            return
        except Exception as exc:
            # Last-resort safety net: any unexpected mid-stream failure (a dropped
            # connection, a malformed chunk) must still end the SSE stream cleanly
            # instead of crashing the generator and leaving the client hanging.
            _note_monitor_request(prepared, prepared["kind"], False, time.perf_counter() - started, error=str(exc))
            yield openai_sse_error(completion_id, model_name, f"Unexpected error: {exc}")
            yield "data: [DONE]\n\n"
            return
        _note_monitor_request(prepared, prepared["kind"], True, time.perf_counter() - started, details={"metrics": metrics_seen})
        yield openai_sse_chunk(completion_id, model_name, {}, finish_reason)
        yield "data: [DONE]\n\n"

    def emit() -> Iterator[str]:
        if error_response or prepared is None:
            yield from emit_prepared()
            return
        _note_monitor_request_started(prepared)
        try:
            yield from emit_prepared()
        finally:
            # Normal completion already decrements via _note_monitor_request;
            # this second, idempotent finish also covers client disconnects.
            try:
                from .control import monitor as monitor_mod

                monitor_mod.note_request_end(prepared.get("model"), prepared.get("_monitor_request_id"))
            except Exception:
                pass

    return ClosingStreamingResponse(emit(), media_type="text/event-stream")


def openai_chat_completion_response(request_model: OpenAIChatCompletionRequest, result: Dict[str, Any]) -> Dict[str, Any]:
    content = str(result.get("response") or "")
    tool_calls = normalize_tool_calls(result.get("tool_calls") or [])
    if request_model.response_format:
        content = normalize_structured_content(content)
    metrics = result.get("metrics") or {}
    prompt_tokens = int(
        metrics.get("prompt_eval_count")
        or result.get("estimated_prompt_tokens")
        or estimate_tokens_from_chars(result.get("estimated_prompt_chars") or 0)
    )
    completion_tokens = int(metrics.get("eval_count") or (estimate_tokens_from_chars(len(content)) if content else 0))
    return {
        "id": f"chatcmpl-localdeploy-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request_model.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content or None,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "localdeploy": {
            "backend": result.get("backend"),
            "profile": result.get("profile"),
            "model": result.get("model"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "warning": result.get("warning"),
            "context_limit_used": result.get("context_limit_used"),
            "max_output_tokens_used": result.get("max_output_tokens_used"),
            "metrics": result.get("metrics"),
        },
    }


def normalize_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for index, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        normalized.append(
            {
                "id": call.get("id") or f"call_localdeploy_{index}",
                "type": "function",
                "function": {"name": function.get("name"), "arguments": arguments},
            }
        )
    return normalized


def normalize_structured_content(content: str) -> str:
    stripped = content.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL)
    candidates = [fence_match.group(1).strip()] if fence_match else []
    candidates.append(stripped)

    object_match = re.search(r"(\{.*\})", stripped, flags=re.DOTALL)
    if object_match:
        candidates.append(object_match.group(1).strip())
    array_match = re.search(r"(\[.*\])", stripped, flags=re.DOTALL)
    if array_match:
        candidates.append(array_match.group(1).strip())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        return json.dumps(parsed, ensure_ascii=False)
    return content


# FastAPI 0.165 instruments every request with OpenTelemetry by default. LocalDeploy has no telemetry, and with
# opentelemetry-api 1.46 that instrumentation raised a TypeError on every request of a fresh install.
app = FastAPI(
    title="LocalDeploy",
    version=localdeploy.__version__,
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)


def _host_is_loopback(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


def check_lan_exposure() -> None:
    """Warn (or hard-fail under REQUIRE_TOKEN_ON_LAN) when API_HOST is bound to
    a non-loopback address without an API_TOKEN set. Runs at import time, so it
    also covers someone starting the app with `uvicorn api_server:app`.
    """
    host = os.getenv("API_HOST", "127.0.0.1")
    if _host_is_loopback(host):
        return
    token_configured = bool(api_token())
    in_docker = os.path.exists("/.dockerenv")
    lines = [
        "=" * 70,
        f"WARNING: API_HOST={host} is not loopback-only.",
    ]
    if in_docker:
        lines.append(
            "Inside Docker this is expected (the container always binds 0.0.0.0 "
            "internally) - what actually controls exposure is the *host* port "
            "mapping in docker-compose.yml. If you changed it to reach this from "
            "your LAN, return the host mapping to 127.0.0.1."
        )
    else:
        lines.append(
            "The control-plane (pull/delete/unload/set-default/benchmark) is "
            "reachable by network clients. LocalDeploy is a single-user local tool, not an internet-facing server."
        )
    if token_configured:
        lines.append(
            "API_TOKEN is configured, but it is one shared token and does not provide TLS or multi-user isolation."
        )
    else:
        lines.append("No API_TOKEN is configured; any reachable client can use the control plane.")
    if in_docker:
        lines.append("Do not expose the host port mapping beyond 127.0.0.1, and never put LocalDeploy behind a public tunnel.")
    else:
        lines.append("Bind API_HOST=127.0.0.1. Do not expose LocalDeploy directly to the internet or a public tunnel.")
    lines.append("=" * 70)
    message = "\n".join(lines)
    if env_bool("REQUIRE_TOKEN_ON_LAN", False) and not token_configured:
        raise SystemExit(message + "\nRefusing to start (REQUIRE_TOKEN_ON_LAN=true).")
    print(message, file=sys.stderr)


check_lan_exposure()

if env_bool("ENABLE_CORS", False):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost", "http://127.0.0.1", "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _extract_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-token") or request.headers.get("x-api-key") or request.query_params.get("token", "")


@app.middleware("http")
async def api_token_guard(request: Request, call_next):
    """Opt-in auth: enforced only when API_TOKEN is set. Zero overhead otherwise.

    The static UI, health check, and CORS preflight stay open so the page can
    load and prompt for the token; every data endpoint requires it.
    """
    token = api_token()
    if token and request.method != "OPTIONS":
        path = request.url.path
        if not (
            path == "/health"
            or path == "/favicon.ico"
            or path == "/ui"
            or path.startswith("/ui/")
        ):
            if not hmac.compare_digest(_extract_token(request), token):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Unauthorized: provide the API token via the "
                            "'X-API-Token' header, 'Authorization: Bearer', or '?token='.",
                            "code": "unauthorized",
                        }
                    },
                )
    return await call_next(request)


@app.get("/health")
def health() -> Dict[str, Any]:
    config = load_config()
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if require_gpu_only():
        models, ollama_error = [], "disabled by GPU-only mode"
        ollama_reachable = False
    else:
        models, ollama_error = ollama_models_cached(ollama_base)
        ollama_reachable = ollama_error is None
    llama_base = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080")
    external_llamacpp = env_bool("ENABLE_LLAMA_CPP", False)
    llama_status = (
        llama_health_cached(llama_base) if external_llamacpp else {"enabled": llamacpp_enabled(), "managed": True}
    )
    strata_base = os.getenv("STRATA_BASE_URL", "http://127.0.0.1:8080")
    # Like Ollama and llama.cpp above, /health never waits on a Strata that is not in use: it is probed only when an
    # enabled profile runs on it, and the answer is remembered for a few seconds.
    strata_in_use = enable_strata() and any(
        str(p.get("backend")) == "strata" and p.get("enabled") for p in (config.get("profiles") or {}).values()
    )
    strata_status = (
        dict(strata_health_cached(strata_base)) if strata_in_use else {"enabled": enable_strata(), "in_use": False}
    )
    strata_status["base_url"] = strata_base
    if external_llamacpp and enable_strata() and strata_base.rstrip("/") == llama_base.rstrip("/"):
        strata_status["warning"] = "STRATA_BASE_URL and LLAMACPP_BASE_URL are the same port; only one server can listen there."
    return {
        "success": True,
        "server": "ok",
        "config_path": str(get_config_path()),
        "default_profile": os.getenv("DEFAULT_MODEL_PROFILE") or config.get("default_profile"),
        "require_gpu_only": require_gpu_only(),
        "ollama": {
            "base_url": ollama_base,
            "reachable": ollama_reachable,
            "models": models,
            "error": ollama_error,
        },
        "llamacpp": llama_status,
        "managed_llamacpp": llamacpp_managed.status(),
        "decision": {"loaded": decision.status()},
        "strata": strata_status,
        "limits": get_global_limits(),
    }


@app.get("/models")
def models() -> Dict[str, Any]:
    config = load_config()
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if require_gpu_only():
        models_available, ollama_error = [], "disabled by GPU-only mode"
    else:
        models_available, ollama_error = ollama_models(ollama_base)
    llama_profiles = [
        {
            "profile": name,
            "model_id": profile.get("model_id"),
            "enabled": profile.get("enabled", False),
            "recommended_for_8gb_vram": profile.get("recommended_for_8gb_vram"),
            "quantization": profile.get("quantization"),
        }
        for name, profile in config.get("profiles", {}).items()
        if profile.get("backend") == "llamacpp"
    ]
    strata_profiles = [
        {
            "profile": name,
            "model_id": profile.get("model_id"),
            "enabled": profile.get("enabled", False),
            "quantization": profile.get("quantization"),
            "context_limit": profile.get("context_limit"),
        }
        for name, profile in config.get("profiles", {}).items()
        if profile.get("backend") == "strata"
    ]
    return {
        "success": True,
        "ollama": {
            "base_url": ollama_base,
            "models": models_available,
            "error": ollama_error,
        },
        "llamacpp_profiles": llama_profiles,
        "strata_profiles": strata_profiles,
    }


@app.get("/v1/models")
def openai_models() -> Dict[str, Any]:
    config = load_config()
    data = []
    if enable_web_ui():
        try:
            from localdeploy.hub.proxy import models_list

            data.extend(models_list())  # hub names first: local/coder, local/fast, ...
        except Exception:  # noqa: BLE001 - the model list must never fail because of the hub
            pass
    for name, profile in config.get("profiles", {}).items():
        if not profile.get("enabled", False):
            continue
        data.append(
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "localdeploy",
                "localdeploy": {
                    "backend": profile.get("backend"),
                    "kind": "decision" if profile.get("backend") == decision.DECISION_BACKEND else "chat",
                    "model_id": profile.get("model_id"),
                    "supports_vision": profile.get("supports_vision"),
                    "recommended_for_8gb_vram": profile.get("recommended_for_8gb_vram"),
                    "warning": profile_warning(profile),
                },
            }
        )
    return {"object": "list", "data": data}


@app.get("/profiles")
def profiles() -> Dict[str, Any]:
    config = load_config()
    return {
        "success": True,
        "default_profile": os.getenv("DEFAULT_MODEL_PROFILE") or config.get("default_profile"),
        "profiles": sanitize_profiles(config),
    }


@app.post("/estimate", response_model=LocalLLMResponse)
def estimate(request: EstimateRequest) -> Dict[str, Any]:
    return estimate_request_safety(model_dump_compat(request))


@app.post("/chat", response_model=LocalLLMResponse)
def chat(request: ChatRequest) -> Dict[str, Any]:
    return run_local_request("chat", model_dump_compat(request))


def _hub_route(model: Any, api: str, body: Dict[str, Any]) -> Optional[Tuple[str, str, Dict[str, str], Dict[str, Any]]]:
    """(deployment id, name the request goes to, response headers, request body) for a hub name or a router
    (local/auto), or None for profiles and unknown names. A router reads the request to choose and may adjust it
    (reasoning on or off); routing.RoutingError means it cannot route, routing.Blocked that its guard refused."""
    if not enable_web_ui() or not isinstance(model, str):
        return None
    try:
        from localdeploy.hub import routing

        router = routing.is_router(model)
    except Exception:  # noqa: BLE001 - a broken hub config must not break profile routing
        return None
    if router:
        routed = routing.route(model, api, body)
        return routed["dep_id"], routed["target"], routed["headers"], routed["body"]
    dep_id = _hub_target(model)
    return (dep_id, model, {}, body) if dep_id else None


def _with_headers(response: Any, headers: Dict[str, str]) -> Any:
    for key, value in headers.items():
        response.headers[key] = value
    return response


def _routing_error(exc: Exception, anthropic: bool = False) -> JSONResponse:
    from localdeploy.hub.routing import Blocked

    blocked = isinstance(exc, Blocked)
    status = 400 if blocked else 503
    if anthropic:
        kind = "invalid_request_error" if blocked else "api_error"
        return JSONResponse(status_code=status, content={"type": "error", "error": {"type": kind, "message": str(exc)}})
    return JSONResponse(status_code=status, content={"error": {"message": str(exc), "type": "localdeploy_error", "param": None,
                                                               "code": "blocked_by_guard" if blocked else "router_unavailable"}})


@app.post("/v1/chat/completions", response_model=None)
def openai_chat_completions(request: OpenAIChatCompletionRequest) -> Any:
    # Names and Strata profiles are forwarded unchanged (streaming, tools and reasoning pass through) to the
    # engine that serves them, which is started on the first request. A router picks the name first.
    from localdeploy.hub.routing import Blocked, RoutingError

    requested = request.profile or request.model
    body = request.model_dump(exclude_none=True)
    try:
        routed = _hub_route(requested, "chat", body)
    except (RoutingError, Blocked) as exc:
        return _routing_error(exc)
    hub_target = routed[0] if routed else _profile_passthrough(requested)
    if hub_target:
        from localdeploy.hub.proxy import forward

        body = dict(routed[3]) if routed else body
        body["model"] = routed[1] if routed else requested
        return _with_headers(forward(hub_target, "chat", body), routed[2] if routed else {})
    if request.stream:
        return openai_stream_response(request)
    payload, has_images = openai_request_to_local_payload(request)
    result = run_local_request("vision" if has_images else "chat", payload)
    if not result.get("success"):
        return openai_error_response(result)
    return openai_chat_completion_response(request, result)


@app.post("/v1/messages", response_model=None)
def anthropic_messages(request: Dict[str, Any]) -> Any:
    from localdeploy.anthropic_api import messages_response

    from localdeploy.hub.routing import Blocked, RoutingError

    try:
        routed = _hub_route(request.get("model"), "messages", request)
    except (RoutingError, Blocked) as exc:
        return _routing_error(exc, anthropic=True)
    hub_target = routed[0] if routed else _profile_passthrough(request.get("model"))
    if hub_target:
        from localdeploy.hub.proxy import forward

        body = {**routed[3], "model": routed[1]} if routed else request
        return _with_headers(forward(hub_target, "messages", body), routed[2] if routed else {})
    return messages_response(request)


def _profile_passthrough(model: Any) -> Optional[str]:
    if not isinstance(model, str):
        return None
    from localdeploy.hub.proxy import profile_target

    return profile_target(model)


def _hub_target(model: Any) -> Optional[str]:
    """The hub deployment behind a client-facing name (local/coder, ...), or None for profiles and unknown names."""
    if not enable_web_ui() or not isinstance(model, str):
        return None
    try:
        from localdeploy.hub.proxy import target

        return target(model)
    except Exception:  # noqa: BLE001 - a broken hub config must not break profile routing
        return None


@app.post("/v1/rerank", response_model=None)
@app.post("/rerank", response_model=None)
def rerank(request: Dict[str, Any]) -> Any:
    hub_target = _hub_target(request.get("model"))
    if not hub_target:
        return JSONResponse(status_code=404, content={"error": {
            "message": "Rerank needs a hub name for a rerank model (for example local/rerank). Create one on the Run page.",
            "type": "localdeploy_error", "code": "rerank_model_not_found"}})
    from localdeploy.hub.proxy import forward

    return forward(hub_target, "rerank", request)


@app.post("/v1/embeddings")
def openai_embeddings(request: OpenAIEmbeddingRequest) -> Any:
    hub_target = _hub_target(request.model)
    if hub_target:
        from localdeploy.hub.proxy import forward

        return forward(hub_target, "embeddings", request.model_dump(exclude_none=True))
    values = [request.input] if isinstance(request.input, str) else request.input
    if not isinstance(values, list) or not values or not all(isinstance(value, str) for value in values):
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "input must be a string or non-empty list of strings.", "type": "invalid_request_error"}},
        )
    if request.encoding_format not in {"float", "base64"}:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "encoding_format must be 'float' or 'base64'.", "type": "invalid_request_error"}},
        )
    config = load_config()
    profile_name, model_override = profile_for_openai_model(config, request.model)
    resolved_name, profile, error = resolve_profile(
        config,
        {"profile": profile_name, **({"model": model_override} if model_override else {})},
        require_enabled=True,
    )
    if error or profile is None:
        return openai_error_response(
            make_error_response(error=error or "Profile resolution failed.", profile=resolved_name, model=request.model)
        )
    backend = str(profile.get("backend") or "ollama").lower()
    model = str(profile.get("model_id") or request.model)
    timeout = int(profile.get("timeout_seconds") or get_global_limits()["request_timeout_seconds"])
    try:
        if backend == "ollama":
            result = embed_ollama(str(profile["base_url"]), model, values, timeout)
            usage = {
                "prompt_tokens": int(result.get("prompt_eval_count") or sum(estimate_tokens_from_chars(len(v)) for v in values)),
                "total_tokens": int(result.get("prompt_eval_count") or sum(estimate_tokens_from_chars(len(v)) for v in values)),
            }
        else:
            result = embed_openai_compatible(profile, backend, model, values, timeout)
            usage = result.get("usage") or {}
    except BackendCallError as exc:
        return openai_error_response(make_error_response(error=str(exc), backend=backend, profile=resolved_name, model=model))
    embeddings = result.get("embeddings") or []
    data = []
    for index, vector in enumerate(embeddings):
        encoded = encode_embedding_base64(vector) if request.encoding_format == "base64" else vector
        data.append({"object": "embedding", "embedding": encoded, "index": index})
    return {"object": "list", "data": data, "model": request.model, "usage": usage}


def _decision_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": "localdeploy_decision_error", "param": None, "code": code}},
    )


def _default_decision_profile(config: Dict[str, Any]) -> Optional[str]:
    configured = os.getenv("DEFAULT_DECISION_PROFILE") or config.get("default_decision_profile")
    if configured:
        return str(configured)
    for name, profile in config.get("profiles", {}).items():
        if profile.get("enabled", False) and profile.get("backend") == decision.DECISION_BACKEND:
            return name
    return None


def _hub_decision_name() -> Optional[str]:
    """A hub name served by a decision deployment: local/router when it is one, else the first such name."""
    if not enable_web_ui():
        return None
    try:
        from localdeploy.hub import config as hub_config

        names, deps = hub_config.names(), hub_config.deployments(include_disabled_profiles=True)
    except Exception:  # noqa: BLE001 - a broken hub config must not break profile routing
        return None
    decision_names = [n for n, d in sorted(names.items()) if (deps.get(d) or {}).get("kind") == "decision"]
    return "local/router" if "local/router" in decision_names else (decision_names[0] if decision_names else None)


def _system_one_hub(request: SystemOneRequest, name: str, dep_id: str) -> Any:
    """Answer through a hub deployment of kind decision (llama.cpp serves /v1/systemone for decision GGUFs)."""
    from localdeploy.hub.proxy import forward

    try:
        decision.validate_request(request.state, request.questions)
    except decision.DecisionRequestError as exc:
        return _decision_error(400, "invalid_request", f"Invalid request: {exc}")
    started = time.perf_counter()
    upstream = forward(dep_id, "decide", {"model": name, "state": request.state, "questions": request.questions})
    if upstream.status_code >= 400:
        return upstream
    try:
        data = json.loads(upstream.body)
    except (TypeError, ValueError):
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
        return _decision_error(502, "decision_failed", f"The decision model behind '{name}' returned no answers.")
    # The engine names its model by file path; the client asked for a name and gets that name back.
    return {"answers": data["answers"], "model": name, "usage": data.get("usage") or {},
            "latency_ms": int((time.perf_counter() - started) * 1000)}


@app.post("/v1/systemone")
def system_one(request: SystemOneRequest) -> Any:
    """Typed answers (with probabilities) to named questions about one state.

    Wire-compatible with the System One request/response shape: ``state`` plus
    ``questions`` in, ``answers`` plus ``usage`` out. ``model`` (or ``profile``)
    names a decision profile or a hub name such as local/router; without one, the
    default decision profile is used, else a hub decision name.
    """
    config = load_config()
    requested = request.profile or request.model
    if not requested and not _default_decision_profile(config):
        requested = _hub_decision_name()
    hub_target = _hub_target(requested)
    if hub_target:
        return _system_one_hub(request, str(requested), hub_target)
    profiles = config.get("profiles", {})
    if requested and requested not in profiles:
        requested = next((n for n, p in profiles.items() if str(p.get("model_id")) == requested), requested)
    name = requested or _default_decision_profile(config)
    if not name:
        return _decision_error(
            404, "no_decision_profile",
            "No enabled decision profile. Enable one in config.json (see docs/API_OPTIONS.md, 'Decision models').",
        )
    resolved_name, profile, error = resolve_profile(config, {"profile": name}, require_enabled=True)
    if error or profile is None:
        return _decision_error(404, "profile_unavailable", error or f"Profile '{name}' could not be resolved.")
    if profile.get("backend") != decision.DECISION_BACKEND:
        return _decision_error(
            400, "invalid_request",
            f"Invalid request: profile '{resolved_name}' is not a decision model. Use /v1/chat/completions for it.",
        )
    try:
        result = decision.decide(resolved_name, profile, request.state, request.questions)
    except decision.DecisionRequestError as exc:
        return _decision_error(400, "invalid_request", f"Invalid request: {exc}")
    except decision.DecisionUnavailable as exc:
        return _decision_error(503, "decision_unavailable", str(exc))
    except BackendCallError as exc:
        return _decision_error(502, "decision_failed", str(exc))
    body = {
        "answers": result["answers"],
        "model": resolved_name,
        "usage": result.get("usage") or {},
        "latency_ms": result["latency_ms"],
    }
    if "load_ms" in result:
        body["load_ms"] = result["load_ms"]
    return body


def _responses_tools(request: OpenAIResponseRequest) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[str, str]]]:
    """(the tools a chat model can call, {name the model sees: (namespace, name) the client knows it by}).

    Codex groups some tools (its MCP servers) in namespaces, which chat models do not have. A tool the provider would run
    itself, such as web_search, is left out: nothing here can run it."""
    tools: List[Dict[str, Any]] = []
    grouped: Dict[str, Tuple[str, str]] = {}

    def add(tool: Dict[str, Any], name: str) -> None:
        tools.append({"type": "function", "function": {"name": name, "description": tool.get("description"),
                                                       "parameters": tool.get("parameters") or {}}})

    for tool in request.tools or []:
        if tool.get("type") == "function" and "function" in tool:  # Chat Completions' shape
            tools.append(tool)
        elif tool.get("type") == "function":
            add(tool, str(tool.get("name")))
        elif tool.get("type") == "namespace":
            for member in tool.get("tools") or []:
                if isinstance(member, dict) and member.get("type") == "function":
                    name = _grouped_name(tool.get("name"), member.get("name"))
                    grouped[name] = (str(tool.get("name")), str(member.get("name")))
                    add(member, name)
    return tools, grouped


def _grouped_name(namespace: Any, name: Any) -> str:
    return f"{namespace}__{name}" if namespace else str(name)


def _responses_text(content: Any) -> str:
    """A tool's output is text or a list of parts; a chat model's tool message is text."""
    if isinstance(content, list):
        return "\n".join(str(part["text"]) for part in content if isinstance(part, dict) and part.get("text"))
    return str(content or "")


def _responses_chat_request(request: OpenAIResponseRequest) -> OpenAIChatCompletionRequest:
    messages: List[Dict[str, Any]] = []
    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})
    if isinstance(request.input, str):
        messages.append({"role": "user", "content": request.input})
    elif isinstance(request.input, list):
        for item in request.input:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call":
                call = {"id": item.get("call_id") or item.get("id"), "type": "function",
                        "function": {"name": _grouped_name(item.get("namespace"), item.get("name")), "arguments": item.get("arguments") or "{}"}}
                previous = messages[-1] if messages else None
                # Parallel calls belong to one assistant turn: chat templates that alternate roles, or that pair
                # tool results with the turn before them, reject or drop consecutive assistant messages.
                # The same goes for what the model said just before it called a tool.
                if previous and previous.get("role") == "assistant":
                    previous["tool_calls"] = [*(previous.get("tool_calls") or []), call]
                else:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
                continue
            if item.get("type") not in (None, "message", "function_call_output"):
                continue  # reasoning, a hosted search, ...: history that only the provider that wrote it can read
            role = str(item.get("role") or "user")
            content = item.get("content")
            if isinstance(content, list):
                translated = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    value = dict(part)
                    if value.get("type") in ("input_text", "output_text"):
                        value["type"] = "text"
                    elif value.get("type") == "input_image":
                        value["type"] = "image_url"
                        value["image_url"] = value.get("image_url") or value.get("image")
                    translated.append(value)
                content = translated
            if item.get("type") == "function_call_output":
                role = "tool"
                content = _responses_text(item.get("output"))
            messages.append(
                {
                    "role": role,
                    "content": content,
                    "tool_call_id": item.get("call_id"),
                    "name": item.get("name"),
                }
            )
    tools, _ = _responses_tools(request)
    choice = request.tool_choice
    if isinstance(choice, dict) and choice.get("name"):  # one tool, named in the Responses shape
        choice = {"type": "function", "function": {"name": _grouped_name(choice.get("namespace"), choice["name"])}}
    return OpenAIChatCompletionRequest(
        model=request.model,
        profile=request.profile,
        messages=[OpenAIChatMessage(**item) for item in messages],
        tools=tools or None,
        tool_choice=choice if tools else None,
        max_tokens=request.max_output_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )


def _responses_payload(
    request: OpenAIResponseRequest, result: Dict[str, Any], response_id: Optional[str] = None
) -> Dict[str, Any]:
    response_id = response_id or f"resp_localdeploy_{int(time.time() * 1000)}"
    output: List[Dict[str, Any]] = []
    content = str(result.get("response") or "")
    if content:
        output.append(
            {
                "type": "message",
                "id": f"msg_{int(time.time() * 1000)}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": content, "annotations": []}],
            }
        )
    _, grouped = _responses_tools(request)
    for index, tool_call in enumerate(normalize_tool_calls(result.get("tool_calls") or [])):
        function = tool_call.get("function") or {}
        namespace, name = grouped.get(str(function.get("name")), (None, function.get("name")))
        output.append(
            {
                "type": "function_call",
                "id": tool_call.get("id") or f"fc_{index}",
                "call_id": tool_call.get("id") or f"call_{index}",
                **({"namespace": namespace} if namespace else {}),
                "name": name,
                "arguments": function.get("arguments") or "{}",
                "status": "completed",
            }
        )
    metrics = result.get("metrics") or {}
    input_tokens = int(
        metrics.get("prompt_eval_count")
        or metrics.get("prompt_tokens")
        or result.get("estimated_prompt_tokens")
        or 0
    )
    output_tokens = int(
        metrics.get("eval_count")
        or metrics.get("completion_tokens")
        or estimate_tokens_from_chars(len(content))
    )
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": request.model,
        "output": output,
        "output_text": content,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
        "error": None,
        "localdeploy": {
            "backend": result.get("backend"),
            "profile": result.get("profile"),
            "model": result.get("model"),
            "metrics": metrics,
        },
    }


def _responses_sse(event_type: str, payload: Dict[str, Any]) -> str:
    data = {"type": event_type, **payload}
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _merge_tool_call_deltas(
    state: Dict[int, Dict[str, Any]], tool_calls: List[Dict[str, Any]]
) -> None:
    for position, raw in enumerate(tool_calls):
        if not isinstance(raw, dict):
            continue
        try:
            index = int(raw.get("index", position))
        except (TypeError, ValueError):
            index = position
        item = state.setdefault(
            index,
            {"id": raw.get("id") or f"call_localdeploy_{index}", "type": "function", "function": {}},
        )
        if raw.get("id"):
            item["id"] = raw["id"]
        function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
        if function.get("name"):
            item["function"]["name"] = function["name"]
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            item["function"]["arguments"] = item["function"].get("arguments", "") + arguments
        elif arguments is not None:
            item["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)


def _responses_stream_response(
    request: OpenAIResponseRequest, chat_request: OpenAIChatCompletionRequest
) -> StreamingResponse:
    response_id = f"resp_localdeploy_{int(time.time() * 1000)}"
    payload, has_images = openai_request_to_local_payload(chat_request)
    prepared, error_response = prepare_request(
        "vision" if has_images else "chat", payload, require_enabled=True
    )

    def emit_prepared() -> Iterator[str]:
        started_response = {
            "id": response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": "in_progress",
            "model": request.model,
            "output": [],
            "output_text": "",
            "error": None,
        }
        yield _responses_sse("response.created", {"response": started_response})
        yield _responses_sse("response.in_progress", {"response": started_response})
        if error_response or prepared is None:
            message = str((error_response or {}).get("error") or "Request preparation failed.")
            failed = {**started_response, "status": "failed", "error": {"message": message}}
            yield _responses_sse("response.failed", {"response": failed})
            return

        started = time.perf_counter()
        content_chunks: List[str] = []
        tool_state: Dict[int, Dict[str, Any]] = {}
        metrics: Dict[str, Any] = {}
        message_started = False
        message_id = f"msg_{int(time.time() * 1000)}"
        try:
            if prepared["backend"] == "llamacpp" and not prepared.get("tools"):
                backend_events: Iterator[Dict[str, Any]] = iter(
                    [{"content": call_llamacpp(prepared), "tool_calls": [], "metrics": {}}]
                )
            elif prepared["backend"] == "ollama":
                backend_events = stream_ollama_events(prepared)
            else:
                backend_events = stream_openai_compatible(prepared)

            for event in backend_events:
                chunk = str(event.get("content") or "")
                if chunk:
                    if not message_started:
                        message_started = True
                        item = {
                            "type": "message",
                            "id": message_id,
                            "role": "assistant",
                            "status": "in_progress",
                            "content": [],
                        }
                        yield _responses_sse(
                            "response.output_item.added", {"output_index": 0, "item": item}
                        )
                        yield _responses_sse(
                            "response.content_part.added",
                            {
                                "item_id": message_id,
                                "output_index": 0,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            },
                        )
                    content_chunks.append(chunk)
                    yield _responses_sse(
                        "response.output_text.delta",
                        {
                            "item_id": message_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": chunk,
                        },
                    )
                if event.get("tool_calls"):
                    _merge_tool_call_deltas(tool_state, event["tool_calls"])
                if isinstance(event.get("metrics"), dict):
                    metrics.update(event["metrics"])
        except Exception as exc:  # noqa: BLE001 - preserve the SSE error contract
            _note_monitor_request(prepared, prepared["kind"], False, time.perf_counter() - started, error=str(exc))
            failed = {**started_response, "status": "failed", "error": {"message": str(exc)}}
            yield _responses_sse("response.failed", {"response": failed})
            return

        _note_monitor_request(prepared, prepared["kind"], True, time.perf_counter() - started, details={"metrics": metrics})
        content = "".join(content_chunks)
        result = {
            "success": True,
            "backend": prepared["backend"],
            "profile": prepared["profile_name"],
            "model": prepared["model"],
            "response": content,
            "tool_calls": [tool_state[index] for index in sorted(tool_state)],
            "metrics": metrics,
            "estimated_prompt_tokens": prepared["estimated_prompt_tokens"],
        }
        completed = _responses_payload(request, result, response_id=response_id)
        for output_index, item in enumerate(completed["output"]):
            if item["type"] == "message":
                yield _responses_sse(
                    "response.output_text.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "text": content,
                    },
                )
                yield _responses_sse(
                    "response.content_part.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "content_index": 0,
                        "part": item["content"][0],
                    },
                )
            else:
                yield _responses_sse(
                    "response.output_item.added", {"output_index": output_index, "item": item}
                )
                yield _responses_sse(
                    "response.function_call_arguments.done",
                    {
                        "item_id": item["id"],
                        "output_index": output_index,
                        "arguments": item["arguments"],
                    },
                )
            yield _responses_sse(
                "response.output_item.done", {"output_index": output_index, "item": item}
            )
        yield _responses_sse("response.completed", {"response": completed})

    def emit() -> Iterator[str]:
        if error_response or prepared is None:
            yield from emit_prepared()
            return
        _note_monitor_request_started(prepared)
        try:
            yield from emit_prepared()
        finally:
            try:
                from .control import monitor as monitor_mod

                monitor_mod.note_request_end(prepared.get("model"), prepared.get("_monitor_request_id"))
            except Exception:
                pass

    return ClosingStreamingResponse(emit(), media_type="text/event-stream")


def _responses_hub(request: OpenAIResponseRequest, chat_request: OpenAIChatCompletionRequest, dep_id: str,
                   name: Optional[str] = None) -> Any:
    """Translate Responses requests through the hub's guarded chat proxy."""
    from localdeploy.hub.proxy import forward

    body = chat_request.model_dump(exclude_none=True)
    body["model"] = name or request.profile or request.model  # as /v1/chat/completions names it (errors, request log)
    body["stream"] = request.stream
    if request.stream:
        # Engines report token usage on a stream only when asked, and Responses clients track context with it.
        body.setdefault("stream_options", {"include_usage": True})
    upstream = forward(dep_id, "chat", body)
    if upstream.status_code >= 400:
        return upstream
    response_id = f"resp_localdeploy_{int(time.time() * 1000)}"
    no_answer = "The model returned no answer. Try increasing the output token limit or disabling reasoning."

    def result_for(message: Dict[str, Any], usage: Dict[str, Any]) -> Dict[str, Any]:
        return _responses_payload(request, {"response": message.get("content") or "", "tool_calls": message.get("tool_calls") or [],
                                           "metrics": usage}, response_id=response_id)

    def incomplete(usage: Dict[str, Any]) -> Dict[str, Any]:
        """The output token limit ran out before any visible answer (a reasoning model): the Responses API's own
        'incomplete' result, so the client can raise the limit, rather than an error."""
        return {**result_for({}, usage), "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}

    if not request.stream:
        try:
            data = json.loads(upstream.body)
        except (TypeError, ValueError):
            data = None
        if not isinstance(data, dict):
            return JSONResponse(status_code=502, content={"error": {"message": "The model returned invalid JSON.", "type": "localdeploy_error"}})
        choices = data.get("choices") if isinstance(data.get("choices"), list) else []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        if not str(message.get("content") or "").strip() and not message.get("tool_calls"):
            if first.get("finish_reason") == "length":
                return JSONResponse(content=incomplete(usage))
            return JSONResponse(status_code=502, content={"error": {"message": no_answer, "type": "localdeploy_error"}})
        return JSONResponse(content=result_for(message, usage))

    async def events():
        started = {"id": response_id, "object": "response", "status": "in_progress", "model": request.model, "output": []}
        yield _responses_sse("response.created", {"response": started})
        yield _responses_sse("response.in_progress", {"response": started})
        text_parts: List[str] = []
        tool_state: Dict[int, Dict[str, Any]] = {}
        usage: Dict[str, Any] = {}
        buffer = ""
        decoder = codecs.getincrementaldecoder("utf-8")()
        message_id = f"msg_{int(time.time() * 1000)}"
        message_started = False
        completed = False
        finish_reason = None
        try:
            async for chunk in upstream.body_iterator:
                buffer += decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
                buffer = buffer.replace("\r\n", "\n")
                while "\n\n" in buffer:
                    event, buffer = buffer.split("\n\n", 1)
                    data = "\n".join(line[5:].lstrip() for line in event.split("\n") if line.startswith("data:"))
                    if data == "[DONE]":
                        completed = True
                        continue
                    if not data:
                        continue
                    parsed = json.loads(data)
                    if not isinstance(parsed, dict):
                        raise RuntimeError("The model returned an invalid stream.")
                    if parsed.get("error"):
                        error = parsed["error"]
                        raise RuntimeError(str(error.get("message") or error) if isinstance(error, dict) else str(error))
                    if isinstance(parsed.get("usage"), dict):
                        usage.update(parsed["usage"])
                    for choice in parsed.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        if piece:
                            if not message_started:
                                message_started = True
                                yield _responses_sse("response.output_item.added", {"output_index": 0, "item": {"id": message_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []}})
                                yield _responses_sse("response.content_part.added", {"item_id": message_id, "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
                            text_parts.append(piece)
                            yield _responses_sse("response.output_text.delta", {"item_id": message_id, "output_index": 0, "content_index": 0, "delta": piece})
                        if delta.get("tool_calls"):
                            _merge_tool_call_deltas(tool_state, delta["tool_calls"])
            if not completed:
                raise RuntimeError("The model response ended before completion.")
            if not "".join(text_parts).strip() and not tool_state:
                if finish_reason == "length":
                    yield _responses_sse("response.incomplete", {"response": incomplete(usage)})
                    return
                raise RuntimeError(no_answer)
            result = result_for({"content": "".join(text_parts), "tool_calls": [tool_state[i] for i in sorted(tool_state)]}, usage)
            for index, item in enumerate(result["output"]):
                if item["type"] == "message":
                    item["id"] = message_id
                    yield _responses_sse("response.output_text.done", {"item_id": message_id, "output_index": index, "content_index": 0, "text": item["content"][0]["text"]})
                    yield _responses_sse("response.content_part.done", {"item_id": message_id, "output_index": index, "content_index": 0, "part": item["content"][0]})
                else:
                    yield _responses_sse("response.output_item.added", {"output_index": index, "item": item})
                    yield _responses_sse("response.function_call_arguments.done", {"item_id": item["id"], "output_index": index, "arguments": item["arguments"]})
                yield _responses_sse("response.output_item.done", {"output_index": index, "item": item})
            yield _responses_sse("response.completed", {"response": result})
        except Exception as exc:  # noqa: BLE001 - streaming errors are reported as events
            yield _responses_sse("response.failed", {"response": {**started, "status": "failed", "error": {"message": str(exc)}}})
        finally:
            await aclose_quietly(upstream.body_iterator)  # the model's stream: stop it too when the client left

    return ClosingStreamingResponse(events(), media_type="text/event-stream")


@app.post("/v1/responses", response_model=None)
def openai_responses(request: OpenAIResponseRequest) -> Any:
    from localdeploy.hub.routing import Blocked, RoutingError

    chat_request = _responses_chat_request(request)
    requested = request.profile or request.model
    try:
        routed = _hub_route(requested, "responses", request.model_dump(exclude_none=True))
    except (RoutingError, Blocked) as exc:
        return _routing_error(exc)
    hub_target = routed[0] if routed else _profile_passthrough(requested)
    if routed and routed[3].get("chat_template_kwargs"):  # the router turned reasoning on or off
        chat_request = chat_request.model_copy(update={"chat_template_kwargs": routed[3]["chat_template_kwargs"]})
    if hub_target:
        return _with_headers(_responses_hub(request, chat_request, hub_target, routed[1] if routed else None),
                             routed[2] if routed else {})
    if request.stream:
        return _responses_stream_response(request, chat_request)
    payload, has_images = openai_request_to_local_payload(chat_request)
    result = run_local_request("vision" if has_images else "chat", payload)
    if not result.get("success"):
        return openai_error_response(result)
    response = _responses_payload(request, result)
    return response


def parse_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        if lowered.isdigit():
            try:
                return int(lowered)
            except ValueError:
                return value
        try:
            return float(value)
        except ValueError:
            return value
    return value


@app.post("/vision", response_model=LocalLLMResponse)
async def vision(request: Request) -> Dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            data: Dict[str, Any] = {}
            images: List[str] = []
            for key, value in form.multi_items():
                if hasattr(value, "read"):
                    file_bytes = await value.read()
                    images.append(base64.b64encode(file_bytes).decode("ascii"))
                elif key == "images_base64":
                    images.append(str(value))
                else:
                    data[key] = parse_scalar(value)
            data["images_base64"] = images
        else:
            data = await request.json()
    except Exception as exc:
        return make_error_response(error=f"Invalid vision request body: {exc}")

    from starlette.concurrency import run_in_threadpool

    # The model call blocks until the answer is complete: off the event loop, so other requests keep flowing.
    return await run_in_threadpool(run_local_request, "vision", data)


@app.post("/benchmark", response_model=LocalLLMResponse)
def benchmark(request: BenchmarkRequest) -> Dict[str, Any]:
    return run_benchmark(model_dump_compat(request))


# Web UI and control-plane endpoints are additive and opt-out via ENABLE_WEB_UI.
# When disabled, the server behaves exactly as it did before this package existed.
if enable_web_ui():
    import mimetypes

    from fastapi.responses import FileResponse
    from localdeploy.control import router as web_router

    # Static file types come from the Windows registry, where .js can be application/javascript or even
    # text/plain (which browsers refuse for module scripts). Serve the UI's own types the same on every machine.
    for _ext, _type in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"),
                        (".svg", "image/svg+xml"), (".json", "application/json")):
        mimetypes.add_type(_type, _ext)
    app.include_router(web_router)
    app.mount("/ui", StaticFiles(directory=str(web_dir()), html=True), name="ui")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        # Browsers request this on /docs and the API root; without it every
        # page view logs a 404.
        return FileResponse(web_dir() / "favicon.png", media_type="image/png")


# MCP tools at /mcp (streamable HTTP), so agents connect with one URL; ENABLE_MCP=false leaves them out.
if env_bool("ENABLE_MCP", True):
    try:
        from localdeploy.mcp_server import mount as _mount_mcp
    except ImportError:  # a minimal install without the mcp package keeps working without /mcp
        _mount_mcp = None
    if _mount_mcp is not None:
        _mount_mcp(app)


def serve() -> None:
    """Run the API with uvicorn on API_HOST and API_PORT: the one way every launcher starts the gateway, so its address
    is always written down for the clients on this machine (discovery.py)."""
    import uvicorn

    from localdeploy import discovery
    from localdeploy.hub.paths import bring_files_home

    bring_files_home()
    host, port = os.getenv("API_HOST", "127.0.0.1"), env_int("API_PORT", 8000)
    with discovery.announced(host, port):
        uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    serve()

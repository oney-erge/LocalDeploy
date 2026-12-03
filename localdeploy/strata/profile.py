"""Strata profiles: one generic description of "a model Strata can serve".

A profile (a ``config.json`` entry with ``"backend": "strata"``) carries a
``strata`` block. This module turns that block into ``strata launch`` flags and
builds new profiles from catalog entries. It knows nothing about any particular
model; the model is whatever ``family``/``model`` (or ``model_path``) names.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PORT = 8080
DEFAULT_CONTEXT = 131072

# KV bytes relative to int8, from Strata's own docs (docs/DETAILS.md "KV cache").
KV_FACTOR = {"int8": 1.0, "fp8": 1.0, "k8v8": 1.0, "fp16": 2.0, "q4_0": 0.5, "k8v4": 0.77}

# strata block key -> `strata launch` flag, in the order they are emitted.
_VALUE_FLAGS: Tuple[Tuple[str, str], ...] = (
    ("family", "--family"),
    ("model", "--model"),
    ("model_path", "--model-path"),
    ("custom_label", "--custom-label"),
    ("data_dir", "--data-dir"),
    ("context", "--context"),
    ("kv", "--kv"),
    ("vision", "--vision"),
    ("parallel", "--parallel"),
    ("mtp", "--mtp"),
    ("drafting", "--drafting"),
    ("draft_vocab", "--draft-vocab"),
    ("gpu", "--gpu"),
    ("tune", "--tune"),
    ("access", "--access"),
    ("listen", "--listen"),
    ("port", "--port"),
)

# Convenience keys that are really engine settings passed through `--set KEY=VALUE`.
_SET_ALIASES = {"ple_io": "ple-io", "kv_streaming": "kv-streaming"}


def strata_block(profile: Dict[str, Any]) -> Dict[str, Any]:
    block = profile.get("strata")
    return dict(block) if isinstance(block, dict) else {}


def is_strata(profile: Optional[Dict[str, Any]]) -> bool:
    return bool(profile) and str(profile.get("backend", "")).lower() == "strata"


def port_of(profile: Dict[str, Any]) -> int:
    port = strata_block(profile).get("port")
    if port:
        return int(port)
    match = re.search(r":(\d+)(?:/|$)", str(profile.get("base_url") or ""))
    return int(match.group(1)) if match else DEFAULT_PORT


def base_url_of(profile: Dict[str, Any]) -> str:
    return str(profile.get("base_url") or f"http://127.0.0.1:{port_of(profile)}").rstrip("/")


def context_of(profile: Dict[str, Any]) -> int:
    return int(strata_block(profile).get("context") or profile.get("context_limit") or DEFAULT_CONTEXT)


def context_label(tokens: int) -> str:
    """131072 -> '128k', 65536 -> '64k', 100000 -> '100000'."""
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def validate(block: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not block.get("model_path") and not (block.get("family") and block.get("model")):
        errors.append("A Strata profile needs either family + model, or model_path.")
    if block.get("context") is not None and int(block["context"]) < 1024:
        errors.append("context must be at least 1024 tokens.")
    if block.get("kv") is not None and str(block["kv"]).lower() not in KV_FACTOR:
        errors.append(f"kv must be one of {', '.join(sorted(KV_FACTOR))}.")
    if block.get("parallel") is not None and not 1 <= int(block["parallel"]) <= 64:
        errors.append("parallel must be between 1 and 64.")
    return errors


def set_pairs(block: Dict[str, Any]) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for key, setting in _SET_ALIASES.items():
        if block.get(key) not in (None, ""):
            pairs[setting] = str(block[key])
    for key, value in (block.get("set") or {}).items():
        pairs[str(key)] = str(value)
    return pairs


def launch_flags(block: Dict[str, Any]) -> List[str]:
    """The model/runtime flags of `strata launch` for this block (no --yes/--plan/... control flags)."""
    flags: List[str] = []
    for key, flag in _VALUE_FLAGS:
        value = block.get(key)
        if value is None or value == "":
            continue
        flags += [flag, str(value)]
    for key, value in set_pairs(block).items():
        flags += ["--set", f"{key}={value}"]
    return flags


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "model"


def profile_name_for(entry: Dict[str, Any], context: int) -> str:
    return f"strata_{slug(entry.get('slug') or entry.get('title') or entry.get('id'))}_{context_label(context)}"


def build_profile(entry: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """A ready-to-save profile for a catalog entry. ``overrides`` may set any strata-block key."""
    overrides = dict(overrides or {})
    context = int(overrides.pop("context", None) or entry.get("default_context") or DEFAULT_CONTEXT)
    block: Dict[str, Any] = {
        "catalog_id": entry.get("id"),
        "family": entry.get("family"),
        "model": entry.get("model"),
        "context": context,
        "kv": "int8",
        "parallel": 1,
        "vision": "on",  # Strata picks the GPU reader on 24 GB+ cards, the CPU reader below; Kilo users paste screenshots
        "drafting": "auto",
        "port": DEFAULT_PORT,
        "access": "local",
        "tune": "skip",
    }
    if entry.get("model_path"):
        block.update(model_path=entry["model_path"], custom_label=entry.get("custom_label"))
    block.update({k: v for k, v in overrides.items() if k in {*dict(_VALUE_FLAGS), "ple_io", "kv_streaming", "set", "target_tps", "fallback"}})
    block = {k: v for k, v in block.items() if v is not None}
    name = overrides.get("name") or profile_name_for(entry, context)
    port = int(block.get("port") or DEFAULT_PORT)
    label = context_label(context)
    served = overrides.get("served_model_id") or f"{entry.get('slug') or slug(entry.get('title'))}-{label}"
    reasoning = bool(entry.get("reasoning", True))
    profile: Dict[str, Any] = {
        "name": name,
        "backend": "strata",
        "model_id": served,
        "base_url": f"http://127.0.0.1:{port}",
        "enabled": True,
        "description": f"{entry.get('title') or served} served by Strata ({label} context, {block.get('kv', 'int8')} KV).",
        "supports_vision": bool(entry.get("vision")) and str(block.get("vision", "off")).lower() != "off",
        "max_images": 64 if str(block.get("vision", "off")).lower() != "off" else 0,
        "context_limit": context,
        "safe_context_limit": context,
        "max_prompt_chars": max(int(context * 8), 1_000_000),  # a guard against absurd bodies; the context window is the real limit
        "max_output_tokens": min(32768, max(2048, context // 4)),
        "temperature": None,
        "top_p": None,
        "timeout_seconds": 86400,  # one agent turn may legitimately think and write for hours
        "slow_response_seconds": 900,
        "notes": entry.get("notes") or "Created from the Strata catalog.",
        "quantization": entry.get("model"),
        "kv_cache_type_k": block.get("kv", "int8"),
        "kv_cache_type_v": block.get("kv", "int8"),
        "mmap": True,
        "think": True if reasoning else None,
        "strata": block,
    }
    block.setdefault("long_running", True)
    if overrides.get("description"):
        profile["description"] = overrides["description"]
    return name, profile

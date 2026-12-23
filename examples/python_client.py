"""Minimal Python client examples for LocalDeploy.

Start LocalDeploy first, then:
    python examples/python_client.py
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import requests

BASE_URL = os.getenv("LOCALDEPLOY_BASE_URL", "http://127.0.0.1:8000")


def api_token() -> str:
    return os.getenv("LOCALDEPLOY_API_TOKEN") or os.getenv("API_TOKEN") or ""


def auth_headers() -> Dict[str, str]:
    token = api_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def list_models() -> List[str]:
    """The models that chat. Others embed, rerank or decide."""
    response = requests.get(f"{BASE_URL}/v1/models", headers=auth_headers(), timeout=10)
    response.raise_for_status()
    return [model["id"] for model in response.json()["data"] if model["localdeploy"]["kind"] == "chat"]


def chat(prompt: str, model: str) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 128}
    response = requests.post(f"{BASE_URL}/v1/chat/completions", json=body, headers=auth_headers(), timeout=180)
    if not response.ok:
        raise RuntimeError(response.json()["error"]["message"])
    return response.json()["choices"][0]["message"]["content"]


def openai_sdk_chat(prompt: str, model: str) -> str:
    """Use the official openai SDK against LocalDeploy's OpenAI-compatible endpoint.

    Install the SDK first: pip install openai
    """
    try:
        from openai import OpenAI
    except ImportError:
        return "(openai SDK not installed; pip install openai)"

    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=api_token() or "not-used-locally")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=128,
    )
    return response.choices[0].message.content or ""


def main() -> int:
    try:
        models = list_models()
    except requests.RequestException as exc:
        print(f"Could not reach LocalDeploy at {BASE_URL}: {exc}")
        print("Start it with: localdeploy   (or run.bat, run.command or run.sh in a source checkout)")
        return 1
    if not models:
        print("There is no model yet. Get one:  localdeploy pick chat")
        return 1

    print(f"Models: {', '.join(models)}")
    print()

    print("requests ->")
    print(chat("Reply with one short sentence: what is your role?", models[0]))
    print()

    print("OpenAI SDK ->")
    print(openai_sdk_chat("Name three small open-weight LLMs.", models[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

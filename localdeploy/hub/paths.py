"""Where the hub keeps its state, managed models, engine builds and logs. Every path can be overridden."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent.parent


def shown(path: object) -> str:
    """A path to show in the UI: the home folder as ~, so a screen share or screenshot does not show the user name."""
    text, home = str(path), str(Path.home())
    if text.lower().startswith(home.lower()) and text[len(home):len(home) + 1] in ("", "/", "\\"):
        return "~" + text[len(home):]
    return text


def data_dir() -> Path:
    configured = os.getenv("LOCALDEPLOY_DATA_DIR")
    if configured:
        path = Path(configured).expanduser()
    elif sys.platform == "win32":
        path = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "LocalDeploy"
    else:
        path = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "localdeploy"
    path.mkdir(parents=True, exist_ok=True)
    return path


def state_db() -> Path:
    return data_dir() / "hub.sqlite3"


def models_dir() -> Path:
    """Models LocalDeploy downloads itself. Files here are LocalDeploy's own, so deleting them needs no extra confirmation."""
    path = Path(os.getenv("LOCALDEPLOY_MODELS_DIR") or data_dir() / "models").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def engines_dir() -> Path:
    path = data_dir() / "engines"
    path.mkdir(parents=True, exist_ok=True)
    return path


def slots_dir() -> Path:
    path = data_dir() / "slots"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = Path(os.getenv("LOCALDEPLOY_HUB_LOGS") or APP_DIR / "logs" / "hub")
    path.mkdir(parents=True, exist_ok=True)
    return path


def ollama_models_dir() -> Path:
    return Path(os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser()


def hf_cache_dir() -> Path:
    if os.getenv("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.getenv("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def token_file() -> Path:
    """The gateway's API token, readable by local clients (Kilo, OpenCode) through a file reference
    instead of being copied into their config files."""
    return data_dir() / "api-token"

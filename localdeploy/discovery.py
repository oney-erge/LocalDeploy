"""Where the running gateway is: the gateway writes it down, and every client on this machine reads it.

Without it each client assumed port 8000. LocalDeploy moves to the next free port when another program holds that one, so
the command line, the MCP server and other tools then reported "not running" while it was. The file is
``gateway.json`` in LocalDeploy's data folder, the same place for every install, and it is only believed while the
process that wrote it is still there.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, NamedTuple, Optional

from . import __version__
from .machine import loopback
from .utils import api_client_base_url, api_token, app_home

FORMAT = 1


class Connection(NamedTuple):
    url: str
    token: str
    found: bool  # a gateway wrote down this address and still runs


def path() -> Path:
    from .hub import paths

    return paths.data_dir() / "gateway.json"


def _started(pid: int) -> Optional[float]:
    """When this process started, which tells it from a later one that got the same id."""
    import psutil

    try:
        return round(psutil.Process(pid).create_time(), 1)
    except (psutil.Error, OSError, ValueError):
        return None


def running() -> Optional[Dict[str, Any]]:
    """What the running gateway wrote down, or None when none runs. A file left by a gateway that was killed names a
    process that is gone, or another one that now has its id."""
    try:
        found = json.loads(path().read_text(encoding="utf-8"))
        alive = _started(int(found["pid"])) == found["process_started"]
        return found if alive and loopback.url_accepts(found["url"]) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def auth_headers() -> Dict[str, str]:
    token = connect().token
    return {"X-API-Token": token} if token else {}


@contextmanager
def announced(host: str, port: int) -> Iterator[None]:
    """Write down this gateway's address while it runs. The first of two gateways keeps the place."""
    if running() is not None:
        yield
        return
    from .hub.clients import write_token_file
    from .hub.paths import token_file

    if api_token():
        write_token_file()
    record = {"format": FORMAT, "url": api_client_base_url(host, port), "pid": os.getpid(), "process_started": _started(os.getpid()),
              "version": __version__, "home": str(app_home()), "token_file": str(token_file()) if api_token() else None}
    target = path()
    try:
        partial = target.with_name(f"{target.name}.{os.getpid()}")
        partial.write_text(json.dumps(record, indent=2), encoding="utf-8")
        partial.replace(target)
    except OSError:  # an address nobody can look up is no reason not to serve
        yield
        return
    try:
        yield
    finally:
        try:
            if json.loads(target.read_text(encoding="utf-8")).get("pid") == os.getpid():
                target.unlink()
        except (OSError, ValueError):
            pass


def connect() -> Connection:
    """The gateway a client on this machine should call, and the token it asks for. LOCALDEPLOY_URL and API_TOKEN win;
    then what the running gateway wrote down; then the address and token configured in the home folder's .env."""
    from dotenv import dotenv_values

    env_file = app_home() / ".env"
    configured = {**(dotenv_values(env_file) if env_file.is_file() else {}), **os.environ}
    here = running() if not os.getenv("LOCALDEPLOY_URL") else None
    url = os.getenv("LOCALDEPLOY_URL") or (here or {}).get("url") or api_client_base_url(
        configured.get("API_HOST") or "127.0.0.1", configured.get("API_PORT") or "8000")
    token = os.getenv("API_TOKEN") or ""
    if not token and here and here.get("token_file"):
        try:
            token = Path(here["token_file"]).read_text(encoding="utf-8")
        except OSError:
            pass
    return Connection(url.rstrip("/"), (token or configured.get("API_TOKEN") or "").strip(), here is not None)

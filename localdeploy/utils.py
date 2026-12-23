from __future__ import annotations

import base64
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel


T = TypeVar("T")


class BackendCallError(Exception):
    pass


# The folder the package is in: the repo root of a source checkout, site-packages for an install. State never belongs
# in it by itself; ask app_home().
INSTALL_ROOT = Path(__file__).resolve().parent.parent


def app_home() -> Path:
    """Directory for runtime state: .env, config.json, logs/, reports/.

    Precedence: LOCALDEPLOY_HOME env var; a source checkout's repo root
    (unchanged historical behavior for `git clone` users); otherwise
    ~/.localdeploy for pip/pipx installs, where site-packages isn't a sane
    or writable place to keep state.
    """
    configured = os.getenv("LOCALDEPLOY_HOME")
    if configured and configured.strip():
        return Path(configured).expanduser()
    if (INSTALL_ROOT / "config.example.json").is_file():
        return INSTALL_ROOT
    return Path.home() / ".localdeploy"


LOG_BYTES = 20_000_000


def program_log(path: Path) -> BinaryIO:
    """The file a program that LocalDeploy starts writes its output to, continued from the last start. A large one is put
    aside as ``<name>.old.log`` first, in place of the one before: a server that is started often reached 695 MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if path.stat().st_size > LOG_BYTES:
            path.replace(path.with_suffix(".old.log"))
    except OSError:
        pass  # no log yet, or the program before still writes to it
    return open(path, "ab", buffering=0)


FILE_BUSY_SECONDS = 2.0
_shared_files = threading.Lock()


def _in_turn(action: Callable[[], T]) -> T:
    """Windows does not replace a file that somebody reads at that moment, or open one that is being replaced. Within this
    program reading and replacing take turns; another one (the command line, an editor) is done within milliseconds."""
    with _shared_files:
        until = time.monotonic() + FILE_BUSY_SECONDS
        while True:
            try:
                return action()
            except PermissionError:
                if os.name != "nt" or time.monotonic() > until:
                    raise
                time.sleep(0.005)


def read_shared(path: Path) -> str:
    """The text of a file that others may replace meanwhile. A byte-order mark (Notepad, Windows PowerShell 5.1) is left out."""
    return _in_turn(lambda: path.read_text(encoding="utf-8-sig"))


def write_shared(path: Path, text: str) -> None:
    """Replace a file that others read: they see the old text or the new one, never half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        _in_turn(lambda: os.replace(partial, path))
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def web_dir() -> Path:
    """The static web UI, shipped as package data (localdeploy/web)."""
    return Path(__file__).resolve().parent / "web"


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not str(value).strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def prompt_guard_chars(context: int) -> int:
    """How many characters a model with this context window is sent at most. A guard against absurd bodies only: the
    window itself is the real limit, and the engine says so when a prompt does not fit."""
    return max(int(context) * 8, 1_000_000)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not str(value).strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def require_gpu_only() -> bool:
    return env_bool("REQUIRE_GPU_ONLY", False)


def enable_web_ui() -> bool:
    return env_bool("ENABLE_WEB_UI", True)


def enable_strata() -> bool:
    """Strata is a local OpenAI-compatible runtime; it is on unless switched off."""
    return env_bool("ENABLE_STRATA", True)


def offline_mode() -> bool:
    """When true, the server makes no outbound internet calls (Hugging Face
    update checks are skipped). Local backend calls to loopback are unaffected.
    LocalDeploy has no telemetry; this is a hard, verifiable guarantee."""
    return env_bool("OFFLINE", False)


def api_token() -> str:
    """Optional shared secret. When set (API_TOKEN), the HTTP API requires it;
    when empty (default), there is no auth and zero overhead. Opt-in security."""
    return (os.getenv("API_TOKEN") or "").strip()


OWN_AGENT = "LocalDeploy"


def api_auth_headers() -> Dict[str, str]:
    """Headers for bundled clients calling LocalDeploy's own HTTP API. The name keeps them out of the note about
    programs that call older routes (retired.py)."""
    token = api_token()
    return {"User-Agent": OWN_AGENT, **({"X-API-Token": token} if token else {})}


def api_client_base_url(host: str | None = None, port: str | int | None = None) -> str:
    """Build a usable client URL from API bind settings.

    Wildcard bind addresses are not portable connection targets, and IPv6
    literals need brackets when embedded in a URL.
    """
    resolved_host = (host if host is not None else os.getenv("API_HOST", "127.0.0.1")).strip()
    if resolved_host in {"", "0.0.0.0", "::"}:
        resolved_host = "127.0.0.1"
    url_host = resolved_host
    if ":" in url_host and not (url_host.startswith("[") and url_host.endswith("]")):
        url_host = f"[{url_host}]"
    resolved_port = port if port is not None else os.getenv("API_PORT", "8000")
    return f"http://{url_host}:{resolved_port}"


def model_dump_compat(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def model_validate_compat(model_cls: Any, data: Dict[str, Any]) -> BaseModel:
    if hasattr(model_cls, "model_validate"):
        return model_cls.model_validate(data)
    return model_cls(**data)


def image_type(data: str) -> str:
    """The media type of a base64 image, from its first bytes."""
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


def is_loopback_url(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url)
    except Exception:
        return False
    hostname = (parsed.hostname or "").lower()
    return parsed.scheme in {"http", "https"} and hostname in {"localhost", "127.0.0.1", "::1"}


def strip_trailing_slash(url: str) -> str:
    return url.rstrip("/")


def get_backend_base_url(profile: Dict[str, Any], backend: str) -> str:
    if backend == "ollama":
        base_url = profile.get("base_url") or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    elif backend == "llamacpp":
        base_url = profile.get("base_url") or os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080")
    elif backend == "lmstudio":
        base_url = profile.get("base_url") or os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234")
    elif backend == "docker":
        base_url = profile.get("base_url") or os.getenv("DOCKER_MODEL_RUNNER_BASE_URL", "http://127.0.0.1:12434")
    elif backend == "vllm":
        base_url = profile.get("base_url") or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8001")
    elif backend == "openai":
        base_url = profile.get("base_url") or os.getenv("OPENAI_COMPAT_BASE_URL", "http://127.0.0.1:8001")
    elif backend == "strata":
        base_url = profile.get("base_url") or os.getenv("STRATA_BASE_URL", "http://127.0.0.1:8080")
    else:
        raise BackendCallError(f"Unsupported backend '{backend}'.")
    base_url = strip_trailing_slash(str(base_url))
    if not is_loopback_url(base_url):
        raise BackendCallError(
            f"Refusing to call non-local backend URL '{base_url}'. Only localhost or 127.0.0.1 are allowed."
        )
    return base_url


def iter_routes(routes: Any, prefix: str = "") -> Iterator[Any]:
    """Every route of an app or router, with included routers expanded.

    FastAPI 0.165 keeps an included router as one entry in ``app.routes`` instead of copying its routes, so a plain
    loop over ``app.routes`` misses them. Yields ``(path, route)`` pairs with the include prefix applied.
    """
    for route in routes:
        original = getattr(route, "original_router", None)
        if original is not None:
            context = getattr(route, "include_context", None)
            yield from iter_routes(original.routes, prefix + str(getattr(context, "prefix", "") or ""))
        else:
            yield prefix + str(getattr(route, "path", "") or ""), route

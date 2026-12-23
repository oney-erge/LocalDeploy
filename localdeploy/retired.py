"""Older routes that something newer does better. They work in this version, and version ``GONE_IN`` removes them.

This table is the only list. From it come the marks in /docs, the page docs/API.md, the headers of every answer
(``Deprecation``, RFC 9745, and ``X-LocalDeploy-Use``), and Doctor's note that names the program still calling one.
A route is here only when its replacement does the same job; tests/test_retired.py checks that each one exists.
"""
from __future__ import annotations

from collections import Counter
import threading
from typing import Any, Dict, List

from .utils import OWN_AGENT, iter_routes

GONE_IN = "0.12"
SINCE = "@1797984000"  # 2026-12-23, in the form the Deprecation header wants

_CHAT, _RECOMMEND, _FIT = "POST /v1/chat/completions", "GET /hub/recommend", "GET /hub/discover-estimate"
ROUTES: Dict[str, str] = {
    "POST /chat": _CHAT,
    "POST /vision": _CHAT,
    "POST /estimate": _CHAT,
    "POST /benchmark": "POST /benchmark/run",
    "POST /benchmark/context-sweep": "POST /benchmark/run",
    "POST /profiles/upsert": "POST /hub/deployments",
    "POST /profiles/delete": "DELETE /hub/deployments/{dep_id}",
    "POST /models/pull": "POST /hub/get-and-run",
    "POST /models/serve": "POST /hub/deployments/{dep_id}/start",
    "POST /models/switch": "POST /hub/names",
    "POST /models/delete": "POST /hub/library/delete",
    "GET /registry/installed": "GET /hub/library",
    "GET /registry/providers": "GET /hub/external",
    "POST /registry/search-models": "GET /hub/discover",
    "POST /registry/search-ollama-library": "GET /hub/discover",
    "POST /registry/library-tags": "GET /hub/discover/{source}/{key}",
    "POST /registry/check-updates": "GET /hub/discover",
    "POST /registry/recommend": _RECOMMEND,
    "POST /registry/starter-pack": _RECOMMEND,
    "POST /system/recommend": _RECOMMEND,
    "POST /system/recommend/stream": _RECOMMEND,
    "POST /system/bakeoff/run": "POST /hub/compare",
    "POST /system/fit-check": "POST /hub/deployments/{dep_id}/estimate",
    "POST /system/fit-batch": _FIT,
    "POST /system/fit-table": _FIT,
    "POST /system/quant-advisor": _FIT,
    "GET /system/status": "GET /hub/running",
    "GET /system/ollama-status": "GET /hub/engines",
    "POST /system/install-ollama": "POST /hub/engines/{name}/install",
    "POST /system/community/preview": "GET /hub/accuracy",
    "POST /system/community/export": "GET /hub/accuracy",
}

_lock = threading.Lock()
_calls: Counter = Counter()
_MOST = 50  # callers name themselves, so one that changes its name each time cannot fill the memory


def mark(app: Any) -> None:
    """Shows them as deprecated in /docs and in the OpenAPI file."""
    for path, route in iter_routes(app.routes):
        if any(f"{method} {path}" in ROUTES for method in getattr(route, "methods", None) or ()):
            route.deprecated = True


def calls() -> List[Dict[str, Any]]:
    """Which program called which of them since the gateway started."""
    with _lock:
        found = _calls.most_common()
    return [{"program": program, "route": route, "use": ROUTES[route], "times": times} for (program, route), times in found]


class Notice:
    """ASGI middleware: says in the answer what replaces the route, and remembers who asked."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        route = f"{scope['method']} {scope['path']}" if scope["type"] == "http" else ""
        if route not in ROUTES:
            await self.app(scope, receive, send)
            return
        program = dict(scope["headers"]).get(b"user-agent", b"").decode("latin-1")[:80] or "a program without a name"
        if program != OWN_AGENT:
            with _lock:
                if len(_calls) < _MOST or (program, route) in _calls:
                    _calls[(program, route)] += 1
        said = [(b"deprecation", SINCE.encode()), (b"x-localdeploy-use", ROUTES[route].encode())]

        async def answer(message: Dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message["headers"], *said]}
            await send(message)

        await self.app(scope, receive, answer)

"""A streamed answer stops the model when the client goes away (Stop in Chat, a closed agent)."""
from __future__ import annotations

from typing import Any, Dict, List

import anyio
from starlette.responses import StreamingResponse

from localdeploy.hub import proxy
from localdeploy.streaming import ClosingStreamingResponse


def _serve_until_disconnect(response: Any, chunks_before_leaving: int = 3) -> List[Dict[str, Any]]:
    """Run an ASGI response against a client that disconnects after a few body chunks."""
    sent: List[Dict[str, Any]] = []

    async def main() -> None:
        left = anyio.Event()

        async def receive() -> Dict[str, Any]:
            await left.wait()
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            sent.append(message)
            if sum(1 for m in sent if m["type"] == "http.response.body") >= chunks_before_leaving:
                left.set()
            await anyio.sleep(0)

        with anyio.fail_after(10):
            await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)

    anyio.run(main)
    return sent


def _endless(closed: List[bool]):
    try:
        while True:
            yield b"data: token\n\n"
    finally:
        closed.append(True)


def test_an_endless_stream_is_closed_when_the_client_leaves():
    # Something still refers to the generator, as in the running gateway, where a Stop left llama.cpp generating for
    # minutes: Starlette's own response then never runs its finally; this one closes it.
    closed: List[bool] = []
    answer = _endless(closed)
    sent = _serve_until_disconnect(ClosingStreamingResponse(answer, media_type="text/event-stream"))
    assert closed == [True], "the generator's finally ran: the engine's connection is closed, not left to the GC"
    assert sum(1 for m in sent if m["type"] == "http.response.body") >= 3

    left_open: List[bool] = []
    kept = _endless(left_open)
    _serve_until_disconnect(StreamingResponse(kept, media_type="text/event-stream"))
    assert left_open == [], "what this guards against: a plain StreamingResponse leaves it to the garbage collector"


class _Upstream:
    """An engine that keeps generating until its connection is closed."""

    ok = True
    status_code = 200
    headers = {"content-type": "text/event-stream"}

    def __init__(self) -> None:
        self.closed = False

    def iter_content(self, chunk_size=None):
        while not self.closed:
            yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'

    def close(self) -> None:
        self.closed = True


def test_the_hub_relay_releases_the_model_when_the_client_leaves():
    upstream = _Upstream()
    finished: List[bool] = []
    response = proxy._relay(upstream, True, done=finished.append)  # noqa: SLF001
    _serve_until_disconnect(response)
    assert upstream.closed, "llama.cpp stops generating when its connection closes"
    assert finished == [False], "the scheduler is released at once, and the answer is not counted as maybe still running"


def test_through_the_gateway_app_the_model_is_released_when_the_client_leaves():
    """The same through the gateway's middleware, where the abandoned generator used to stay alive."""
    import api_server

    upstream = _Upstream()
    finished: List[bool] = []
    path = "/__test_stream_disconnect"
    api_server.app.add_api_route(path, lambda: proxy._relay(upstream, True, done=finished.append), methods=["GET"])  # noqa: SLF001
    try:
        sent: List[Dict[str, Any]] = []

        async def main() -> None:
            left = anyio.Event()
            asked = {"done": False}

            async def receive() -> Dict[str, Any]:
                if not asked["done"]:
                    asked["done"] = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                await left.wait()
                return {"type": "http.disconnect"}

            async def send(message: Dict[str, Any]) -> None:
                sent.append(message)
                if sum(1 for m in sent if m["type"] == "http.response.body") >= 3:
                    left.set()
                await anyio.sleep(0)

            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                     "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
                     "root_path": "", "headers": [(b"host", b"127.0.0.1:8000")], "client": ("127.0.0.1", 50000),
                     "server": ("127.0.0.1", 8000)}
            with anyio.fail_after(10):
                await api_server.app(scope, receive, send)

        anyio.run(main)
        assert sent and sent[0].get("status") == 200
        assert upstream.closed and finished == [False]
    finally:
        api_server.app.router.routes[:] = [r for r in api_server.app.router.routes if getattr(r, "path", None) != path]

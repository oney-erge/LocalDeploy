"""Streamed answers that stop the model when the client goes away.

Starlette runs a blocking generator in a worker thread and, when the client disconnects, stops waiting for it without
closing it: the generator's ``finally`` (closing the engine's connection, releasing the scheduler) runs only when the
garbage collector gets to it. Until then the engine keeps generating for nobody. Measured with llama.cpp: after Stop
in Chat, a small model kept its only slot busy for minutes (160,000 tokens of an abandoned answer), every other request
waited behind it, and the deployment could not be stopped because its request still counted as running.

``ClosingStreamingResponse`` closes its content when the response ends for any reason. Each ``next()`` runs in a
thread whose cancellation waits for it to return (anyio's default), so the generator is always paused at a ``yield``
when it is closed, and its ``finally`` runs at once.
"""
from __future__ import annotations

import codecs
from typing import Any, AsyncIterator, Iterator, TypeVar

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Send

T = TypeVar("T")


class _Exhausted(Exception):
    """StopIteration cannot cross from a worker thread into a coroutine."""


def _next(iterator: Iterator[T]) -> T:
    try:
        return next(iterator)
    except StopIteration:
        raise _Exhausted from None


async def closing_iterator(iterator: Iterator[T]) -> AsyncIterator[T]:
    """Iterate a blocking generator in worker threads; close it when iteration stops, finished or not."""
    try:
        while True:
            try:
                item = await anyio.to_thread.run_sync(_next, iterator)
            except _Exhausted:
                return
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(close)


async def aclose_quietly(iterator: Any) -> None:
    """Close an async iterator another stream was reading from, even while the caller is being cancelled."""
    aclose = getattr(iterator, "aclose", None)
    if aclose is not None:
        with anyio.CancelScope(shield=True):
            try:
                await aclose()
            except Exception:  # noqa: BLE001 - closing is cleanup; the response is already over
                pass


async def event_data(chunks: AsyncIterator[Any]) -> AsyncIterator[str]:
    """The data of each server-sent event of a stream, once the event is complete. OpenAI's last one is "[DONE]"."""
    decode = codecs.getincrementaldecoder("utf-8")().decode
    buffer = ""
    async for chunk in chunks:
        buffer = (buffer + (decode(chunk) if isinstance(chunk, bytes) else chunk)).replace("\r\n", "\n")
        while "\n\n" in buffer:
            event, buffer = buffer.split("\n\n", 1)
            data = "\n".join(line[5:].lstrip() for line in event.split("\n") if line.startswith("data:"))
            if data:
                yield data


class ClosingStreamingResponse(StreamingResponse):
    """A ``StreamingResponse`` that closes its content when the response ends, also when the client disconnects."""

    def __init__(self, content: Any, *args: Any, **kwargs: Any) -> None:
        if not hasattr(content, "__aiter__"):
            content = closing_iterator(iter(content))
        super().__init__(content, *args, **kwargs)

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await aclose_quietly(self.body_iterator)

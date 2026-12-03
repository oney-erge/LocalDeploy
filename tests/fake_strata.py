"""A tiny stand-in for a Strata server (OpenAI + Anthropic protocol, SSE, tools, reasoning).

Lets tests exercise streaming, tool calls and reasoning end to end without a GPU or a model.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional


class FakeStrata:
    def __init__(self, ready: bool = True, model_id: str = "fake-strata-model") -> None:
        self.ready = ready
        self.model_id = model_id
        self.requests: List[Dict[str, Any]] = []
        self.reasoning = "Let me think. "
        self.answer = "Hello from Strata."
        self.empty_answer = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # silence
                pass

            def _send(self, status: int, body: Any, content_type: str = "application/json") -> None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send(200, {"status": "ok" if outer.ready else "loading"})
                elif self.path == "/v1/models":
                    self._send(200, {"object": "list", "data": [{"id": outer.model_id, "object": "model", "context_length": 131072}]})
                elif self.path == "/metrics":
                    self._send(200, {"live_tok_s": 55.2, "gpu_util": 41, "ram_used_bytes": 30_000_000_000, "state": "idle"})
                elif self.path == "/slots":
                    self._send(200, [{"id": 0, "n_ctx": 131072, "is_processing": False}])
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.requests.append({"path": self.path, "body": body, "headers": dict(self.headers)})
                if self.path == "/v1/chat/completions":
                    self._chat(body)
                elif self.path == "/v1/messages":
                    self._messages(body)
                else:
                    self._send(404, {"error": "not found"})

            def _chat(self, body: Dict[str, Any]) -> None:
                tools = body.get("tools")
                usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                         "completion_tokens_details": {"reasoning_tokens": 12}}
                if not body.get("stream"):
                    message: Dict[str, Any] = {"role": "assistant", "content": "" if outer.empty_answer else outer.answer,
                                               "reasoning_content": outer.reasoning}
                    finish = "stop"
                    if tools:
                        message["content"] = None
                        message["tool_calls"] = [{"id": "call_1", "type": "function",
                                                  "function": {"name": tools[0]["function"]["name"], "arguments": json.dumps({"path": "a.py"})}}]
                        finish = "tool_calls"
                    self._send(200, {"id": "chatcmpl-fake", "object": "chat.completion", "model": body.get("model"),
                                     "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})
                    return
                events: List[str] = [": keep-alive"]

                def chunk(delta: Dict[str, Any], finish: Optional[str] = None) -> str:
                    return "data: " + json.dumps({"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": body.get("model"),
                                                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

                events.append(chunk({"role": "assistant"}))
                events.append(chunk({"reasoning_content": outer.reasoning}))
                if tools:
                    events.append(chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                         "function": {"name": tools[0]["function"]["name"], "arguments": '{"path":'}}]}))
                    events.append(chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "a.py"}'}}]}))
                    events.append(chunk({}, "tool_calls"))
                else:
                    for word in outer.answer.split(" "):
                        events.append(chunk({"content": word + " "}))
                    events.append(chunk({}, "stop"))
                events.append("data: " + json.dumps({"id": "chatcmpl-fake", "object": "chat.completion.chunk", "choices": [], "usage": usage}) + "\n\n")
                events.append("data: [DONE]\n\n")
                payload = "".join(events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _messages(self, body: Dict[str, Any]) -> None:
                self._send(200, {"id": "msg_fake", "type": "message", "role": "assistant", "model": body.get("model"),
                                 "content": [{"type": "text", "text": outer.answer}], "stop_reason": "end_turn",
                                 "usage": {"input_tokens": 10, "output_tokens": 5}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeStrata":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()

# SPDX-License-Identifier: MIT
"""A fake xllama LAN API for tests and for trying xlr without a console.

It speaks the part of the contract xlr uses (xllama ``docs/api-endpoint.md``,
v1.10), deterministically, with no model:

- ``GET /health`` and ``GET /v1/models`` (one active chat model by default);
- ``POST /v1/chat/completions``, JSON or SSE. A stream starts with a role
  delta, then ``content`` (and ``reasoning_content``) deltas, then a chunk with
  ``finish_reason`` and ``usage`` (``prompt_tokens_details.cached_tokens``,
  ``completion_tokens_details.reasoning_tokens``), then ``data: [DONE]``. A tool
  proposal is one delta with ``tool_calls``. ``: keepalive`` comments are sent
  while a reply is slow;
- one compute slot: a request while another is running gets ``503 busy``.

What it answers is scripted by markers in the last user message, so a test
(or a person) can pick a path:

==================  =========================================================
``[read PATH]``     propose ``read_file`` (when tools are offered)
``[write PATH]``    propose ``write_file`` with ``content: "hi"``
``[shell CMD]``     propose ``run_shell``
``[think]``         stream some reasoning before the answer
``[length]``        reasoning only, then ``finish_reason: length``, no answer
``[slow]``          a word, then keepalives until the client leaves (≤ 60 s)
``[error]``         an SSE error event after the head
(anything else)     ``ok: <the message>``
==================  =========================================================

After a tool result the reply is ``done: <the start of that result>``.

Run it by hand: ``uv run python -m tests.fakes.xllama --port 18999``, then
``XLR_BASE_URL=http://127.0.0.1:18999/v1 xlr ...``.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "fake-chat"
MARKER = re.compile(r"\[(read|write|shell|think|length|slow|error)(?:\s+([^\]]+))?\]")


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class FakeXllama:
    """The server; ``url`` is the OpenAI-compatible root (``…/v1``)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, models: tuple[str, ...] = (MODEL,)):
        self.models = models
        self.requests: list[dict[str, Any]] = []  # every chat request body, in order
        self.peak = 0  # most chat requests in flight at once (the console allows 1)
        self.disconnects = 0  # streams the client left before the end
        self._slot = threading.Lock()
        self._count = threading.Lock()
        self._inflight = 0
        self._previous = ""
        handler = type("Handler", (_Handler,), {"fake": self})
        self.server = ThreadingHTTPServer((host, port), handler)
        self.server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> FakeXllama:
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> FakeXllama:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # -- replies --------------------------------------------------------------

    def cached(self, prompt: str) -> int:
        """Tokens of the prompt shared with the previous one (prefix reuse)."""
        shared = 0
        for a, b in zip(prompt, self._previous, strict=False):
            if a != b:
                break
            shared += 1
        self._previous = prompt
        return _tokens(prompt[:shared]) if shared else 0

    def plan(self, body: dict[str, Any]) -> dict[str, Any]:
        """What to answer: text, reasoning, a tool call, or a special path."""
        messages = body.get("messages") or []
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            return {"text": "done: " + str(last.get("content", ""))[:60]}
        content = str(last.get("content") or "")
        match = MARKER.search(content)
        kind, arg = (match.group(1), (match.group(2) or "").strip()) if match else ("", "")
        tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
        calls = {
            "read": ("read_file", {"path": arg or "notes.txt"}),
            "write": ("write_file", {"path": arg or "x.txt", "content": "hi"}),
            "shell": ("run_shell", {"command": arg or "echo hi"}),
        }
        if kind in calls and calls[kind][0] in tools:
            name, args = calls[kind]
            return {"tool": {"name": name, "arguments": json.dumps(args)}}
        plan: dict[str, Any] = {"text": "ok: " + MARKER.sub("", content).strip()}
        if kind == "think":
            plan["reasoning"] = "Let me think about it."
        elif kind == "length":
            plan = {"text": "", "reasoning": "Thinking for a long time", "finish": "length"}
        elif kind in ("slow", "error"):
            plan["special"] = kind
        return plan


class _Handler(BaseHTTPRequestHandler):
    fake: FakeXllama
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:  # quiet
        pass

    def _json(self, status: int, data: object) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server's naming)
        if self.path == "/health":
            self._json(
                200,
                {
                    "status": "ok",
                    "service": "xllama",
                    "version": "0.0.0-fake",
                    "api": 1,
                    "capabilities": {
                        "tools": True,
                        "tools_stream": True,
                        "reasoning_content": True,
                        "cached_tokens": True,
                    },
                },
            )
        elif self.path == "/v1/models":
            data = [
                {
                    "id": name,
                    "object": "model",
                    "active": i == 0,
                    "n_ctx": 4096,
                    "kind": "gguf",
                    "capabilities": {"tools": True},
                }
                for i, name in enumerate(self.fake.models)
            ]
            self._json(200, {"object": "list", "data": data})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found"}})
            return
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        fake = self.fake
        fake.requests.append(body)
        if not fake._slot.acquire(blocking=False):  # one compute slot, as on the console
            self._json(503, {"error": {"message": "busy", "type": "xllama_error"}})
            return
        with fake._count:
            fake._inflight += 1
            fake.peak = max(fake.peak, fake._inflight)
        try:
            self._answer(body)
        finally:
            with fake._count:
                fake._inflight -= 1
            fake._slot.release()

    def _answer(self, body: dict[str, Any]) -> None:
        fake = self.fake
        plan = fake.plan(body)
        prompt = json.dumps(body.get("messages") or [], sort_keys=True)
        text, reasoning = plan.get("text", ""), plan.get("reasoning", "")
        usage = {
            "prompt_tokens": _tokens(prompt),
            "completion_tokens": _tokens(text + reasoning),
            "total_tokens": _tokens(prompt) + _tokens(text + reasoning),
            "prompt_tokens_details": {"cached_tokens": fake.cached(prompt)},
            "completion_tokens_details": {
                "reasoning_tokens": _tokens(reasoning) if reasoning else 0
            },
        }
        model = body.get("model") or fake.models[0]
        tool = plan.get("tool")
        finish = "tool_calls" if tool else plan.get("finish", "stop")
        if not body.get("stream"):
            message: dict[str, Any] = {"role": "assistant", "content": text or None}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool:
                message["tool_calls"] = [{"id": "call_1", "type": "function", "function": tool}]
            self._json(
                200,
                {
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage,
                },
            )
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()
        try:
            for frame in self._frames(model, plan, text, reasoning, tool, finish, usage):
                self.wfile.write(frame.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            fake.disconnects += 1
        self.close_connection = True

    def _frames(
        self,
        model: str,
        plan: dict[str, Any],
        text: str,
        reasoning: str,
        tool: dict[str, Any] | None,
        finish: str,
        usage: dict[str, Any],
    ) -> Iterator[str]:
        def chunk(delta: dict[str, Any], finish_reason: str | None = None, **extra: Any) -> str:
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            payload = {"object": "chat.completion.chunk", "model": model, "choices": [choice]}
            return "data: " + json.dumps({**payload, **extra}) + "\n\n"

        yield chunk({"role": "assistant"})
        if plan.get("special") == "error":
            yield "data: " + json.dumps({"error": {"message": "fake generation failure"}}) + "\n\n"
            return
        if tool:  # v1.10: the whole proposal in one delta
            call = {"index": 0, "id": "call_1", "type": "function", "function": tool}
            yield chunk({"tool_calls": [call]})
        else:
            for word in reasoning.split(" ") if reasoning else []:
                yield chunk({"reasoning_content": word + " "})
            words = text.split(" ") if text else []
            for i, word in enumerate(words):
                yield chunk({"content": word if i == 0 else " " + word})
                if plan.get("special") == "slow" and i == 0:
                    end = time.monotonic() + 60
                    while time.monotonic() < end:  # until the client leaves
                        time.sleep(0.1)
                        yield ": keepalive\n\n"
        yield chunk({}, finish, usage=usage)
        yield "data: [DONE]\n\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="A fake xllama LAN API (no model).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18999)
    args = parser.parse_args()
    fake = FakeXllama(args.host, args.port)
    print(f"fake xllama on {fake.url} (Ctrl+C stops it)", flush=True)
    try:
        fake.server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""A fake xllama LAN API for tests and for trying xlr without a console.

It speaks the part of the contract xlr uses (xllama ``docs/api-endpoint.md``,
v1.10), deterministically, with no model, and as strictly as the console:

- ``GET /health`` (version, contract ``api``, capabilities, accepted
  ``sampling`` fields) and ``GET /v1/models`` (one active chat model, each
  entry with its ``origin``; ``trained`` lists models trained on the console,
  xllama #1072);
- ``POST /v1/chat/completions``, JSON or SSE. A stream starts with a role
  delta, then ``content`` (and ``reasoning_content``) deltas, then a chunk with
  ``finish_reason`` and ``usage`` (``prompt_tokens_details.cached_tokens``,
  ``completion_tokens_details.reasoning_tokens``), then ``data: [DONE]``. A tool
  proposal is one delta with ``content`` and indexed ``tool_calls``, after the
  prefill. ``: keepalive`` comments go out after ``keepalive_s`` of silence
  (5 s on the console); a client that left is noticed at the next write;
- one compute slot: a request while another is running gets ``503 busy``,
  and the slot stays held until the stream notices the client left;
- every response closes the connection; a body needs an exact
  ``Content-Length`` (``Transfer-Encoding`` gets 411, more than 8 MiB 413);
- an unknown model is 404 "model '<id>' is not on this console"; an unknown
  path 404 "no such endpoint"; an error after the head is an SSE error event
  followed by ``[DONE]``;
- ``cached_tokens``: the previous request's prompt counts as reused only when
  the new request repeats it, and the reply, message for message (what the
  console's single prefix checkpoint can reuse).

The SSE body is close-delimited, where the console uses chunked transfer;
httpx reads both the same way.

What it answers is scripted by markers in the last user message, so a test
(or a person) can pick a path:

==================  =========================================================
``[read PATH]``     propose ``read_file`` (when tools are offered)
``[write PATH]``    propose ``write_file`` with ``content: "hi"``
``[shell CMD]``     propose ``run_shell``
``[think]``         stream some reasoning before the answer
``[length]``        reasoning only, then ``finish_reason: length``, no answer
``[slow]``          a word, then silence (keepalives) until the client leaves
``[error]``         an SSE error event after the head
``[ask QUESTION]``  propose ``ask_user`` (when offered)
``[both]``          propose ``read_file`` and ``finish`` in one reply
``[invalid]``       text even under ``tool_choice: "required"``, as a server
                    whose parser let the output through
(anything else)     ``ok: <the message>``
==================  =========================================================

After a tool result the reply is ``done: <the start of that result>``.

Like xllama (#563), ``tool_choice: "required"`` makes every reply a call:
a text reply becomes ``finish`` with that text as its answer, when offered.

Run it by hand: ``uv run python -m tests.fakes.xllama --port 18999``, then
``XLR_BASE_URL=http://127.0.0.1:18999/v1 xlr --no-daemon ...`` (without
``--no-daemon`` a running daemon of yours would answer instead, with the real
console).
"""

from __future__ import annotations

import argparse
import contextlib
import email.parser
import email.policy
import io
import json
import re
import threading
import time
import wave
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "fake-chat"
MARKER = re.compile(
    r"\[(read|write|shell|think|length|slow|error|ask|both|invalid)(?:\s+([^\]]+))?\]"
)
MAX_BODY = 8 * 1024 * 1024
TRANSCRIBER = "fake-whisper"
SAMPLING = ["temperature", "top_p", "top_k", "repetition_penalty", "seed", "max_tokens"]


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class FakeXllama:
    """The server; ``url`` is the OpenAI-compatible root (``…/v1``).

    ``keepalive_s``: silence before a keepalive (the console's is 5 s; tests
    use less). ``prefill_s``: silence before the first delta, as while the
    console reads a long prompt."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        models: tuple[str, ...] = (MODEL,),
        *,
        keepalive_s: float = 5.0,
        prefill_s: float = 0.0,
        trained: dict[str, dict[str, Any]] | None = None,
        transcribers: tuple[str, ...] = (TRANSCRIBER,),
    ) -> None:
        self.models = models
        # Speech-to-text models (role "transcription"): listed after the chat
        # models; a transcription reports the clip's length, not its words.
        self.transcribers = transcribers
        self.transcriptions: list[dict[str, str]] = []  # the form fields, in order
        # Model id -> its "trained" object: those models are listed with
        # origin "trained", the others with "catalogue".
        self.trained = dict(trained or {})
        self.keepalive_s = keepalive_s
        self.prefill_s = prefill_s
        self.requests: list[dict[str, Any]] = []  # every chat request body, in order
        self.peak = 0  # most chat requests in flight at once (the console allows 1)
        self.busy = 0  # requests refused with 503
        self.disconnects = 0  # streams the client left before the end
        self._slot = threading.Lock()
        self._count = threading.Lock()
        self._inflight = 0
        self._resident: list[Any] = []  # the prompt the "checkpoint" holds
        self._stopping = threading.Event()
        handler = type("Handler", (_Handler,), {"fake": self})
        self.server = ThreadingHTTPServer((host, port), handler)
        self.server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}/v1"

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.server.server_address[:2]
        return str(host), int(port)

    def start(self) -> FakeXllama:
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopping.set()  # ends [slow] streams
        if self._thread is not None:
            self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> FakeXllama:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def count(self, field: str) -> None:
        with self._count:
            setattr(self, field, getattr(self, field) + 1)

    # -- replies --------------------------------------------------------------

    def cached(self, tools: Any, messages: list[Any], prompt_tokens: int) -> int:
        """Reused tokens: the resident prompt, if the new one extends it."""
        prompt = [tools, *messages]
        resident = self._resident
        reused = bool(resident) and prompt[: len(resident)] == resident
        tokens = _tokens(json.dumps(resident)) if reused else 0
        self._resident = prompt
        return min(tokens, prompt_tokens)

    def remember_reply(self, reply: dict[str, Any]) -> None:
        """The checkpoint covers the reply too: the next turn extends it."""
        self._resident = [*self._resident, reply]

    def plan(self, body: dict[str, Any]) -> dict[str, Any]:
        """What to answer: text, reasoning, tool calls, or a special path."""
        plan = self._plan(body)
        tools = {t.get("function", {}).get("name") for t in body.get("tools") or []}
        forced = body.get("tool_choice") == "required" and not plan.get("special")
        if (
            forced
            and not plan.get("calls")
            and plan.get("finish") != "length"
            and "finish" in tools
            and not plan.pop("raw", False)
        ):
            plan["calls"] = [_call("finish", {"answer": plan.get("text") or "ok"})]
            plan["text"] = ""
        plan.pop("raw", None)
        return plan

    def _plan(self, body: dict[str, Any]) -> dict[str, Any]:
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
            "ask": ("ask_user", {"question": arg or "Which file?"}),
        }
        if kind in calls and calls[kind][0] in tools:
            name, args = calls[kind]
            return {"text": "Let me use a tool.", "calls": [_call(name, args)]}
        if kind == "both" and {"read_file", "finish"} <= tools:
            both = [_call("read_file", {"path": "notes.txt"}), _call("finish", {"answer": "both"})]
            return {"text": "", "calls": both}
        plan: dict[str, Any] = {"text": "ok: " + MARKER.sub("", content).strip()}
        if kind == "think":
            plan["reasoning"] = "Let me think about it."
        elif kind == "length":
            plan = {"text": "", "reasoning": "Thinking for a long time", "finish": "length"}
        elif kind in ("slow", "error"):
            plan["special"] = kind
        elif kind == "invalid":
            plan = {"text": '{"analysis": "a plan written as text"}', "raw": True}
        return plan


def _call(name: str, args: dict[str, Any]) -> dict[str, str]:
    return {"name": name, "arguments": json.dumps(args)}


class _Handler(BaseHTTPRequestHandler):
    fake: FakeXllama
    protocol_version = "HTTP/1.1"
    timeout = 30  # an idle or stuck client does not hold a thread for ever

    def log_message(self, *_args: Any) -> None:  # quiet
        pass

    def _json(self, status: int, data: object) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("connection", "close")  # as the console, on every response
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _error(self, status: int, message: str, **extra: str) -> None:
        self._json(status, {"error": {"message": message, "type": "xllama_error", **extra}})

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(
                200,
                {
                    "status": "ok",
                    "service": "xllama",
                    "version": "1.10.0-fake",
                    "api": 1,
                    "capabilities": {
                        "tools": True,
                        "tools_stream": True,
                        "reasoning_content": True,
                        "reasoning_tokens": True,
                        "cached_tokens": True,
                        "transcriptions": bool(self.fake.transcribers),
                    },
                    "sampling": SAMPLING,
                },
            )
        elif self.path == "/v1/models":
            data = [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "xllama",
                    "active": i == 0,
                    "n_ctx": 4096,
                    "kind": "gguf",
                    "role": "chat",
                    "origin": "trained" if name in self.fake.trained else "catalogue",
                    "capabilities": {"tools": True},
                }
                for i, name in enumerate(self.fake.models)
            ]
            data += [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "xllama",
                    "active": False,
                    "kind": "ort-genai",
                    "role": "transcription",
                    "origin": "catalogue",
                }
                for name in self.fake.transcribers
            ]
            for entry in data:
                if entry["id"] in self.fake.trained:
                    entry["trained"] = self.fake.trained[entry["id"]]
            self._json(200, {"object": "list", "data": data})
        else:
            self._error(404, "no such endpoint")

    def do_POST(self) -> None:
        if self.path == "/v1/audio/transcriptions":
            self._transcribe()
            return
        if self.path != "/v1/chat/completions":
            self._error(404, "no such endpoint")
            return
        if self.headers.get("transfer-encoding"):
            self._error(411, "a request body needs Content-Length")
            return
        length = self.headers.get("content-length", "")
        if not length.isdigit():
            self._error(400, "malformed request body")
            return
        if int(length) > MAX_BODY:
            self._error(413, "request body too large")
            return
        try:
            body = json.loads(self.rfile.read(int(length)) or b"{}")
        except ValueError:
            self._error(400, "malformed request body")
            return
        fake = self.fake
        model = body.get("model") or fake.models[0]
        if model not in fake.models:
            self._error(404, f"model '{model}' is not on this console", code="model_not_found")
            return
        fake.requests.append(body)
        if not fake._slot.acquire(blocking=False):  # one compute slot, as on the console
            fake.count("busy")
            self._error(503, "busy")
            return
        with fake._count:
            fake._inflight += 1
            fake.peak = max(fake.peak, fake._inflight)
        try:
            self._answer(body, model)
        finally:
            with fake._count:
                fake._inflight -= 1
            fake._slot.release()

    def _transcribe(self) -> None:
        """The console's checks, in its order (docs/api-endpoint.md): body
        size, form, model role, WAV PCM16, 30 s. The text names the length."""
        length = self.headers.get("content-length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            self._error(413, "request body too large")
            return
        raw = self.rfile.read(int(length))
        head = f"Content-Type: {self.headers.get('content-type', '')}\r\n\r\n".encode()
        form = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + raw)
        if not form.is_multipart():
            self._error(400, "expected multipart/form-data", code="invalid_value")
            return
        fields: dict[str, str] = {}
        audio = b""
        for part in form.iter_parts():
            name = part.get_param("name", header="content-disposition")
            payload = part.get_payload(decode=True)
            if not isinstance(name, str) or not isinstance(payload, bytes):
                continue
            if name == "file":
                audio = payload
            else:
                fields[name] = payload.decode()
        model = fields.get("model", "")
        if model not in self.fake.transcribers:
            self._error(
                400, f"'{model}' is not a transcription model", code="invalid_value", param="model"
            )
            return
        try:
            with wave.open(io.BytesIO(audio)) as clip:
                if clip.getsampwidth() != 2:
                    raise wave.Error("not PCM16")
                seconds = clip.getnframes() / clip.getframerate()
        except (wave.Error, EOFError):
            self._error(415, "audio must be WAV PCM16", code="unsupported_audio_format")
            return
        if seconds > 30:
            self._error(400, "audio longer than 30 s", code="audio_too_long")
            return
        self.fake.transcriptions.append(fields)
        self._json(200, {"text": f" heard {seconds:.1f} s in {fields.get('language', 'auto')}"})

    def _answer(self, body: dict[str, Any], model: str) -> None:
        fake = self.fake
        plan = fake.plan(body)
        messages = body.get("messages") or []
        prompt_tokens = _tokens(json.dumps([body.get("tools"), *messages]))
        text, reasoning = plan.get("text", ""), plan.get("reasoning", "")
        cached = fake.cached(body.get("tools"), messages, prompt_tokens)
        completion = _tokens(text + reasoning)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {
                "reasoning_tokens": _tokens(reasoning) if reasoning else 0
            },
        }
        calls = [
            {"id": f"call_{i}", "type": "function", "function": fn}
            for i, fn in enumerate(plan.get("calls") or [], 1)
        ]
        finish = "tool_calls" if calls else plan.get("finish", "stop")
        reply: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            reply["tool_calls"] = calls
        fake.remember_reply(reply)
        stamp = {"id": "chatcmpl-fake", "created": int(time.time()), "model": model}
        if not body.get("stream"):
            message = dict(reply)
            if reasoning:
                message["reasoning_content"] = reasoning
            choice = {"index": 0, "message": message, "logprobs": None, "finish_reason": finish}
            self._json(
                200, {"object": "chat.completion", **stamp, "choices": [choice], "usage": usage}
            )
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for frame in self._frames(stamp, plan, text, reasoning, calls, finish, usage):
                self.wfile.write(frame.encode())
                self.wfile.flush()
        except ConnectionError:  # broken pipe, reset, or aborted (Windows)
            fake.count("disconnects")  # noticed at the first write after the client left

    def _silence(self, seconds: float) -> Iterator[str]:
        """Quiet time, with a keepalive after each ``keepalive_s`` of it."""
        fake = self.fake
        end = time.monotonic() + seconds
        while not fake._stopping.is_set():
            left = end - time.monotonic()
            if left <= 0:
                return
            if fake._stopping.wait(min(left, fake.keepalive_s)):
                return
            if time.monotonic() < end:
                yield ": keepalive\n\n"

    def _frames(
        self,
        stamp: dict[str, Any],
        plan: dict[str, Any],
        text: str,
        reasoning: str,
        calls: list[dict[str, Any]],
        finish: str,
        usage: dict[str, Any],
    ) -> Iterator[str]:
        def chunk(delta: dict[str, Any], finish_reason: str | None = None, **extra: Any) -> str:
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            payload = {"object": "chat.completion.chunk", **stamp, "choices": [choice]}
            return "data: " + json.dumps({**payload, **extra}) + "\n\n"

        yield chunk({"role": "assistant", "content": ""})
        yield from self._silence(self.fake.prefill_s)
        if plan.get("special") == "error":
            error = {"error": {"message": "fake generation failure", "type": "xllama_error"}}
            yield "data: " + json.dumps(error) + "\n\n"
            yield "data: [DONE]\n\n"
            return
        if calls:  # v1.10: the whole proposal, content and calls, in one delta
            indexed = [{"index": i, **call} for i, call in enumerate(calls)]
            yield chunk({"content": text, "tool_calls": indexed})
        else:
            for word in reasoning.split(" ") if reasoning else []:
                yield chunk({"reasoning_content": word + " "})
            words = text.split(" ") if text else []
            for i, word in enumerate(words):
                yield chunk({"content": word if i == 0 else " " + word})
                if plan.get("special") == "slow" and i == 0:
                    yield from self._silence(300)  # until the client leaves or stop()
        yield chunk({}, finish, usage=usage)
        yield "data: [DONE]\n\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="A fake xllama LAN API (no model).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18999)
    parser.add_argument("--keepalive", type=float, default=5.0, help="seconds (console: 5)")
    parser.add_argument("--prefill", type=float, default=0.0, help="seconds before the reply")
    args = parser.parse_args()
    fake = FakeXllama(args.host, args.port, keepalive_s=args.keepalive, prefill_s=args.prefill)
    print(f"fake xllama on {fake.url} (Ctrl+C stops it)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        fake.server.serve_forever()


if __name__ == "__main__":
    main()

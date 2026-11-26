# SPDX-License-Identifier: MIT
"""Typed HTTP client for the xllama LAN API.

Contract notes (xllama ``docs/api-endpoint.md``):

* Bodies are always sent as bytes with ``Content-Length``; the server answers
  ``411`` to any ``Transfer-Encoding``.
* The server is single-slot. ``503 busy`` is retried here with backoff, but
  only before a reply starts: a started stream is never replayed.
* A streamed reply must end with ``data: [DONE]``; otherwise
  :class:`StreamTruncatedError` is raised with the partial text.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal, Self
from urllib.parse import urlsplit, urlunsplit

import httpx

from xllama_remote import __version__
from xllama_remote.api.config import DEFAULT_TIMEOUT_S
from xllama_remote.api.errors import (
    REDIRECT_REFUSED,
    ApiBusyError,
    ApiError,
    StreamTruncatedError,
    XlrError,
    map_error_payload,
    map_httpx_error,
    map_response_error,
)
from xllama_remote.api.sse import (
    SseReader,
    iter_ndjson,
    parse_json_object,
)

Message = dict[str, Any]


@dataclass(frozen=True)
class ModelInfo:
    """One entry from ``GET /v1/models``; ``active`` marks the resident model."""

    id: str
    object: str = "model"
    owned_by: str | None = None
    created: int | None = None
    active: bool = False
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class ToolCall:
    """One proposed call from ``choices[0].message.tool_calls``."""

    id: str
    name: str
    arguments: str

    def as_message_part(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class Completion:
    """A whole assistant turn (non-stream, or a finished stream)."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    reasoning: str | None = None  # reasoning_content / reasoning / thinking

    def as_message(self) -> Message:
        msg: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [call.as_message_part() for call in self.tool_calls]
        return msg


@dataclass(frozen=True)
class StreamEvent:
    """One piece of a streamed reply. The last event carries finish/usage/tool calls."""

    text: str = ""
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    from_json: bool = False


@dataclass(frozen=True)
class RequestProgress:
    phase: Literal["sending", "waiting", "retry", "receiving"]
    status_code: int | None = None
    delay: float = 0.0


ProgressCallback = Callable[[RequestProgress], None]


@dataclass(frozen=True)
class ChatResult:
    """Assistant text from a single-prompt chat (kept for the simple API)."""

    content: str
    model: str | None = None
    finish_reason: str | None = None


@dataclass
class RetryPolicy:
    """Backoff for ``503 busy``: 0.25 s doubling to 4 s, with jitter, within ``budget_s``."""

    enabled: bool = True
    budget_s: float = 30.0
    initial_s: float = 0.25
    max_delay_s: float = 4.0
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    on_retry: Callable[[int, float], None] | None = None

    def delays(self) -> Iterator[float]:
        if not self.enabled:
            return
        start = self.clock()
        delay = self.initial_s
        attempt = 0
        while self.clock() - start + delay <= self.budget_s:
            attempt += 1
            jittered = delay * (0.5 + random.random() / 2)
            if self.on_retry:
                self.on_retry(attempt, jittered)
            yield jittered
            delay = min(delay * 2, self.max_delay_s)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def _reasoning(part: dict[str, Any]) -> str | None:
    """Reasoning text under the names servers use (llama.cpp/vLLM/DeepSeek,
    OpenRouter, Ollama)."""
    for key in REASONING_KEYS:
        value = part.get(key)
        if isinstance(value, str) and value:
            return value
    return None


# OpenAI-style nested usage details, flattened so usage stays dict[str, int]:
# prompt tokens the backend reused from its cache (xllama #595, llama.cpp,
# vLLM, OpenRouter) and reasoning tokens inside completion_tokens (xllama #585).
USAGE_DETAILS = {
    ("prompt_tokens_details", "cached_tokens"): "cached_tokens",
    ("completion_tokens_details", "reasoning_tokens"): "reasoning_tokens",
}


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _usage(payload: dict[str, Any]) -> dict[str, int]:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return {}
    out = {k: v for k, v in raw.items() if _count(v)}
    for (group, key), name in USAGE_DETAILS.items():
        details = raw.get(group)
        if isinstance(details, dict) and _count(details.get(key)):
            out[name] = details[key]
    return out


def parse_model(entry: dict[str, Any]) -> ModelInfo:
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id:
        msg = "model entry is missing an id"
        raise ValueError(msg)
    obj = entry.get("object")
    return ModelInfo(
        id=model_id,
        object=obj if isinstance(obj, str) else "model",
        owned_by=_str_or_none(entry.get("owned_by")),
        created=_as_int(entry.get("created")),
        active=entry.get("active") is True,
        raw=dict(entry),
    )


def parse_tool_calls(raw: object) -> list[ToolCall]:
    calls: list[ToolCall] = []
    if not isinstance(raw, list):
        return calls
    empty = 0  # the server numbers only calls that lack an id: call_1, call_2, …
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {})
        call_id = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else None
        if call_id is None:
            empty += 1
            call_id = f"call_{empty}"
        calls.append(ToolCall(id=call_id, name=fn["name"], arguments=args))
    return calls


def parse_completion(payload: dict[str, Any]) -> Completion:
    if "error" in payload:
        raise map_error_payload(payload["error"])
    choices = payload.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}
    return Completion(
        content=_str_or_none(message.get("content")),
        tool_calls=parse_tool_calls(message.get("tool_calls")),
        finish_reason=_str_or_none(choice.get("finish_reason")),
        model=_str_or_none(payload.get("model")),
        usage=_usage(payload),
        reasoning=_reasoning(message),
    )


class _ToolCallAssembler:
    """Merge indexed ``delta.tool_calls[]`` pieces from SSE chunks."""

    def __init__(self) -> None:
        self._parts: dict[int, dict[str, str]] = {}

    def add(self, raw: object) -> None:
        if not isinstance(raw, list):
            return
        for pos, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            index = _as_int(item.get("index"))
            slot = self._parts.setdefault(pos if index is None else index, {})
            if isinstance(item.get("id"), str):
                slot["id"] = item["id"]
            fn = item.get("function") or {}
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    slot["name"] = slot.get("name", "") + fn["name"]
                if isinstance(fn.get("arguments"), str):
                    slot["arguments"] = slot.get("arguments", "") + fn["arguments"]

    def calls(self) -> list[ToolCall]:
        out: list[ToolCall] = []
        for n, index in enumerate(sorted(self._parts), start=1):
            slot = self._parts[index]
            if "name" not in slot:
                continue
            out.append(
                ToolCall(
                    id=slot.get("id") or f"call_{n}",
                    name=slot["name"],
                    arguments=slot.get("arguments", "{}"),
                )
            )
        return out


def _retry_after(response: httpx.Response) -> float:
    """Seconds from a ``Retry-After`` header (delta-seconds form), else 0."""
    raw = response.headers.get("retry-after", "")
    try:
        return min(float(raw), 60.0)
    except ValueError:
        return 0.0


def origin_of(base_url: str) -> str:
    """``http://host:port/v1`` → ``http://host:port`` (for ``/health`` and ``/api/*``)."""
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


class XllamaClient:
    """Synchronous client for xllama's LAN API.

    ``base_url`` is the OpenAI-compatible root, typically
    ``http://<console-ip>:11434/v1``. There is no authentication header:
    the API is unauthenticated HTTP on a trusted LAN.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.BaseTransport | None = None,
        retry: RetryPolicy | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"user-agent": f"xlr/{__version__}"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self.origin = origin_of(self.base_url)
        self.retry = retry or RetryPolicy()
        # read= is the idle gap between chunks, which is what a slow console needs.
        self._client = httpx.Client(
            timeout=timeout or httpx.Timeout(DEFAULT_TIMEOUT_S, connect=5.0, write=30.0, pool=5.0),
            headers=headers,
            # Never follow redirects: a prompt must not be re-sent to another host.
            follow_redirects=False,
            transport=transport,
        )
        # Entered around every request that uses the console's compute slot
        # (chat, embeddings, images). The local daemon sets it to serve one
        # request at a time across its sessions (ADR 0001); None elsewhere.
        self.compute_gate: Callable[[], AbstractContextManager[object]] | None = None

    def _gated(self) -> AbstractContextManager[object]:
        return self.compute_gate() if self.compute_gate is not None else nullcontext()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # -- transport -----------------------------------------------------------------

    def _url(self, path: str, *, api: bool = True) -> str:
        root = self.base_url if api else self.origin
        return f"{root}/{path.lstrip('/')}"

    def _build(self, method: str, url: str, body: object | None) -> httpx.Request:
        headers = {"accept": "application/json, text/event-stream, application/x-ndjson"}
        content: bytes | None = None
        if body is not None:
            content = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["content-type"] = "application/json"
        return self._client.build_request(method, url, content=content, headers=headers)

    def _send(
        self,
        method: str,
        url: str,
        body: object | None = None,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> httpx.Response:
        """Send with busy-retry; the response is opened in streaming mode."""
        delays = self.retry.delays()
        while True:
            request = self._build(method, url, body)
            if on_progress:
                on_progress(RequestProgress("sending"))
            try:
                response = self._client.send(request, stream=True)
            except httpx.HTTPError as exc:
                raise map_httpx_error(exc) from exc
            if response.is_redirect:
                response.close()
                raise ApiError(REDIRECT_REFUSED, status_code=response.status_code)
            if not response.is_error:
                return response
            try:
                response.read()
            finally:
                response.close()
            error = map_response_error(response)
            if isinstance(error, ApiBusyError) or response.status_code == 429:
                delay = next(delays, None)
                if delay is not None:
                    delay = max(delay, _retry_after(response))
                    if on_progress:
                        on_progress(RequestProgress("retry", response.status_code, delay))
                    self.retry.sleep(delay)
                    continue
            raise error

    def _json(
        self,
        method: str,
        url: str,
        body: object | None = None,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        response = self._send(method, url, body, on_progress=on_progress)
        try:
            if on_progress:
                on_progress(RequestProgress("waiting"))
            response.read()
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc
        finally:
            response.close()
        return parse_json_object(response.text)

    def get_json(self, path: str, *, api: bool = True) -> dict[str, Any]:
        """GET a JSON object (``api=False`` = relative to the origin, not /v1)."""
        return self._json("GET", self._url(path, api=api))

    def post_json(self, path: str, body: object, *, api: bool = True) -> dict[str, Any]:
        return self._json("POST", self._url(path, api=api), body)

    # -- discovery -----------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """``GET /health`` → ``{"status": "ok", "service": "xllama"}``."""
        return self._json("GET", self._url("health", api=False))

    def list_models(self) -> list[ModelInfo]:
        """``GET /v1/models``: every servable on-device model."""
        body = self._json("GET", self._url("models"))
        data = body.get("data") or []
        if not isinstance(data, list):
            raise ApiError("GET /v1/models is missing a data array.")
        return [
            parse_model(entry)
            for entry in data
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
        ]

    # -- chat ----------------------------------------------------------------------

    @staticmethod
    def chat_body(
        messages: Sequence[Message],
        *,
        stream: bool,
        model: str | None = None,
        max_tokens: int | None = 512,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": list(messages), "stream": stream}
        if stream:
            # OpenAI and vLLM send usage in a stream only when asked (a last chunk
            # with empty choices); xllama and llama.cpp send it anyway.
            body["stream_options"] = {"include_usage": True}
        optional: dict[str, Any] = {
            "model": model or None,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stop": stop or None,
            "tools": tools or None,
            "tool_choice": tool_choice if tools else None,
        }
        body.update({k: v for k, v in optional.items() if v is not None})
        return body

    def complete(
        self,
        messages: Sequence[Message],
        *,
        on_progress: ProgressCallback | None = None,
        **options: Any,
    ) -> Completion:
        """``POST /v1/chat/completions`` without streaming."""
        body = self.chat_body(messages, stream=False, **options)
        with self._gated():
            payload = self._json(
                "POST", self._url("chat/completions"), body, on_progress=on_progress
            )
        return parse_completion(payload)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        on_progress: ProgressCallback | None = None,
        check: Callable[[], None] | None = None,
        **options: Any,
    ) -> Generator[StreamEvent, None, None]:
        """``POST /v1/chat/completions`` with ``stream: true``.

        The parser is chosen from Content-Type: xllama 1.7.0.0 answers a streamed
        tool proposal with one JSON completion; 1.8.0.0 with SSE after parsing.
        ``check`` runs on every line received (keepalives too) and may raise to
        stop reading, e.g. a cancelled turn (``harness/cancel``).
        """
        body = self.chat_body(messages, stream=True, **options)
        # The gate is held for the whole reply (until the generator closes).
        with self._gated():
            response = self._send(
                "POST", self._url("chat/completions"), body, on_progress=on_progress
            )
            try:
                if on_progress:
                    on_progress(RequestProgress("waiting"))
                ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype != "text/event-stream":
                    response.read()
                    done = parse_completion(parse_json_object(response.text))
                    yield StreamEvent(
                        text=done.content or "",
                        finish_reason=done.finish_reason,
                        model=done.model,
                        usage=done.usage,
                        tool_calls=done.tool_calls,
                        reasoning=done.reasoning or "",
                        from_json=True,
                    )
                    return
                yield from self._iter_sse(response, on_progress=on_progress, check=check)
            except httpx.HTTPError as exc:
                raise map_httpx_error(exc) from exc
            finally:
                response.close()

    def stream_completion(
        self,
        messages: Sequence[Message],
        *,
        on_delta: Callable[[StreamEvent], None],
        on_progress: ProgressCallback | None = None,
        check: Callable[[], None] | None = None,
        **options: Any,
    ) -> Completion:
        """Return a complete result only after a successful stream or full JSON response."""
        text: list[str] = []
        reasoning: list[str] = []
        model: str | None = None
        last = StreamEvent()
        stream = self.stream(messages, on_progress=on_progress, check=check, **options)
        with closing(stream) as events:
            for event in events:
                if event.text:
                    text.append(event.text)
                if event.reasoning:
                    reasoning.append(event.reasoning)
                if event.text or event.reasoning:
                    on_delta(event)
                model = event.model or model
                last = event
        if last.tool_calls:
            cutoff = last.finish_reason in {"length", "content_filter"}
            valid_sse_finish = last.finish_reason in {"tool_calls", "function_call"}
            if cutoff or not (last.from_json or valid_sse_finish):
                raise ApiError("The reply ended before completing tool calls.")
        return Completion(
            content="".join(text) or None,
            reasoning="".join(reasoning) or None,
            model=model,
            finish_reason=last.finish_reason,
            usage=last.usage,
            tool_calls=last.tool_calls,
        )

    def _iter_sse(
        self,
        response: httpx.Response,
        *,
        on_progress: ProgressCallback | None = None,
        check: Callable[[], None] | None = None,
    ) -> Iterator[StreamEvent]:
        def lines() -> Iterator[str]:
            for line in response.iter_lines():
                if check is not None:
                    check()
                yield line

        reader = SseReader(lines())
        calls = _ToolCallAssembler()
        partial: list[str] = []
        finish: str | None = None
        model: str | None = None
        usage: dict[str, int] = {}
        try:
            for data in reader:
                payload = parse_json_object(data)
                if "error" in payload:
                    raise map_error_payload(payload["error"])
                model = _str_or_none(payload.get("model")) or model
                usage = _usage(payload) or usage
                choices = payload.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                delta = choice.get("delta") or {}
                if isinstance(delta, dict):
                    calls.add(delta.get("tool_calls"))
                    thought = _reasoning(delta)
                    text = delta.get("content")
                    if on_progress and (thought or text or delta.get("tool_calls")):
                        on_progress(RequestProgress("receiving"))
                        on_progress = None  # only the first useful delta changes the phase
                    if thought:
                        yield StreamEvent(reasoning=thought, model=model)
                    if isinstance(text, str) and text:
                        partial.append(text)
                        yield StreamEvent(text=text, model=model)
                finish = _str_or_none(choice.get("finish_reason")) or finish
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise StreamTruncatedError("".join(partial)) from exc
        except httpx.TimeoutException:
            if partial:  # keep what arrived, as for a dropped connection
                raise StreamTruncatedError("".join(partial)) from None
            raise  # nothing yet: the timeout error (and its hint) is the right one
        if not reader.done:
            raise StreamTruncatedError("".join(partial))
        yield StreamEvent(finish_reason=finish, model=model, usage=usage, tool_calls=calls.calls())

    # Simple single-prompt wrappers (scaffold API).

    @staticmethod
    def _prompt_messages(prompt: str, system: str | None) -> list[Message]:
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        system: str | None = None,
        stream: bool = False,
    ) -> ChatResult:
        messages = self._prompt_messages(prompt, system)
        opts: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if not stream:
            done = self.complete(messages, **opts)
            return ChatResult(done.content or "", done.model, done.finish_reason)
        pieces: list[str] = []
        last = StreamEvent()
        for event in self.stream(messages, **opts):
            pieces.append(event.text)
            last = event
        return ChatResult("".join(pieces), last.model, last.finish_reason)

    def iter_chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        system: str | None = None,
    ) -> Iterator[ChatResult]:
        messages = self._prompt_messages(prompt, system)
        for event in self.stream(
            messages, model=model, max_tokens=max_tokens, temperature=temperature
        ):
            if event.text or event.finish_reason:
                yield ChatResult(event.text, event.model, event.finish_reason)

    # -- other endpoints -----------------------------------------------------------

    def pull(self, model: str) -> Iterator[dict[str, Any]]:
        """``POST /api/pull``: NDJSON progress records, ending in ``status: success``."""
        response = self._send("POST", self._url("api/pull", api=False), {"model": model})
        try:
            finished = False
            for record in iter_ndjson(response.iter_lines()):
                finished = finished or record.get("status") == "success"
                yield record
            if not finished:
                raise ApiError("The model download ended before the console reported success.")
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc
        finally:
            response.close()

    def embed(
        self,
        inputs: str | list[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
        encoding_format: str = "float",
    ) -> dict[str, Any]:
        """``POST /v1/embeddings`` (OpenAI shape)."""
        body: dict[str, Any] = {"input": inputs, "encoding_format": encoding_format}
        if model:
            body["model"] = model
        if dimensions:
            body["dimensions"] = dimensions
        with self._gated():
            return self._json("POST", self._url("embeddings"), body)

    def image(self, prompt: str, *, steps: int = 1, seed: int | None = None) -> dict[str, Any]:
        """``POST /v1/images/generations`` (SD-Turbo, ``steps`` 1–4)."""
        if not 1 <= steps <= 4:
            raise XlrError("steps must be between 1 and 4.")
        body: dict[str, Any] = {"prompt": prompt, "steps": steps}
        if seed is not None:
            body["seed"] = seed
        with self._gated():
            return self._json("POST", self._url("images/generations"), body)

    def preference(
        self,
        label: str,
        messages: Sequence[Message],
        *,
        preferred_assistant: str | None = None,
    ) -> dict[str, Any]:
        """``POST /v1/preferences``: label ∈ like|dislike|correction|implicit."""
        body: dict[str, Any] = {"label": label, "messages": list(messages)}
        if preferred_assistant:
            body["preferred_assistant"] = preferred_assistant
        return self._json("POST", self._url("preferences"), body)

    def training_status(self) -> dict[str, Any]:
        """``GET /v1/training/status``: read-only snapshot."""
        return self._json("GET", self._url("training/status"))

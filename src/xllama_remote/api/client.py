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
import logging
import math
import random
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass
from typing import Any, Literal, Self
from urllib.parse import urlsplit, urlunsplit

import httpx

from xllama_remote import __version__
from xllama_remote.api import network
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
from xllama_remote.api.sampling import STANDARD, Sampling, accepted_from_health
from xllama_remote.api.sse import (
    SseReader,
    iter_ndjson,
    parse_json_object,
)
from xllama_remote.api.wire import (
    CatalogItem,
    Completion,
    Message,
    ModelInfo,
    StreamEvent,
    ToolCallAssembler,
    parse_catalog_item,
    parse_completion,
    parse_model,
    parse_usage,
    reasoning_of,
    str_or_none,
)


@dataclass(frozen=True)
class Upload:
    """A ``multipart/form-data`` body: form fields and one file, ``file``."""

    fields: dict[str, str]
    filename: str
    data: bytes
    content_type: str = "audio/wav"

    def files(self) -> dict[str, tuple[str, bytes, str]]:
        return {"file": (self.filename, self.data, self.content_type)}


@dataclass(frozen=True)
class RequestProgress:
    phase: Literal["sending", "waiting", "retry", "receiving"]
    status_code: int | None = None
    delay: float = 0.0


ProgressCallback = Callable[[RequestProgress], None]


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


RETRY_CHECK_S = 0.25  # a busy-retry wait looks at its cancel check this often
HEALTH_RETRY_S = 30.0  # a /health that failed is read again after this long

log = logging.getLogger(__name__)


def _ignore(_event: StreamEvent) -> None:
    """``complete()`` streams to stay alive; it has no use for the pieces."""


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
        negotiate_sampling: bool = False,
        server_info: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # True for xllama (and auto): read the accepted sampling fields from
        # /health on the first chat request. Never for other backends: their
        # /health, if any, is not this contract (api/sampling.py).
        self.negotiate_sampling = negotiate_sampling
        # A /health body already read by the caller (another client of the
        # same command), so it is not fetched again.
        self._server_info: dict[str, Any] | None = server_info
        self._server_info_lock = threading.Lock()
        self._server_info_retry_at = 0.0  # after a failed /health (monotonic)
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
            # A console on the LAN is never reached through HTTP(S)_PROXY (#70).
            **network.options(self.base_url),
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
        if isinstance(body, Upload):
            return self._client.build_request(
                method, url, data=body.fields, files=body.files(), headers=headers
            )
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
        check: Callable[[], None] | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Send with busy-retry; the response is opened in streaming mode.
        ``check`` runs during retry waits too, so a cancelled turn stops
        waiting for a busy console (and gives the daemon's gate back).
        ``retry=False`` sends once: a busy answer raises at once."""
        delays = self.retry.delays() if retry else iter(())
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
                    self._wait(delay, check)
                    continue
            raise error

    def _wait(self, delay: float, check: Callable[[], None] | None) -> None:
        if check is None:
            self.retry.sleep(delay)
            return
        steps = max(1, math.ceil(delay / RETRY_CHECK_S))
        for _ in range(steps):
            check()
            self.retry.sleep(delay / steps)
        check()

    def _json(
        self,
        method: str,
        url: str,
        body: object | None = None,
        *,
        on_progress: ProgressCallback | None = None,
        check: Callable[[], None] | None = None,
        retry: bool = True,
    ) -> dict[str, Any]:
        response = self._send(method, url, body, on_progress=on_progress, check=check, retry=retry)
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

    def server_info(self) -> dict[str, Any]:
        """``/health``, read once and kept; ``{}`` when it cannot be read
        (metadata is best effort: callers fall back to their defaults).

        A failure is not kept: it is read again after ``HEALTH_RETRY_S``. The
        daemon shares one client for its whole life, and one ``/health`` that
        timed out at the first request must not turn streaming and the
        per-model sampling off until it restarts. Threads share the read."""
        with self._server_info_lock:
            if self._server_info is not None:
                return self._server_info
            if time.monotonic() < self._server_info_retry_at:
                return {}
            try:
                self._server_info = self.health()
                return self._server_info
            except Exception:  # any failure means "nothing reported" for now
                log.debug("/health could not be read", exc_info=True)
                self._server_info_retry_at = time.monotonic() + HEALTH_RETRY_S
                return {}

    def streams_replies(self) -> bool:
        """The server streams chat replies and tool proposals alike (xllama
        ``/health`` ``capabilities.tools_stream``), so :meth:`complete` uses it.
        Only asked of xllama (``negotiate_sampling``): other servers' ``/health``,
        if any, is not this contract."""
        if not self.negotiate_sampling:
            return False
        caps = self.server_info().get("capabilities")
        return isinstance(caps, dict) and caps.get("tools_stream") is True

    def sampling_fields(self) -> frozenset[str]:
        """The sampling fields requests may carry (api/sampling.py)."""
        if not self.negotiate_sampling:
            return STANDARD
        return accepted_from_health(self.server_info()) or STANDARD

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

    def catalog(self) -> list[CatalogItem] | None:
        """xllama's ``GET /api/catalog``: what the console can download, or
        None when ``/health`` does not report ``capabilities.catalog`` (the
        route does not exist there: no download suggestions)."""
        caps = self.server_info().get("capabilities")
        if not (isinstance(caps, dict) and caps.get("catalog") is True):
            return None
        body = self._json("GET", self._url("api/catalog", api=False))
        data = body.get("data") or []
        if not isinstance(data, list):
            raise ApiError("GET /api/catalog is missing a data array.")
        return [
            parse_catalog_item(entry)
            for entry in data
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
        ]

    # -- chat ----------------------------------------------------------------------

    def chat_body(
        self,
        messages: Sequence[Message],
        *,
        stream: bool,
        model: str | None = None,
        max_tokens: int | None = 512,
        reasoning_budget_tokens: int | None = None,
        sampling: Sampling | None = None,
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
        sent = sampling.split(self.sampling_fields())[0] if sampling is not None else {}
        optional: dict[str, Any] = {
            "model": model or None,
            "max_tokens": max_tokens,
            "reasoning_budget_tokens": reasoning_budget_tokens,
            **sent,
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
        check: Callable[[], None] | None = None,
        **options: Any,
    ) -> Completion:
        """One whole reply from ``POST /v1/chat/completions``.

        On a server that streams every reply (:meth:`streams_replies`) the
        request is sent with ``stream: true`` and merged here. Without it, a
        long generation sends nothing until it ends: past ``timeout_s`` the
        client gives up while the console keeps the compute slot to the end.
        A stream carries keepalives, and a client that leaves it frees the slot.
        """
        if self.streams_replies():
            return self.stream_completion(
                messages, on_delta=_ignore, on_progress=on_progress, check=check, **options
            )
        body = self.chat_body(messages, stream=False, **options)
        with self._gated():
            payload = self._json(
                "POST", self._url("chat/completions"), body, on_progress=on_progress, check=check
            )
        return parse_completion(payload)

    def warm(self, messages: Sequence[Message], **options: Any) -> None:
        """Have the server evaluate ``messages`` now, so the next request that
        starts with them reuses its cached prompt prefix (xllama
        ``docs/api-endpoint.md``, «Prefix reuse for clients»).

        One request asking for a single token, not streamed, sent once: a busy
        console is serving someone else, and a warm-up is never worth a retry.
        ``options`` are :meth:`chat_body`'s, as the request it prepares sends them."""
        body = self.chat_body(messages, stream=False, **{**options, "max_tokens": 1})
        with self._gated():
            self._json("POST", self._url("chat/completions"), body, retry=False)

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
                "POST", self._url("chat/completions"), body, on_progress=on_progress, check=check
            )
            try:
                if on_progress:
                    on_progress(RequestProgress("waiting"))
                ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype != "text/event-stream":
                    response.read()
                    if check is not None:
                        check()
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
        calls = last.tool_calls
        if calls:
            cutoff = last.finish_reason in {"length", "content_filter"}
            valid_sse_finish = last.finish_reason in {"tool_calls", "function_call"}
            if cutoff:
                # Cut off mid-proposal: a partial call is not a call. The reply
                # comes back as what it is, an answer that ran out (the agent
                # stops it as "truncated"), not as an error or a call to run.
                calls = []
            elif not (last.from_json or valid_sse_finish):
                raise ApiError("The reply ended before completing tool calls.")
        return Completion(
            content="".join(text) or None,
            reasoning="".join(reasoning) or None,
            model=model,
            finish_reason=last.finish_reason,
            usage=last.usage,
            tool_calls=calls,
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
        calls = ToolCallAssembler()
        partial: list[str] = []
        finish: str | None = None
        model: str | None = None
        usage: dict[str, int] = {}
        try:
            for data in reader:
                payload = parse_json_object(data)
                if "error" in payload:
                    raise map_error_payload(payload["error"])
                model = str_or_none(payload.get("model")) or model
                usage = parse_usage(payload) or usage
                choices = payload.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                delta = choice.get("delta") or {}
                if isinstance(delta, dict):
                    calls.add(delta.get("tool_calls"))
                    thought = reasoning_of(delta)
                    text = delta.get("content")
                    if on_progress and (thought or text or delta.get("tool_calls")):
                        on_progress(RequestProgress("receiving"))
                        on_progress = None  # only the first useful delta changes the phase
                    if thought:
                        yield StreamEvent(reasoning=thought, model=model)
                    if isinstance(text, str) and text:
                        partial.append(text)
                        yield StreamEvent(text=text, model=model)
                finish = str_or_none(choice.get("finish_reason")) or finish
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise StreamTruncatedError("".join(partial)) from exc
        except httpx.TimeoutException:
            if partial:  # keep what arrived, as for a dropped connection
                raise StreamTruncatedError("".join(partial)) from None
            raise  # nothing yet: the timeout error (and its hint) is the right one
        if not reader.done:
            raise StreamTruncatedError("".join(partial))
        yield StreamEvent(finish_reason=finish, model=model, usage=usage, tool_calls=calls.calls())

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

    def transcribe(
        self,
        audio: bytes,
        *,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        """``POST /v1/audio/transcriptions`` (OpenAI subset, xllama ADR 0016):
        a WAV upload, the text back ('' for silence)."""
        fields = {"model": model, "response_format": "json"}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        with self._gated():
            body = self._json(
                "POST", self._url("audio/transcriptions"), Upload(fields, "audio.wav", audio)
            )
        text = body.get("text")
        if not isinstance(text, str):
            raise XlrError("The console returned no transcription text.")
        return text.strip()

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

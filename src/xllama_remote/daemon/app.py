# SPDX-License-Identifier: MIT
"""The daemon's ASGI app: endpoint checks first, then the routes.

Every request passes two checks before it reaches a route:

1. ``Host``, ``Origin`` and ``Authorization`` appear at most once (``400``):
   the guard and the routes must read the same values.
2. ``Host`` must name this daemon (``allowed_hosts``), and a present
   ``Origin`` must too; otherwise ``403``. A page on another site, or a DNS
   name rebound to 127.0.0.1, cannot reach the daemon. A request without
   ``Origin`` (the CLI, scripts) is accepted.
3. ``Authorization: Bearer <token>``; otherwise ``401`` with
   ``WWW-Authenticate: Bearer``. The token is never read from the URL. It is
   what the token file holds now (:class:`~xllama_remote.daemon.auth.TokenFile`):
   a rotation takes effect on the next request.

HTTP and WebSocket scopes are both checked; only ``lifespan`` passes through.
Errors are ``{"error": {"code": ..., "message": ...}}`` (ADR 0001).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from importlib import resources
from typing import Any
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from xllama_remote import __version__
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.daemon import auth, codes
from xllama_remote.daemon.service import ANONYMOUS, BadRequest, Busy, Service, ServiceError

log = logging.getLogger(__name__)

LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
# The web client (#46): static files, served without the token (a browser
# cannot send a header on navigation), behind the same Host/Origin checks.
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/favicon.ico": ("", ""),  # browsers ask for it; answered empty, not 401
}
# Every response: no framing, no sniffing, no referrer, no caching; the page
# may load only its own files and talk only to this daemon.
SECURITY_HEADERS = (
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        b"img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; "
        b"require-trusted-types-for 'script'",
    ),
    (b"cross-origin-resource-policy", b"same-origin"),  # no <script src> from other sites
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
    (b"x-frame-options", b"DENY"),
)
SINGLE = ("host", "origin", "authorization")
MAX_BODY = 1_000_000
KEEPALIVE_S = 15.0  # comment lines while a turn is quiet (ADR 0001: lease renewal)


def loopback_hosts(port: int) -> frozenset[str]:
    """``Host`` values a loopback daemon on ``port`` answers to."""
    return frozenset(f"{name}:{port}" for name in LOOPBACK_NAMES)


def _error(status: int, code: str, message: str, **headers: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status, headers=headers
    )


class EndpointGuard:
    """Host/Origin allowlist, then the bearer token (see the module docstring)."""

    def __init__(
        self, app: ASGIApp, *, token: auth.TokenFile, allowed_hosts: Iterable[str]
    ) -> None:
        self.app = app
        self.token = token
        self.allowed = frozenset(h.lower() for h in allowed_hosts)

    def _origin_ok(self, origin: str) -> bool:
        parts = urlsplit(origin)
        return parts.scheme == "http" and parts.netloc.lower() in self.allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        pairs = [(k.decode("latin-1").lower(), v.decode("latin-1")) for k, v in scope["headers"]]
        headers = dict(pairs)
        response: Response | None = None
        origin = headers.get("origin")
        if any(sum(1 for k, _ in pairs if k == name) > 1 for name in SINGLE):
            response = _error(
                400, codes.DUPLICATE_HEADER, "Host, Origin and Authorization once each."
            )
        elif headers.get("host", "").lower() not in self.allowed or (
            origin is not None and not self._origin_ok(origin)
        ):
            response = _error(
                403, codes.FORBIDDEN_HOST, "This host or origin may not use the daemon."
            )
        elif not (
            scope["type"] == "http"
            and scope.get("method") in ("GET", "HEAD")
            and scope.get("path") in PAGES
        ) and not auth.matches(self.token.current(), headers.get("authorization")):
            response = _error(
                401,
                "unauthorized",
                "Send the daemon token as `Authorization: Bearer <token>`.",
                **{"WWW-Authenticate": "Bearer"},
            )

        async def secured(message: Message) -> None:
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers", [])}
                extra = [(k, v) for k, v in SECURITY_HEADERS if k not in names]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        if response is not None:
            if scope["type"] == "websocket":  # refuse before accepting
                await send({"type": "websocket.close", "code": 1008})
            else:
                await response(scope, receive, secured)
            return
        await self.app(scope, receive, secured if scope["type"] == "http" else send)


class _ReleasingResponse(StreamingResponse):
    """A stream that gives the lease back even if its body never runs
    (the client left before the first byte)."""

    def __init__(self, content: AsyncIterator[str], release: Callable[[], None], **kw: Any):
        super().__init__(content, **kw)
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


CLIENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _client(request: Request) -> str:
    """``X-Xlr-Client``: a random id per CLI process or browser tab (ADR 0001).
    Clients that send none share one identity, which suits a lone curl."""
    raw = request.headers.get("x-xlr-client")
    if raw is None:
        return ANONYMOUS
    if not CLIENT_ID.fullmatch(raw):
        raise BadRequest("X-Xlr-Client must be 1–64 letters, digits, '-' or '_'.")
    return raw


async def _json_body(request: Request) -> dict[str, Any]:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY:
        raise BadRequest(f"The request body is limited to {MAX_BODY} bytes.")
    body = b""
    async for chunk in request.stream():  # stop at the cap, whatever was declared
        body += chunk
        if len(body) > MAX_BODY:
            raise BadRequest(f"The request body is limited to {MAX_BODY} bytes.")
    if not body:
        return {}
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise BadRequest("The request body is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise BadRequest("The request body must be a JSON object.")
    return data


def _frame(event: dict[str, Any]) -> str:
    """One turn event as an SSE frame, its ``id`` the frame's id."""
    body = {k: v for k, v in event.items() if k != "id"}
    data = json.dumps(body, ensure_ascii=False)
    return f"id: {event['id']}\nevent: {event['type']}\ndata: {data}\n\n"


async def _events(service: Service, request: Request) -> Response:
    """``GET /v1/sessions/{id}/events``: the turn's events as SSE after
    ``Last-Event-ID``, holding the session's lease while the stream is open."""
    session_id = request.path_params["session_id"]
    turn_log = await asyncio.to_thread(service.log_of, session_id)
    client = _client(request)
    if turn_log is None:
        await asyncio.to_thread(service.check_controller, session_id, client)
    else:  # the lease is taken here, so a loser gets 409, not an empty 200
        await asyncio.to_thread(service.attach, session_id, client)
    released = False

    def release() -> None:
        nonlocal released
        if turn_log is not None and not released:
            released = True
            service.detach(session_id, client)

    async def stream() -> AsyncIterator[str]:
        if turn_log is None:
            return
        index = turn_log.start_after(request.headers.get("last-event-id"))
        turn_log.attach()  # a reader: a pending approval can still be answered
        try:
            pending = turn_log.pending_before(index)
            if pending is not None:
                yield _frame(pending)  # a reconnect must see the open question again
            while True:
                fresh, done = await turn_log.next(index, KEEPALIVE_S)
                for event in fresh:
                    yield _frame(event)
                index += len(fresh)
                if (done and not fresh) or service.closing:
                    return
                if not fresh:
                    yield ": keepalive\n\n"  # also tells a dead client from a quiet turn
        finally:
            turn_log.detach()
            release()

    return _ReleasingResponse(
        stream(),
        release,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _service_routes(service: Service) -> list[Route]:
    """``/v1/models`` and ``/v1/sessions…``: list, create, read, update, delete,
    post a turn, its events, cancel."""

    async def models(_request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(service.models))

    async def sessions(request: Request) -> Response:
        if request.method == "GET":
            return JSONResponse({"sessions": await asyncio.to_thread(service.list_sessions)})
        body = await _json_body(request)
        model, tools, cwd = body.get("model"), body.get("tools", "read"), body.get("cwd")
        mode = body.get("mode", "default")
        for name, value in (("model", model), ("cwd", cwd)):
            if value is not None and not isinstance(value, str):
                raise BadRequest(f"{name} must be a string.")
        if not isinstance(tools, str) or not isinstance(mode, str):
            raise BadRequest("tools and mode must be strings.")
        created = await asyncio.to_thread(
            service.create, model=model, tools=tools, cwd=cwd, mode=mode
        )
        return JSONResponse(created, status_code=201)

    async def one(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        if request.method == "DELETE":
            await asyncio.to_thread(service.delete, session_id, _client(request))
            return Response(status_code=204)
        if request.method == "PATCH":
            body = await _json_body(request)
            return JSONResponse(
                await asyncio.to_thread(service.update, session_id, _client(request), body)
            )
        return JSONResponse(await asyncio.to_thread(service.get, session_id))

    async def messages(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        body = await _json_body(request)
        limits: dict[str, Any] = {
            k: body[k] for k in ("max_steps", "max_tokens", "temperature") if k in body
        }
        turn = await asyncio.to_thread(
            service.post, session_id, body.get("content"), _client(request), limits
        )
        events = f"/v1/sessions/{session_id}/events"
        return JSONResponse({"turn": turn, "events": events}, status_code=202)

    async def cancel(request: Request) -> Response:
        await asyncio.to_thread(service.cancel, request.path_params["session_id"], _client(request))
        return Response(status_code=202)

    async def approval(request: Request) -> Response:
        body = await _json_body(request)
        params = request.path_params
        await asyncio.to_thread(
            service.answer,
            params["session_id"],
            params["approval_id"],
            body.get("allow"),
            _client(request),
            body.get("reason"),
        )
        return Response(status_code=204)

    async def clear(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        return JSONResponse(await asyncio.to_thread(service.clear, session_id, _client(request)))

    async def compact(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        body = await _json_body(request)
        trim = body.get("trim", False)
        if not isinstance(trim, bool):
            raise BadRequest("trim must be true or false.")
        done = await asyncio.to_thread(service.compact, session_id, _client(request), trim=trim)
        return JSONResponse(done)

    async def state(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        return JSONResponse(await asyncio.to_thread(service.state_of, session_id, _client(request)))

    async def warm(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        await asyncio.to_thread(service.warm, session_id, _client(request))
        return Response(status_code=202)  # started; it runs in the background

    async def close(request: Request) -> Response:
        await asyncio.to_thread(
            service.close_session, request.path_params["session_id"], _client(request)
        )
        return Response(status_code=204)

    async def events(request: Request) -> Response:
        return await _events(service, request)

    sid = "/v1/sessions/{session_id}"
    return [
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/sessions", sessions, methods=["GET", "POST"]),
        Route(sid, one, methods=["GET", "PATCH", "DELETE"]),
        Route(sid + "/state", state, methods=["GET"]),
        Route(sid + "/clear", clear, methods=["POST"]),
        Route(sid + "/compact", compact, methods=["POST"]),
        Route(sid + "/messages", messages, methods=["POST"]),
        Route(sid + "/events", events, methods=["GET"]),
        Route(sid + "/cancel", cancel, methods=["POST"]),
        Route(sid + "/close", close, methods=["POST"]),
        Route(sid + "/warm", warm, methods=["POST"]),
        Route(sid + "/approvals/{approval_id}", approval, methods=["POST"]),
    ]


async def _service_error(_request: Request, exc: Exception) -> Response:
    """Every error in one shape. Not only the API's own: a bad config or an
    unreachable console while opening a session is a JSON error too."""
    if isinstance(exc, ServiceError):
        status, code, fields = exc.status, exc.code, exc.fields
    elif isinstance(exc, ConfigError):
        status, code, fields = 500, codes.CONFIG_ERROR, {}
    elif isinstance(exc, XlrError):
        status, code, fields = 502, codes.BACKEND_ERROR, {}
    else:
        raise exc
    headers = {"Retry-After": "2"} if isinstance(exc, Busy) else None
    body = {"error": {"code": code, "message": str(exc), **fields}}
    return JSONResponse(body, status_code=status, headers=headers)


async def _http_error(_request: Request, exc: Exception) -> Response:
    """Starlette's own errors (no such route, wrong method) in the API's shape."""
    if not isinstance(exc, HTTPException):  # registered for HTTPException only
        return await _unexpected(_request, exc)
    code = {404: codes.NOT_FOUND, 405: codes.METHOD_NOT_ALLOWED}.get(
        exc.status_code, codes.BAD_REQUEST
    )
    body = {"error": {"code": code, "message": exc.detail}}
    return JSONResponse(body, status_code=exc.status_code, headers=exc.headers)


async def _unexpected(_request: Request, exc: Exception) -> Response:
    """A bug: JSON for the client, the traceback for the daemon's log (Starlette
    logs the exception after this answer)."""
    return _error(500, codes.INTERNAL_ERROR, "Internal error; the daemon's log has the details.")


def build(
    *,
    token: auth.TokenFile,
    bind: str,
    port: int,
    allowed_hosts: Iterable[str],
    service: Service | None = None,
) -> ASGIApp:
    async def health(_request: Request) -> JSONResponse:
        # No console URL: what the daemon talks to is not the caller's business.
        return JSONResponse({"service": "xlr-daemon", "version": __version__, "bind": bind})

    async def page(request: Request) -> Response:
        name, media_type = PAGES[request.scope["path"]]
        if not name:
            return Response(status_code=204)
        body = resources.files("xllama_remote.daemon").joinpath("static", name).read_bytes()
        return Response(body, media_type=media_type)

    routes = [Route("/health", health, methods=["GET"])]
    routes += [Route(path, page, methods=["GET", "HEAD"]) for path in PAGES]
    lifespan = None
    if service is not None:
        routes += _service_routes(service)

        async def close_idle(every: float) -> None:
            while True:
                await asyncio.sleep(every)
                try:
                    await asyncio.to_thread(service.close_idle)
                except Exception:  # keep looking; one failure must not end the task
                    log.exception("idle session check failed")

        @asynccontextmanager
        async def lifespan(_app: Starlette) -> AsyncIterator[None]:
            every = service.idle_check_s
            reaper = asyncio.create_task(close_idle(every)) if every > 0 else None
            try:
                yield
            finally:  # stop turn workers, close every session's MCP hub
                if reaper is not None:
                    reaper.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reaper
                await asyncio.to_thread(service.shutdown)

    inner = Starlette(
        routes=routes,
        lifespan=lifespan,
        exception_handlers={
            XlrError: _service_error,
            HTTPException: _http_error,
            Exception: _unexpected,
        },
    )
    return EndpointGuard(inner, token=token, allowed_hosts=allowed_hosts)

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
   ``WWW-Authenticate: Bearer``. The token is never read from the URL.

HTTP and WebSocket scopes are both checked; only ``lifespan`` passes through.
Errors are ``{"error": {"code": ..., "message": ...}}`` (ADR 0001).
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from xllama_remote import __version__
from xllama_remote.daemon import auth

LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
SINGLE = ("host", "origin", "authorization")


def loopback_hosts(port: int) -> frozenset[str]:
    """``Host`` values a loopback daemon on ``port`` answers to."""
    return frozenset(f"{name}:{port}" for name in LOOPBACK_NAMES)


def _error(status: int, code: str, message: str, **headers: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status, headers=headers
    )


class EndpointGuard:
    """Host/Origin allowlist, then the bearer token (see the module docstring)."""

    def __init__(self, app: ASGIApp, *, token: str, allowed_hosts: Iterable[str]) -> None:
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
            response = _error(400, "duplicate_header", "Host, Origin and Authorization once each.")
        elif headers.get("host", "").lower() not in self.allowed or (
            origin is not None and not self._origin_ok(origin)
        ):
            response = _error(403, "forbidden_host", "This host or origin may not use the daemon.")
        elif not auth.matches(self.token, headers.get("authorization")):
            response = _error(
                401,
                "unauthorized",
                "Send the daemon token as `Authorization: Bearer <token>`.",
                **{"WWW-Authenticate": "Bearer"},
            )
        if response is not None:
            if scope["type"] == "websocket":  # refuse before accepting
                await send({"type": "websocket.close", "code": 1008})
            else:
                await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def build(*, token: str, bind: str, port: int, allowed_hosts: Iterable[str]) -> ASGIApp:
    async def health(_request: Request) -> JSONResponse:
        # No console URL: what the daemon talks to is not the caller's business.
        return JSONResponse({"service": "xlr-daemon", "version": __version__, "bind": bind})

    routes = [Route("/health", health, methods=["GET"])]
    inner = Starlette(routes=routes)
    return EndpointGuard(inner, token=token, allowed_hosts=allowed_hosts)

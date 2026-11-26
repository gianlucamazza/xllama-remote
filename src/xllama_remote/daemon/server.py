# SPDX-License-Identifier: MIT
"""Start the daemon in the foreground: claim the instance, bind, serve."""

from __future__ import annotations

import ipaddress
import os
import signal
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from xllama_remote import __version__
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.daemon import INSTALL_HINT, auth
from xllama_remote.daemon.service import Service
from xllama_remote.daemon.state import DaemonState, Instance


def loopback_address(host: str) -> str:
    """``host`` as 127.0.0.1 or ::1, or ConfigError (``--allow-lan`` is #45).

    Only the two names the Host allowlist knows: another loopback spelling
    (127.0.0.2, ::ffff:127.0.0.1) would bind, then refuse every request."""
    address = "127.0.0.1" if host == "localhost" else host
    try:
        canonical = str(ipaddress.ip_address(address))
    except ValueError:
        canonical = ""
    if canonical not in ("127.0.0.1", "::1"):
        raise ConfigError(
            f"The daemon binds only to loopback (127.0.0.1, ::1 or localhost), not {host!r}: "
            "it can run tools as you. LAN access is not available yet."
        )
    return canonical


GRACE_S = 5  # seconds open connections get to finish once the daemon stops


def _server_class(uvicorn: Any, service: Service | None) -> Any:
    """Uvicorn waits for open connections before the app's shutdown runs, and
    an event stream stays open while its turn runs. So turns are cancelled and
    streams woken as soon as shutdown starts, not after the connections end."""

    class Server(uvicorn.Server):  # type: ignore[misc]
        async def shutdown(self, sockets: Any = None) -> None:
            if service is not None:
                service.begin_shutdown()
            await super().shutdown(sockets=sockets)

        @contextmanager
        def capture_signals(self) -> Iterator[None]:
            # Uvicorn shuts down gracefully on SIGINT and SIGTERM only. A closed
            # terminal (SIGHUP) takes the same path, instead of an exception
            # raised into the event loop from a signal handler.
            hup = getattr(signal, "SIGHUP", None)
            main = threading.current_thread() is threading.main_thread()
            previous = signal.signal(hup, self.handle_exit) if hup and main else None
            try:
                with super().capture_signals():
                    yield
            finally:
                if previous is not None and hup is not None:
                    signal.signal(hup, previous)

    return Server


def _terminate(_signum: int, _frame: object) -> None:
    raise SystemExit(0)


def bind_socket(address: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name == "posix":  # on Windows it would let another process share the port
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((address, port))
        # Listen now: a client that reads the state file may connect before
        # Uvicorn serves, and must queue rather than be refused.
        sock.listen(128)
    except OSError as exc:
        sock.close()
        raise XlrError(f"Cannot listen on {address}:{port}: {exc.strerror or exc}") from exc
    return sock


def serve(
    host: str,
    port: int,
    *,
    token_path: Path | None = None,
    state_dir: Path | None = None,
    on_ready: Callable[[DaemonState], None] | None = None,
    service: Service | None = None,
) -> None:
    """Serve until Ctrl+C or SIGTERM. ``on_ready`` runs once the socket is bound."""
    try:
        import uvicorn
    except ImportError as exc:
        raise ConfigError(INSTALL_HINT) from exc
    from xllama_remote.daemon import app as app_mod

    address = loopback_address(host)
    instance = Instance(state_dir)
    instance.acquire()  # before the socket: a second start fails on the lock
    sock: socket.socket | None = None
    # SIGTERM and SIGHUP (a closed terminal) end the process with a
    # SystemExit, so the ``finally`` removes the state file. Uvicorn handles
    # them while it serves and raises them again after its shutdown, which
    # lands here too. Ctrl+C is a KeyboardInterrupt.
    main = threading.current_thread() is threading.main_thread()
    handled = [signal.SIGTERM, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])]
    previous = {sig: signal.signal(sig, _terminate) for sig in handled} if main else {}
    try:
        token_path = token_path or auth.default_path()
        secret = auth.ensure(token_path)
        sock = bind_socket(address, port)
        bound_port = sock.getsockname()[1]
        asgi = app_mod.build(
            token=secret,
            bind=address,
            port=bound_port,
            allowed_hosts=app_mod.loopback_hosts(bound_port),
            service=service,
        )
        lifespan: Literal["on", "off"] = "on" if service is not None else "off"
        config = uvicorn.Config(
            asgi,
            log_level="warning",
            access_log=False,
            lifespan=lifespan,
            timeout_graceful_shutdown=GRACE_S,
        )
        server = _server_class(uvicorn, service)(config)
        state = DaemonState(
            pid=os.getpid(),
            bind=address,
            port=bound_port,
            token_path=str(token_path),
            version=__version__,
        )
        instance.publish(state)
        if service is not None:
            base = state
            service.on_open = lambda ids: instance.publish(replace(base, sessions=ids))
        if on_ready is not None:
            on_ready(state)
        server.run(sockets=[sock])
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if sock is not None:
            sock.close()
        instance.release()

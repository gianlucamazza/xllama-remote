# SPDX-License-Identifier: MIT
"""Start the daemon in the foreground: claim the instance, bind, serve."""

from __future__ import annotations

import ipaddress
import os
import signal
import socket
import threading
from collections.abc import Callable
from pathlib import Path

from xllama_remote import __version__
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.daemon import INSTALL_HINT, auth
from xllama_remote.daemon.state import DaemonState, Instance


def loopback_address(host: str) -> str:
    """``host`` as a loopback address, or ConfigError (``--allow-lan`` is #45)."""
    address = "127.0.0.1" if host == "localhost" else host
    try:
        loopback = ipaddress.ip_address(address).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ConfigError(
            f"The daemon binds only to loopback addresses (127.0.0.1, ::1), not {host!r}: "
            "it can run tools as you. LAN access is not available yet."
        )
    return address


def _terminate(_signum: int, _frame: object) -> None:
    raise SystemExit(0)


def bind_socket(address: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((address, port))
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
        )
        config = uvicorn.Config(asgi, log_level="warning", access_log=False, lifespan="off")
        server = uvicorn.Server(config)
        state = DaemonState(
            pid=os.getpid(),
            bind=address,
            port=bound_port,
            token_path=str(token_path),
            version=__version__,
        )
        instance.publish(state)
        if on_ready is not None:
            on_ready(state)
        # Uvicorn shuts down on SIGINT/SIGTERM, then raises the signal again
        # with the handlers it found. Make SIGTERM a SystemExit so the
        # ``finally`` below removes the state file (SIGINT is KeyboardInterrupt).
        main = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGTERM, _terminate) if main else None
        try:
            server.run(sockets=[sock])
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
    finally:
        if sock is not None:
            sock.close()
        instance.release()

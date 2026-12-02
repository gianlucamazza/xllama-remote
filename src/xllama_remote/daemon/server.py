# SPDX-License-Identifier: MIT
"""Start the daemon in the foreground: claim the instance, bind, serve."""

from __future__ import annotations

import ipaddress
import os
import re
import signal
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from xllama_remote import __version__
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.daemon import INSTALL_HINT, auth
from xllama_remote.daemon.service import Service
from xllama_remote.daemon.state import DaemonState, Instance

LOOPBACK = ("127.0.0.1", "::1")
HOST_NAME = re.compile(
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
)

if TYPE_CHECKING:
    import uvicorn


@dataclass(frozen=True)
class Bind:
    """Where the daemon listens. ``lan``: reachable from other machines."""

    address: str  # canonical IP
    lan: bool
    wildcard: bool  # 0.0.0.0 or :: (every interface)


def loopback_address(host: str) -> str:
    """``host`` as 127.0.0.1 or ::1, or ConfigError."""
    bind = bind_address(host, allow_lan=False)
    return bind.address


def bind_address(host: str, *, allow_lan: bool) -> Bind:
    """The address to bind for ``host``, under the rules of ADR 0001 / #45.

    Loopback (127.0.0.1, ::1, localhost) is the default. Any other address
    needs ``allow_lan``: this process can run tools as you. A public address
    is refused even then (off the LAN, use a private tunnel), and so are
    multicast and reserved ones. Only the canonical loopback spellings are
    accepted, since the Host allowlist names those (127.0.0.2 would bind and
    then refuse every request)."""
    raw = "127.0.0.1" if host == "localhost" else host.strip("[]")
    if "%" in raw:
        raise ConfigError(
            f"{host}: a link-local address with a zone cannot be reached by a browser "
            "(it sends Host without the zone); use the LAN's IPv4 or a ULA address."
        )
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError as exc:
        raise ConfigError(f"--host must be an IP address (or localhost), not {host!r}.") from exc
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        raise ConfigError(f"Write {host} as its IPv4 address, {ip.ipv4_mapped}.")
    canonical = str(ip)
    if canonical in LOOPBACK:
        return Bind(canonical, lan=False, wildcard=False)
    if ip.is_loopback:
        raise ConfigError(f"Use 127.0.0.1 or ::1 for loopback, not {host!r}.")
    if not allow_lan:
        raise ConfigError(
            f"{host} is not a loopback address. The daemon can run tools as you: pass "
            "--allow-lan to listen on the LAN (see SECURITY.md), or keep the default."
        )
    if ip.is_unspecified:  # before is_reserved: "::" is in the reserved ::/8
        return Bind(canonical, lan=True, wildcard=True)
    if ip.is_multicast or ip.is_reserved:
        raise ConfigError(f"{host} is a multicast or reserved address; the daemon cannot bind it.")
    if ip.is_link_local:
        raise ConfigError(
            f"{host} is link-local; use the LAN's IPv4 address or an IPv6 ULA (fd00::/8)."
        )
    # 6to4 and Teredo wrap a public IPv4 address but are not "global" to ipaddress.
    tunnels = (ipaddress.ip_network("2002::/16"), ipaddress.ip_network("2001::/32"))
    if ip.is_global or any(ip in net for net in tunnels):
        raise ConfigError(
            f"{host} is a public address. Never expose the daemon to the internet: reach it "
            "through a private tunnel (Tailscale, WireGuard, SSH) instead."
        )
    return Bind(canonical, lan=True, wildcard=False)


def host_names(raw: object) -> tuple[str, ...]:
    """``[daemon] allowed_hosts``: names or addresses clients use for the
    daemon (``pc.local``, a tailnet name), without ports; lower-cased."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
        raise ConfigError("[daemon] allowed_hosts must be a list of host names.")
    names: list[str] = []
    for name in raw:
        value = name.strip().lower().rstrip(".")
        if "%" in value:
            raise ConfigError(
                f"[daemon] allowed_hosts: {name!r} has a zone; browsers never send one."
            )
        try:
            ip = ipaddress.ip_address(value.strip("[]"))
        except ValueError:
            if not HOST_NAME.fullmatch(value):
                raise ConfigError(f"[daemon] allowed_hosts: {name!r} is not a host name.") from None
            names.append(value)
        else:
            names.append(f"[{ip}]" if ip.version == 6 else str(ip))
    return tuple(dict.fromkeys(names))


def allowed_hosts(bind: Bind, port: int, extra: tuple[str, ...]) -> frozenset[str]:
    """``Host`` values the daemon answers to. On loopback: the loopback names
    only, whatever the config says. On the LAN: the bound address, the
    names in ``[daemon] allowed_hosts``, and loopback for a wildcard bind.
    This guards against DNS rebinding; it is not access control (any client
    can send any Host), the token is."""
    if not bind.lan:
        names = {"127.0.0.1", "localhost", "[::1]"}
    else:
        names = set(extra)
        if bind.wildcard:
            names |= {"127.0.0.1", "localhost", "[::1]"}
        else:
            names.add(f"[{bind.address}]" if ":" in bind.address else bind.address)
    hosts = {f"{name}:{port}" for name in names}
    if port == 80:  # browsers leave the default port out of Host and Origin
        hosts |= names
    return frozenset(hosts)


GRACE_S = 5  # seconds open connections get to finish once the daemon stops


def _server_class(service: Service | None) -> type[uvicorn.Server]:
    """Uvicorn waits for open connections before the app's shutdown runs, and
    an event stream stays open while its turn runs. So turns are cancelled and
    streams woken as soon as shutdown starts, not after the connections end."""
    import uvicorn  # the [daemon] extra, imported only when a daemon starts

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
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
    allow_lan: bool = False,
    extra_hosts: tuple[str, ...] = (),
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

    bind = bind_address(host, allow_lan=allow_lan)
    if bind.wildcard and not extra_hosts:
        raise ConfigError(
            f"Listening on every interface ({host}) needs [daemon] allowed_hosts: the names "
            "or addresses clients will use (this PC's LAN address, pc.local, a tailnet name)."
        )
    token_path = token_path or auth.default_path()
    lan_token: auth.TokenFile | None = None
    if bind.lan:
        try:  # off loopback, the token must exist before anything listens
            lan_token = auth.TokenFile(token_path)
        except FileNotFoundError:
            raise ConfigError(
                "Create the token first with `xlr daemon token`, then copy it to the "
                "clients; the daemon does not start on the LAN without one."
            ) from None
    address = bind.address
    instance = Instance(state_dir)
    instance.acquire()  # before the socket: a second start fails on the lock
    sock: socket.socket | None = None
    # SIGTERM, SIGHUP (a closed terminal) and, on Windows, SIGBREAK (Ctrl+Break
    # or a closed console window) end the process with a SystemExit, so the
    # ``finally`` removes the state file. Uvicorn handles SIGTERM and SIGBREAK
    # while it serves and raises them again after its shutdown, which lands
    # here too; without a handler, SIGBREAK would end the process there and
    # leave the state file behind. Ctrl+C is a KeyboardInterrupt.
    main = threading.current_thread() is threading.main_thread()
    handled = [
        signal.SIGTERM,
        *(getattr(signal, name) for name in ("SIGHUP", "SIGBREAK") if hasattr(signal, name)),
    ]
    previous = {sig: signal.signal(sig, _terminate) for sig in handled} if main else {}
    try:
        # On the LAN, the token just read: never a new one created meanwhile.
        # Either way the daemon follows the file from now on (a rotation).
        token = lan_token if lan_token is not None else auth.TokenFile(token_path, create=True)
        sock = bind_socket(address, port)
        bound_port = sock.getsockname()[1]
        asgi = app_mod.build(
            token=token,
            bind=address,
            port=bound_port,
            allowed_hosts=allowed_hosts(bind, bound_port, extra_hosts),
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
        server = _server_class(service)(config)
        state = DaemonState(
            pid=os.getpid(),
            bind=address,
            port=bound_port,
            token_path=str(token_path),
            version=__version__,
            session_folder_grants=True,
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

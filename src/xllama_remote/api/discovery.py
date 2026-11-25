# SPDX-License-Identifier: MIT
"""Find xllama consoles on the local network (``xlr discover``, opt-in).

Nothing here runs unless the user asks. The scan is limited to private
IPv4 ranges (RFC 1918 / link-local) of at most 1024 addresses: by default
the network of the interface that holds the default route, found by
"connecting" a UDP socket, which sends no packet. Its size comes from the
interface netmask on Linux; a larger network, or an unknown size, gets the
/24 around this machine, and the caller says so. Each address gets a TCP connect on the
LAN API port with a short timeout; open ports get ``GET /health``, and only
``{"status": "ok", "service": "xllama"}`` counts as a console.
"""

from __future__ import annotations

import ipaddress
import socket
import sys
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx

from xllama_remote.api.errors import ConfigError

DEFAULT_PORT = 11434
MAX_HOSTS = 1024
WORKERS = 64
# What may be scanned: RFC 1918 and IPv4 link-local. Not Python's is_private,
# which also accepts 0.0.0.0/8, 100.64/10's neighbours, TEST-NETs and 240/4.
LAN_RANGES = tuple(
    ipaddress.IPv4Network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")
)
# Any routable address works: connect() on UDP only picks the route.
ROUTE_PROBE = ("192.0.2.1", 9)  # RFC 5737 TEST-NET-1, never answered
FALLBACK_PREFIX = 24
SIOCGIFADDR, SIOCGIFNETMASK = 0x8915, 0x891B  # linux/sockios.h


@dataclass(frozen=True)
class Console:
    host: str
    port: int
    service: str
    version: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


def prefix_length(address: str) -> int | None:
    """Netmask length of the interface whose primary address is ``address``.

    Linux only (``SIOCGIFNETMASK``, no dependency); None elsewhere or if not found."""
    if not sys.platform.startswith("linux"):
        return None
    import fcntl
    import struct

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _index, name in socket.if_nameindex():
            request = struct.pack("256s", name.encode()[:15])
            try:
                own = fcntl.ioctl(sock.fileno(), SIOCGIFADDR, request)[20:24]
                if socket.inet_ntoa(own) != address:
                    continue
                mask = fcntl.ioctl(sock.fileno(), SIOCGIFNETMASK, request)[20:24]
            except OSError:
                continue  # no IPv4 address on this interface
            return ipaddress.IPv4Network(f"0.0.0.0/{socket.inet_ntoa(mask)}").prefixlen
    return None


def local_subnet() -> tuple[ipaddress.IPv4Network, str | None]:
    """This machine's LAN network, and a note when only part of it is scanned."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(ROUTE_PROBE)
            address = sock.getsockname()[0]
        except OSError as exc:
            raise ConfigError(f"No IPv4 route found ({exc}); pass --subnet.") from exc
    prefix = prefix_length(address)
    note = None
    if prefix is None:
        prefix = FALLBACK_PREFIX
        note = "network size unknown here: scanning the /24 around this machine"
    elif 2 ** (32 - prefix) > MAX_HOSTS:
        note = (
            f"your network is a /{prefix}: scanning the /24 around this machine; "
            "pass --subnet for other parts"
        )
        prefix = FALLBACK_PREFIX
    net = ipaddress.ip_network(f"{address}/{prefix}", strict=False)
    try:
        return parse_subnet(str(net)), note
    except ConfigError as exc:
        raise ConfigError(
            f"This machine's address is not on a LAN range ({exc}); pass --subnet."
        ) from exc


def parse_subnet(text: str) -> ipaddress.IPv4Network:
    """A private IPv4 network small enough to scan."""
    try:
        net = ipaddress.ip_network(text, strict=False)
    except ValueError as exc:
        raise ConfigError(f"Not a network: {text!r} (e.g. 192.168.1.0/24).") from exc
    if not isinstance(net, ipaddress.IPv4Network):
        raise ConfigError("Only IPv4 networks can be scanned.")
    if not any(net.subnet_of(lan) for lan in LAN_RANGES):
        raise ConfigError(f"{net} is not a private LAN range (RFC 1918 or link-local).")
    if net.num_addresses > MAX_HOSTS:
        raise ConfigError(f"{net} has {net.num_addresses} addresses; the limit is {MAX_HOSTS}.")
    return net


def _hosts(net: ipaddress.IPv4Network) -> list[str]:
    hosts = list(net.hosts()) or [net.network_address]
    return [str(h) for h in hosts]


def tcp_open(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def identify(host: str, port: int, timeout: float) -> Console | None:
    """A console if ``/health`` answers like xllama."""
    try:
        # trust_env=False: a LAN probe must not go out through the user's proxy.
        response = httpx.get(f"http://{host}:{port}/health", timeout=timeout, trust_env=False)
        body: Any = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("status") != "ok":
        return None
    service = body.get("service")
    if service != "xllama":
        return None
    version = body.get("version")
    return Console(host, port, service, version if isinstance(version, str) else None)


def scan(
    net: ipaddress.IPv4Network,
    *,
    port: int = DEFAULT_PORT,
    timeout: float = 0.5,
    probe: Callable[[str, int, float], bool] = tcp_open,
    ident: Callable[[str, int, float], Console | None] = identify,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Console]:
    """Consoles in ``net``, sorted by address."""
    hosts = _hosts(net)
    done = 0
    lock = threading.Lock()

    def check(host: str) -> Console | None:
        nonlocal done
        found = ident(host, port, max(timeout * 4, 2.0)) if probe(host, port, timeout) else None
        with lock:
            done += 1
            if on_progress:
                on_progress(done, len(hosts))
        return found

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(hosts))) as pool:
        results: Iterable[Console | None] = pool.map(check, hosts)
        found = [c for c in results if c is not None]
    return sorted(found, key=lambda c: ipaddress.ip_address(c.host))

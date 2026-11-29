# SPDX-License-Identifier: MIT
"""Which requests may use the environment's proxy (#70).

A host on this machine or the LAN (the console, a self-hosted search engine)
is reached directly: a proxy from ``HTTP_PROXY``/``HTTPS_PROXY``/``ALL_PROXY``
would fail on it, or receive what is sent (prompts, search queries). A host on
the internet keeps the environment's proxy and ``NO_PROXY``.
"""

from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urlsplit

import httpx

# Names that only resolve on this machine or the local network: localhost,
# mDNS (RFC 6762), the home network (RFC 8375), ICANN's private-use .internal,
# the common router suffix .lan, and a bare single-label name.
_LOCAL_SUFFIXES = (".localhost", ".local", ".home.arpa", ".internal", ".lan")


def is_local_host(host: str) -> bool:
    """Whether ``host`` is on this machine or the LAN, so a request to it must
    never go through a proxy from the environment (#70): an address that is
    not global (loopback, RFC 1918, link-local, CGNAT, IPv6 ULA) or a local
    name. No DNS lookup: the answer depends on the URL alone."""
    name = host.strip("[]").rstrip(".").lower()
    if not name:
        return False
    try:
        ip = ipaddress.ip_address(name.split("%", 1)[0])  # drop an IPv6 zone id
    except ValueError:
        return name == "localhost" or name.endswith(_LOCAL_SUFFIXES) or "." not in name
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # 0.0.0.0 and :: (copied from a server's listen address) reach this machine.
    return not ip.is_global and not ip.is_multicast


def options(url: str) -> dict[str, Any]:
    """``httpx`` client options for requests to ``url``. For a local host the
    environment is not trusted for proxies, but its CA settings still are
    (``SSL_CERT_FILE``, ``SSL_CERT_DIR``): ``trust_env=False`` alone would drop
    them, and a private CA on an https LAN backend would stop verifying."""
    if not is_local_host(urlsplit(url).hostname or ""):
        return {"trust_env": True}
    return {"trust_env": False, "verify": httpx.create_ssl_context()}

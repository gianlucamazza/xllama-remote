# SPDX-License-Identifier: MIT
"""A GET for model-chosen URLs that cannot reach this machine or its network.

The console's LAN API has no authentication, and neither do most things on
a home network (routers, printers, NAS admin pages, ``localhost`` dev
servers), so a fetch the model can steer must only reach the public
internet:

* the host is resolved here and every address must be global (no private,
  loopback, link-local, CGNAT, multicast or reserved ranges, IPv4-mapped
  IPv6 included); the request then goes to that exact address, with the
  real name in ``Host`` and in TLS SNI, so the certificate is still checked
  for the name and a second DNS answer (rebinding) cannot change the target;
* redirects are followed here, at most :data:`MAX_REDIRECTS`, each hop
  checked like the first;
* only ``http``/``https``, no credentials in the URL, no cookies, no
  proxy from the environment (it would see the pinned address, not the name);
* a body limit, a timeout and a short list of text content types.

robots.txt is honoured when asked (URLs the model found, not ones the user
typed), as the MCP reference fetch server does.
"""

from __future__ import annotations

import ipaddress
import socket
import time
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import httpx

from xllama_remote import __version__
from xllama_remote.harness.tools import ToolError

USER_AGENT = f"xlr/{__version__} (+https://github.com/gianlucamazza/xllama-remote)"
ROBOTS_AGENT = "xlr"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TIMEOUT_S = 20.0
TEXT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "application/json",
)
HTML_TYPES = ("text/html", "application/xhtml+xml")
Resolver = Callable[[str, int], list[str]]
RedirectCheck = Callable[[str, str], None]  # (from, to); raises FetchError to stop
TOTAL_TIMEOUT_S = 45.0  # the whole fetch, against servers that trickle bytes
# Embedded-IPv4 and legacy IPv6 ranges ip.is_global does not settle by itself.
LEGACY_V6 = tuple(
    ipaddress.IPv6Network(n)
    for n in ("::/96", "fec0::/10")  # IPv4-compatible, site-local
)
NAT64 = ipaddress.IPv6Network("64:ff9b::/96")


class FetchError(ToolError):
    """The page could not be fetched; the model sees why."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, when the server answered with an error


def system_resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError(f"cannot resolve {host}: {exc.strerror}") from exc
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if any(ip in net for net in LEGACY_V6):
            return False
        embedded = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embedded is None and ip in NAT64:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            return embedded.is_global and not embedded.is_multicast
    return ip.is_global and not ip.is_multicast


@dataclass(frozen=True)
class Page:
    url: str  # after redirects
    content_type: str
    text: str
    truncated: bool  # the body was cut at max_bytes


@dataclass
class Fetcher:
    max_bytes: int = MAX_BYTES
    timeout_s: float = TIMEOUT_S
    resolve: Resolver = system_resolve
    transport: httpx.BaseTransport | None = None  # tests
    _robots: dict[str, urllib.robotparser.RobotFileParser | None] = field(
        default_factory=dict, repr=False
    )
    _deadline: float = field(default=0.0, repr=False)

    def get(self, url: str, *, robots: bool, on_redirect: RedirectCheck | None = None) -> Page:
        with httpx.Client(
            transport=self.transport,
            trust_env=False,
            follow_redirects=False,
            timeout=self.timeout_s,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": ", ".join(TEXT_TYPES) + ";q=0.9",
                # No brotli/zstd: one compressed chunk must not expand without bound.
                "Accept-Encoding": "gzip, deflate",
            },
        ) as client:
            self._deadline = time.monotonic() + TOTAL_TIMEOUT_S
            return self._get(client, url, robots=robots, on_redirect=on_redirect)

    def _get(
        self,
        client: httpx.Client,
        url: str,
        *,
        robots: bool,
        any_type: bool = False,
        on_redirect: RedirectCheck | None = None,
    ) -> Page:
        for _hop in range(MAX_REDIRECTS + 1):
            if robots and not self._allowed(client, url):
                raise FetchError(f"robots.txt of {urlsplit(url).netloc} disallows {url}")
            response = self._send(client, url)
            try:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise FetchError(f"HTTP {response.status_code} without a Location")
                    target = urljoin(url, location)
                    if on_redirect is not None:
                        on_redirect(url, target)  # the permission engine, per hop
                    url = target
                    continue
                if response.status_code >= 400:
                    raise FetchError(f"HTTP {response.status_code} for {url}", response.status_code)
                ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype not in TEXT_TYPES and not any_type:
                    raise FetchError(
                        f"{url} is {ctype or 'of unknown type'}; web_fetch reads text and HTML only"
                    )
                body, truncated = self._read(response)
                try:
                    text = body.decode(response.charset_encoding or "utf-8", errors="replace")
                except LookupError:  # a charset Python does not know
                    text = body.decode("utf-8", errors="replace")
                return Page(url, ctype, text, truncated)
            finally:
                response.close()
        raise FetchError(f"more than {MAX_REDIRECTS} redirects")

    def _send(self, client: httpx.Client, url: str) -> httpx.Response:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise FetchError(f"not an http(s) URL: {url}")
        if parts.username or parts.password:
            raise FetchError("URLs with credentials are not fetched")
        host = parts.hostname
        port = parts.port or (443 if parts.scheme == "https" else 80)
        addresses = self.resolve(host, port)
        blocked = [a for a in addresses if not is_public(a)]
        if not addresses or blocked:
            where = blocked[0] if blocked else "no address"
            raise FetchError(
                f"{host} resolves to {where}: web_fetch only reaches public internet "
                "addresses, never this machine or the local network"
            )
        target = httpx.URL(url).copy_with(host=addresses[0])
        headers = {"Host": parts.netloc.rsplit("@", 1)[-1]}
        extensions = {"sni_hostname": host} if parts.scheme == "https" else {}
        request = client.build_request("GET", target, headers=headers, extensions=extensions)
        try:
            return client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise FetchError(f"{host} timed out") from exc
        except httpx.HTTPError as exc:
            raise FetchError(f"{host}: {exc}") from exc

    def _read(self, response: httpx.Response) -> tuple[bytes, bool]:
        chunks: list[bytes] = []
        size = 0
        try:
            for chunk in response.iter_bytes():
                if time.monotonic() > self._deadline:
                    raise FetchError(f"the page took longer than {TOTAL_TIMEOUT_S:g} s")
                chunks.append(chunk)
                size += len(chunk)
                if size >= self.max_bytes:
                    return b"".join(chunks)[: self.max_bytes], True
        except httpx.HTTPError as exc:
            raise FetchError(f"reading the page failed: {exc}") from exc
        return b"".join(chunks), False

    def _allowed(self, client: httpx.Client, url: str) -> bool:
        parts = urlsplit(url)
        key = f"{parts.scheme}://{parts.netloc}"
        if key not in self._robots:
            self._robots[key] = self._load_robots(client, key)
        parser = self._robots[key]
        return parser is None or parser.can_fetch(ROBOTS_AGENT, url)

    def _load_robots(
        self, client: httpx.Client, origin: str
    ) -> urllib.robotparser.RobotFileParser | None:
        """The site's rules; None (allow) when it has none (RFC 9309: 4xx)."""
        parser = urllib.robotparser.RobotFileParser()
        try:
            page = self._get(client, f"{origin}/robots.txt", robots=False, any_type=True)
        except FetchError as exc:
            if exc.status is not None and 400 <= exc.status < 500:
                return None
            parser.parse(["User-agent: *", "Disallow: /"])  # unreachable: assume disallowed
            return parser
        parser.parse(page.text.splitlines())
        return parser

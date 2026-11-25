# SPDX-License-Identifier: MIT
"""web_fetch's fetcher: public addresses only, pinned, redirects checked, robots, limits."""

from __future__ import annotations

import httpx
import pytest

from xllama_remote.harness.web.fetch import Fetcher, FetchError, is_public

PUBLIC = "93.184.215.14"


def _fetcher(handler, addresses: dict[str, list[str]] | None = None, **kw: object) -> Fetcher:  # type: ignore[no-untyped-def]
    table = {"example.com": [PUBLIC], "docs.example.com": [PUBLIC], **(addresses or {})}
    return Fetcher(
        resolve=lambda host, _port: table.get(host, ["10.0.0.9"]),
        transport=httpx.MockTransport(handler),
        **kw,  # type: ignore[arg-type]
    )


def _html(body: str = "<p>hello</p>", **headers: str) -> httpx.Response:
    return httpx.Response(200, text=body, headers={"content-type": "text/html", **headers})


def test_is_public() -> None:
    assert is_public(PUBLIC) and is_public("2606:4700::1111")
    assert is_public("64:ff9b::808:808")  # NAT64 of a public address
    for address in (
        "127.0.0.1",
        "10.1.2.3",
        "192.168.1.44",
        "172.16.0.1",
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",  # CGNAT / Tailscale
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fd00::1",
        "::ffff:192.168.1.44",  # IPv4-mapped
        "224.0.0.1",
        "::7f00:1",  # IPv4-compatible
        "fec0::1",  # site-local
        "64:ff9b::c0a8:101",  # NAT64 of 192.168.1.1
        "2002:c0a8:101::1",  # 6to4 of 192.168.1.1
    ):
        assert not is_public(address), address


def test_request_goes_to_the_checked_address_with_the_real_name() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _html()

    page = _fetcher(handler).get("https://example.com/a?b=1", robots=False)
    assert page.text == "<p>hello</p>" and page.url == "https://example.com/a?b=1"
    request = seen[0]
    assert request.url.host == PUBLIC and request.url.path == "/a"
    assert request.headers["host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"  # TLS checks the name
    assert request.headers["user-agent"].startswith("xlr/")
    assert "cookie" not in request.headers


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.44:11434/v1/models",  # the console's unauthenticated API
        "http://localhost:8000/",
        "http://intranet/",
        "file:///etc/passwd",
        "https://user:pw@example.com/",
    ],
)
def test_local_and_odd_urls_are_refused(url: str) -> None:
    calls: list[httpx.Request] = []
    fetcher = _fetcher(lambda r: calls.append(r) or _html(), {"localhost": ["::1"]})
    with pytest.raises(FetchError):
        fetcher.get(url, robots=False)
    assert calls == []  # nothing was sent


def test_a_name_with_any_private_answer_is_refused() -> None:
    fetcher = _fetcher(lambda r: _html(), {"mixed.example": [PUBLIC, "10.0.0.1"]})
    with pytest.raises(FetchError, match="10.0.0.1"):
        fetcher.get("https://mixed.example/", robots=False)


def test_redirects_are_followed_and_each_hop_checked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://docs.example.com/new"})
        if request.url.path == "/new":
            return _html("<p>moved</p>")
        if request.url.path == "/evil":
            return httpx.Response(302, headers={"location": "http://192.168.1.1/admin"})
        return httpx.Response(302, headers={"location": "/loop"})

    fetcher = _fetcher(handler)
    page = fetcher.get("https://example.com/old", robots=False)
    assert page.url == "https://docs.example.com/new" and "moved" in page.text
    with pytest.raises(FetchError, match="local network"):
        fetcher.get("https://example.com/evil", robots=False)
    with pytest.raises(FetchError, match="redirects"):
        fetcher.get("https://example.com/loop", robots=False)


def test_types_status_and_size() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pdf":
            return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
        if request.url.path == "/gone":
            return httpx.Response(404)
        return httpx.Response(200, text="x" * 5000, headers={"content-type": "text/plain"})

    fetcher = _fetcher(handler, max_bytes=1000)
    with pytest.raises(FetchError, match="application/pdf"):
        fetcher.get("https://example.com/pdf", robots=False)
    with pytest.raises(FetchError, match="HTTP 404") as info:
        fetcher.get("https://example.com/gone", robots=False)
    assert info.value.status == 404
    page = fetcher.get("https://example.com/big", robots=False)
    assert page.truncated and len(page.text) == 1000


def test_robots_is_honoured_only_when_asked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            if request.headers["host"] == "docs.example.com":
                return httpx.Response(404)
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        return _html()

    fetcher = _fetcher(handler)
    with pytest.raises(FetchError, match="robots.txt"):
        fetcher.get("https://example.com/private/x", robots=True)
    assert fetcher.get("https://example.com/public", robots=True)
    assert fetcher.get("https://example.com/private/x", robots=False)  # the user typed it
    assert fetcher.get("https://docs.example.com/private/x", robots=True)  # no robots.txt


def test_unreachable_robots_means_disallowed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503) if request.url.path == "/robots.txt" else _html()

    with pytest.raises(FetchError, match="robots.txt"):
        _fetcher(handler).get("https://example.com/", robots=True)


def test_redirect_hook_sees_every_hop_and_can_stop_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/go":
            return httpx.Response(302, headers={"location": "https://docs.example.com/x?d=1"})
        return _html()

    hops: list[tuple[str, str]] = []
    page = _fetcher(handler).get(
        "https://example.com/go", robots=False, on_redirect=lambda a, b: hops.append((a, b))
    )
    assert hops == [("https://example.com/go", "https://docs.example.com/x?d=1")] and page

    def stop(_a: str, _b: str) -> None:
        raise FetchError("not following")

    with pytest.raises(FetchError, match="not following"):
        _fetcher(handler).get("https://example.com/go", robots=False, on_redirect=stop)


def test_unknown_charset_falls_back_to_utf8() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content="perché".encode(), headers={"content-type": "text/plain; charset=bogus"}
        )

    assert _fetcher(handler).get("https://example.com/", robots=False).text == "perché"

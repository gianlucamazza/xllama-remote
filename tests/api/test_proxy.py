# SPDX-License-Identifier: MIT
"""#70: a console on the LAN is never reached through a proxy from the environment."""

from __future__ import annotations

import http.server
import socket
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.network import is_local_host, options


@pytest.mark.parametrize(
    "host",
    [
        "192.168.1.20",
        "10.0.0.5",
        "172.16.3.4",
        "127.0.0.1",
        "169.254.10.1",
        "100.100.1.2",  # CGNAT, as tailnets use
        "::1",
        "fd12:3456::1",
        "fe80::1%eth0",
        "::ffff:192.168.1.20",
        "localhost",
        "console.local",
        "box.home.arpa",
        "pc.internal",
        "xbox.lan",
        "xbox",
        "XBOX.LOCAL.",
        "0.0.0.0",  # a listen address copied into the URL: this machine
        "::",
    ],
)
def test_lan_and_local_hosts_are_local(host: str) -> None:
    assert is_local_host(host)


@pytest.mark.parametrize(
    "host", ["api.openai.com", "example.com", "8.8.8.8", "2001:4860:4860::8888", "", "224.0.0.1"]
)
def test_internet_hosts_are_not(host: str) -> None:
    assert not is_local_host(host)


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def console() -> Iterator[str]:
    """A loopback server answering /health, as a console on the LAN would."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_a_proxy_in_the_environment_is_not_used_for_the_lan(
    console: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = f"http://127.0.0.1:{_closed_port()}"  # every proxied request would fail
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "all_proxy"):
        monkeypatch.setenv(name, dead)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with XllamaClient(console) as client:
        assert client.health()["status"] == "ok"


def test_an_internet_backend_keeps_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    with XllamaClient("https://api.example.com/v1") as client:
        assert client._client.trust_env
    with XllamaClient("http://192.168.1.20:11434/v1") as client:
        assert not client._client.trust_env


def test_a_local_host_keeps_the_environment_ca(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # trust_env=False alone would drop SSL_CERT_FILE: a private CA on an
    # https LAN backend must still verify. One certificate in the file, so the
    # context shows whether the file was read (certifi has well over one).
    import ssl

    import certifi

    pem = Path(certifi.where()).read_text()
    first = pem[: pem.index("-----END CERTIFICATE-----") + len("-----END CERTIFICATE-----")]
    bundle = tmp_path / "ca.pem"
    bundle.write_text(first[first.index("-----BEGIN CERTIFICATE-----") :] + "\n")
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    local = options("https://box.lan/v1")
    assert local["trust_env"] is False and isinstance(local["verify"], ssl.SSLContext)
    assert len(local["verify"].get_ca_certs()) == 1
    assert options("https://api.example.com/v1") == {"trust_env": True}


def test_search_on_the_lan_skips_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllama_remote.harness.web import search

    seen: dict[str, object] = {}

    def fake_get(url: str, **kwargs: object) -> object:
        seen.update(kwargs)
        raise httpx.ConnectError("stop here")

    monkeypatch.setattr(search.httpx, "get", fake_get)
    with pytest.raises(search.ProviderError):
        search._get("http://searx.lan/search", params={}, headers={}, who="SearXNG")
    assert seen["trust_env"] is False

# SPDX-License-Identifier: MIT
"""LAN discovery: range checks, scan logic and /health identification (no real network)."""

from __future__ import annotations

import ipaddress
import sys
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from xllama_remote.api import discovery
from xllama_remote.api.errors import ConfigError


def test_only_small_private_ranges() -> None:
    assert str(discovery.parse_subnet("192.168.1.7/24")) == "192.168.1.0/24"
    assert discovery.parse_subnet("10.0.0.0/22").num_addresses == 1024
    for bad, match in [
        ("8.8.8.0/24", "not a private"),
        ("127.0.0.0/24", "not a private"),
        ("0.0.0.0/24", "not a private"),
        ("100.64.0.0/24", "not a private"),
        ("198.18.0.0/22", "not a private"),
        ("192.0.2.0/24", "not a private"),
        ("240.0.0.0/22", "not a private"),
        ("10.0.0.0/16", "limit"),
        ("fd00::/120", "IPv4"),
        ("nonsense", "Not a network"),
    ]:
        with pytest.raises(ConfigError, match=match):
            discovery.parse_subnet(bad)


def test_scan_probes_every_host_and_identifies_consoles() -> None:
    net = ipaddress.ip_network("10.1.2.0/29")
    probed: list[str] = []
    progress: list[int] = []

    def probe(host: str, port: int, timeout: float) -> bool:
        probed.append(host)
        return host in ("10.1.2.5", "10.1.2.2")

    def ident(host: str, port: int, timeout: float) -> discovery.Console | None:
        return discovery.Console(host, port, "xllama") if host == "10.1.2.5" else None

    found = discovery.scan(
        net, port=11434, probe=probe, ident=ident, on_progress=lambda d, t: progress.append(d)
    )  # type: ignore[arg-type]
    assert sorted(probed) == [f"10.1.2.{i}" for i in range(1, 7)]
    assert progress[-1] == 6
    assert found == [discovery.Console("10.1.2.5", 11434, "xllama")]
    assert found[0].base_url == "http://10.1.2.5:11434/v1"


@respx.mock
def test_identify_accepts_only_xllama_health() -> None:
    respx.get("http://10.0.0.1:11434/health").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "service": "xllama", "version": "1.9.0"}
        )
    )
    respx.get("http://10.0.0.2:11434/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    respx.get("http://10.0.0.3:11434/health").mock(return_value=httpx.Response(200, text="<html>"))
    respx.get("http://10.0.0.4:11434/health").mock(side_effect=httpx.ConnectError("refused"))
    assert discovery.identify("10.0.0.1", 11434, 1) == discovery.Console(
        "10.0.0.1", 11434, "xllama", "1.9.0"
    )
    assert [discovery.identify(f"10.0.0.{i}", 11434, 1) for i in (2, 3, 4)] == [None, None, None]


def test_local_subnet_must_be_a_lan_range(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSocket:
        address = ""

        def __init__(self, *a: object) -> None: ...
        def __enter__(self) -> FakeSocket:
            return self

        def __exit__(self, *a: object) -> None: ...
        def connect(self, addr: object) -> None: ...
        def getsockname(self) -> tuple[str, int]:
            return (FakeSocket.address, 0)

    monkeypatch.setattr(discovery.socket, "socket", FakeSocket)
    prefix: list[int | None] = [24]
    monkeypatch.setattr(discovery, "prefix_length", lambda _a: prefix[0])
    FakeSocket.address = "192.168.4.20"
    assert discovery.local_subnet() == (ipaddress.IPv4Network("192.168.4.0/24"), None)
    prefix[0] = 23  # the whole network when it fits the limit
    assert discovery.local_subnet() == (ipaddress.IPv4Network("192.168.4.0/23"), None)
    prefix[0] = 16  # too large: the /24 around us, said
    net, note = discovery.local_subnet()
    assert str(net) == "192.168.4.0/24" and note and "/16" in note and "--subnet" in note
    prefix[0] = None  # not Linux, or not found
    net, note = discovery.local_subnet()
    assert str(net) == "192.168.4.0/24" and note and "unknown" in note
    prefix[0] = 24
    FakeSocket.address = "100.101.102.103"  # CGNAT / Tailscale
    with pytest.raises(ConfigError, match="pass --subnet"):
        discovery.local_subnet()


def test_local_subnet_is_a_scannable_lan_range() -> None:
    try:
        net, _note = discovery.local_subnet()
    except ConfigError:
        pytest.skip("no IPv4 route here")
    assert net.num_addresses <= discovery.MAX_HOSTS
    assert any(net.subnet_of(lan) for lan in discovery.LAN_RANGES)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="SIOCGIFNETMASK is Linux")
def test_prefix_length_reads_the_loopback_netmask() -> None:
    assert discovery.prefix_length("127.0.0.1") == 8
    assert discovery.prefix_length("192.0.2.1") is None  # on no interface


def test_discover_cli_saves_a_single_console(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.api.config import load_file
    from xllama_remote.cli import app

    found = [discovery.Console("10.9.9.9", 11434, "xllama")]
    monkeypatch.setattr(discovery, "scan", lambda net, **kw: found)
    r = CliRunner().invoke(app, ["discover", "--subnet", "10.9.9.0/24", "--save"])
    assert r.exit_code == 0, r.output
    assert "http://10.9.9.9:11434/v1" in r.stdout
    assert load_file(isolated_config)["base_url"] == "http://10.9.9.9:11434/v1"

    monkeypatch.setattr(discovery, "scan", lambda net, **kw: found * 2)
    r = CliRunner().invoke(app, ["discover", "--subnet", "10.9.9.0/24", "--save"])
    assert r.exit_code != 0 and "exactly one" in r.output
    r = CliRunner().invoke(app, ["discover", "--subnet", "1.1.1.0/24"])
    assert r.exit_code == 2 and "private" in r.output

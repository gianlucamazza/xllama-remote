# SPDX-License-Identifier: MIT
"""#45: an opt-in non-loopback bind (--allow-lan) and its Host allowlist."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient  # noqa: E402

from tests.conftest import cli_output  # noqa: E402
from xllama_remote.api.errors import ConfigError  # noqa: E402
from xllama_remote.cli import app  # noqa: E402
from xllama_remote.daemon import app as app_mod  # noqa: E402
from xllama_remote.daemon import auth  # noqa: E402
from xllama_remote.daemon.server import (  # noqa: E402
    Bind,
    allowed_hosts,
    bind_address,
    host_names,
    serve,
)
from xllama_remote.daemon.state import DaemonState  # noqa: E402

PORT = 8434
TOKEN = "t" * 43


@pytest.mark.parametrize("host", ["192.168.1.10", "10.0.0.5", "fd00::5", "100.101.102.103"])
def test_a_lan_address_needs_allow_lan(host: str) -> None:
    with pytest.raises(ConfigError, match="--allow-lan"):
        bind_address(host, allow_lan=False)
    bind = bind_address(host, allow_lan=True)
    assert bind.lan and not bind.wildcard


@pytest.mark.parametrize("host", ["8.8.8.8", "2001:4860:4860::8888"])
def test_a_public_address_is_refused_even_with_allow_lan(host: str) -> None:
    with pytest.raises(ConfigError, match="private tunnel"):
        bind_address(host, allow_lan=True)


@pytest.mark.parametrize("host", ["224.0.0.1", "240.0.0.1", "pc.local", "127.0.0.2"])
def test_other_addresses_are_refused(host: str) -> None:
    with pytest.raises(ConfigError):
        bind_address(host, allow_lan=True)


def test_loopback_is_unchanged() -> None:
    assert bind_address("localhost", allow_lan=False) == Bind("127.0.0.1", False, False)
    assert bind_address("::1", allow_lan=True) == Bind("::1", False, False)


def test_every_interface_needs_names_and_answers_to_loopback_too(tmp_path: Path) -> None:
    wildcard = bind_address("0.0.0.0", allow_lan=True)
    assert wildcard.wildcard
    with pytest.raises(ConfigError, match="allowed_hosts"):
        serve("0.0.0.0", 0, allow_lan=True, token_path=tmp_path / "t", state_dir=tmp_path)
    hosts = allowed_hosts(wildcard, PORT, ("pc.local",))
    assert hosts == {f"{n}:{PORT}" for n in ("pc.local", "127.0.0.1", "localhost", "[::1]")}
    lan = allowed_hosts(bind_address("192.168.1.10", allow_lan=True), PORT, ())
    assert lan == {f"192.168.1.10:{PORT}"}  # only that address: loopback cannot reach it
    v6 = allowed_hosts(bind_address("fd00::5", allow_lan=True), PORT, ())
    assert v6 == {f"[fd00::5]:{PORT}"}


def test_allowed_host_names_are_checked_and_normalised() -> None:
    assert host_names(["PC.Local.", "fd00::1", "192.168.1.2"]) == (
        "pc.local",
        "[fd00::1]",
        "192.168.1.2",
    )
    for bad in (["pc.local:8434"], ["a b"], "pc.local", [3]):
        with pytest.raises(ConfigError):
            host_names(bad)


def test_a_lan_bind_needs_an_existing_token(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="xlr daemon token"):
        serve(
            "192.168.1.10",
            0,
            allow_lan=True,
            token_path=tmp_path / "missing",
            state_dir=tmp_path / "run",
        )
    assert not (tmp_path / "missing").exists()  # not created behind the user's back


def test_on_the_lan_the_token_is_still_required() -> None:
    bind = bind_address("192.168.1.10", allow_lan=True)
    asgi = app_mod.build(
        token=TOKEN, bind=bind.address, port=PORT, allowed_hosts=allowed_hosts(bind, PORT, ())
    )
    client = TestClient(asgi, base_url=f"http://192.168.1.10:{PORT}")
    missing = client.get("/health")
    assert missing.status_code == 401 and missing.headers["www-authenticate"] == "Bearer"
    ok = client.get("/health", headers={"authorization": f"Bearer {TOKEN}"})
    assert ok.status_code == 200 and ok.json()["bind"] == "192.168.1.10"
    other = client.get(
        "/health", headers={"authorization": f"Bearer {TOKEN}", "host": "evil.example"}
    )
    assert other.status_code == 403


def test_a_wildcard_state_file_points_local_clients_at_loopback() -> None:
    state = DaemonState(pid=1, bind="0.0.0.0", port=PORT, token_path="t", version="0")
    assert state.url == f"http://127.0.0.1:{PORT}"
    assert DaemonState(pid=1, bind="::", port=PORT, token_path="t", version="0").url == (
        f"http://[::1]:{PORT}"
    )


def test_cli_refuses_a_lan_bind_without_the_flag_or_the_token(
    runner: CliRunner, configured_env: str
) -> None:
    without = runner.invoke(app, ["daemon", "start", "--host", "192.168.1.10"])
    assert without.exit_code == 2 and "--allow-lan" in cli_output(without)
    no_token = runner.invoke(app, ["daemon", "start", "--host", "192.168.1.10", "--allow-lan"])
    assert no_token.exit_code == 2 and "xlr daemon token" in cli_output(no_token)


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_a_real_wildcard_bind_with_allowed_hosts(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg" / "xlr"
    cfg.mkdir(parents=True)
    (cfg / "config.toml").write_text('[daemon]\nallowed_hosts = ["myhost.test"]\n')
    auth.ensure(cfg / "daemon-token")
    (tmp_path / "run").mkdir(mode=0o700)
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
        "XLR_BASE_URL": "http://xbox.invalid:11434/v1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "xllama_remote", "daemon", "start"]
        + ["--host", "0.0.0.0", "--allow-lan", "--port", "0"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    state_file = tmp_path / "run" / "xlr" / "daemon.json"
    try:
        for _ in range(200):
            if state_file.exists():
                break
            time.sleep(0.05)
        state = json.loads(state_file.read_text())
        token = (cfg / "daemon-token").read_text().strip()
        auth_header = {"authorization": f"Bearer {token}"}
        url = f"http://127.0.0.1:{state['port']}/health"
        assert httpx.get(url, headers=auth_header).status_code == 200
        named = {**auth_header, "host": f"myhost.test:{state['port']}"}
        assert httpx.get(url, headers=named).status_code == 200
        foreign = {**auth_header, "host": f"evil.example:{state['port']}"}
        assert httpx.get(url, headers=foreign).status_code == 403
        assert httpx.get(url).status_code == 401
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        assert "reachable from the network" in stderr and "no TLS" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_every_interface_on_ipv6_is_a_wildcard_too() -> None:
    bind = bind_address("::", allow_lan=True)  # "::" sits in the reserved ::/8
    assert bind == Bind("::", True, True)


@pytest.mark.parametrize(
    "host",
    ["fe80::1", "fe80::1%eth0", "169.254.1.2", "2002:808:808::1", "2001:0:4136:e378::1"],
)
def test_link_local_and_tunnelled_public_addresses_are_refused(host: str) -> None:
    with pytest.raises(ConfigError):
        bind_address(host, allow_lan=True)


def test_configured_names_never_reach_a_loopback_daemon() -> None:
    loopback = bind_address("127.0.0.1", allow_lan=False)
    assert allowed_hosts(loopback, PORT, ("pc.local", "evil.example")) == app_mod.loopback_hosts(
        PORT
    )


def test_port_80_also_answers_to_the_bare_name() -> None:
    lan = bind_address("192.168.1.10", allow_lan=True)
    assert allowed_hosts(lan, 80, ()) == {"192.168.1.10:80", "192.168.1.10"}


def test_a_zone_in_allowed_hosts_is_refused() -> None:
    with pytest.raises(ConfigError, match="zone"):
        host_names(["fe80::1%eth0"])


def test_a_bad_allowed_hosts_stops_a_lan_start(
    runner: CliRunner, configured_env: str, isolated_config: Path
) -> None:
    isolated_config.write_text('[daemon]\nallowed_hosts = "not a list"\n')
    lan = runner.invoke(app, ["daemon", "start", "--host", "192.168.1.10", "--allow-lan"])
    assert lan.exit_code == 2 and "allowed_hosts" in cli_output(lan)

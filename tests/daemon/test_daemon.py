# SPDX-License-Identifier: MIT
"""Daemon skeleton (#40): token file, endpoint guard, single instance, loopback only."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from tests.conftest import cli_output
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli import app
from xllama_remote.daemon import app as app_mod
from xllama_remote.daemon import auth
from xllama_remote.daemon import state as state_mod
from xllama_remote.daemon.server import loopback_address

PORT = 8434
TOKEN = "t" * 43


def _client(**headers: str) -> TestClient:
    asgi = app_mod.build(
        token=TOKEN, bind="127.0.0.1", port=PORT, allowed_hosts=app_mod.loopback_hosts(PORT)
    )
    return TestClient(asgi, base_url=f"http://127.0.0.1:{PORT}", headers=headers)


def test_token_file_is_created_once_private_and_rotates(tmp_path: Path) -> None:
    path = tmp_path / "cfg" / "daemon-token"
    first = auth.ensure(path)
    assert auth.ensure(path) == first and len(first) >= 32
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    auth.rotate(path)
    assert auth.ensure(path) != first
    assert [p.name for p in path.parent.iterdir()] == ["daemon-token"]  # no temp left


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_a_token_others_can_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "daemon-token"
    auth.ensure(path)
    path.chmod(0o644)
    with pytest.raises(XlrError, match="chmod 600"):
        auth.ensure(path)


def test_bearer_comparison() -> None:
    assert auth.matches(TOKEN, f"Bearer {TOKEN}")
    assert auth.matches(TOKEN, f"bearer {TOKEN}")
    assert not auth.matches(TOKEN, None)
    assert not auth.matches(TOKEN, f"Basic {TOKEN}")
    assert not auth.matches(TOKEN, "Bearer " + "x" * 43)


def test_health_needs_the_token() -> None:
    ok = _client(authorization=f"Bearer {TOKEN}").get("/health")
    assert ok.status_code == 200
    assert ok.json() == {
        "service": "xlr-daemon",
        "version": ok.json()["version"],
        "bind": "127.0.0.1",
    }
    missing = _client().get("/health")
    assert missing.status_code == 401 and missing.headers["www-authenticate"] == "Bearer"
    assert _client().get(f"/health?token={TOKEN}").status_code == 401  # never from the URL


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"host": "evil.example"}, 403),  # DNS rebinding: a foreign name on 127.0.0.1
        ({"host": f"127.0.0.1:{PORT + 1}"}, 403),
        ({"origin": "http://evil.example"}, 403),  # a page on another site
        ({"origin": f"https://127.0.0.1:{PORT}"}, 403),
        ({"origin": f"http://localhost:{PORT}", "host": f"localhost:{PORT}"}, 200),
        ({"host": f"[::1]:{PORT}"}, 200),
    ],
)
def test_host_and_origin_must_name_this_daemon(headers: dict[str, str], status: int) -> None:
    client = _client(authorization=f"Bearer {TOKEN}")
    assert client.get("/health", headers=headers).status_code == status


def test_the_host_check_comes_before_the_token() -> None:
    # A foreign page learns nothing, not even whether its guess was right.
    reply = _client().get("/health", headers={"host": "evil.example"})
    assert reply.status_code == 403 and "www-authenticate" not in reply.headers


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "::", "example.com"])
def test_only_loopback_binds(host: str) -> None:
    with pytest.raises(ConfigError, match="loopback"):
        loopback_address(host)


def test_loopback_names() -> None:
    assert loopback_address("localhost") == "127.0.0.1"
    assert loopback_address("::1") == "::1"


def test_a_second_instance_is_refused(tmp_path: Path) -> None:
    first = state_mod.Instance(tmp_path)
    first.acquire()
    try:
        first.publish(
            state_mod.DaemonState(
                pid=os.getpid(), bind="127.0.0.1", port=PORT, token_path="t", version="0"
            )
        )
        with pytest.raises(XlrError, match=f"already running \\(pid {os.getpid()}"):
            state_mod.Instance(tmp_path).acquire()
        assert state_mod.read(tmp_path) is not None
    finally:
        first.release()
    assert state_mod.read(tmp_path) is None
    second = state_mod.Instance(tmp_path)
    second.acquire()  # free again
    second.release()


def test_a_state_file_of_a_dead_process_is_ignored(tmp_path: Path) -> None:
    instance = state_mod.Instance(tmp_path)
    instance.acquire()
    instance.publish(
        state_mod.DaemonState(
            pid=2**22 + 1, bind="127.0.0.1", port=PORT, token_path="t", version="0"
        )
    )
    try:
        assert state_mod.read(tmp_path) is None
    finally:
        instance.release()


def test_cli_refuses_a_lan_bind_and_reports_no_daemon(runner: CliRunner) -> None:
    lan = runner.invoke(app, ["daemon", "start", "--host", "0.0.0.0"])
    assert lan.exit_code == 2 and "loopback" in cli_output(lan)
    status = runner.invoke(app, ["daemon", "status"])
    assert status.exit_code == 1 and "No daemon running" in status.stdout
    assert "daemon" in runner.invoke(app, ["--help"]).stdout


def test_cli_token_prints_the_path_never_the_token(runner: CliRunner, tmp_path: Path) -> None:
    shown = runner.invoke(app, ["daemon", "token"])
    assert shown.exit_code == 0
    path = tmp_path / "daemon-token"
    assert shown.stdout.strip() == str(path)
    assert path.read_text().strip() not in cli_output(shown)
    before = path.read_text()
    assert runner.invoke(app, ["daemon", "token", "--rotate"]).exit_code == 0
    assert path.read_text() != before

# SPDX-License-Identifier: MIT
"""Daemon skeleton (#40): token file, endpoint guard, single instance, loopback only."""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import platformdirs.unix
import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient
from typer.testing import CliRunner

from tests.conftest import cli_output
from tests.support.token import token_file, write_token
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli import app
from xllama_remote.daemon import app as app_mod
from xllama_remote.daemon import auth
from xllama_remote.daemon import state as state_mod
from xllama_remote.daemon.server import loopback_address

PORT = 8434
TOKEN = "t" * 43
# The real lookup: tests/conftest.py points default_dir at tmp_path for every test.
REAL_DEFAULT_DIR = state_mod.default_dir


def _client(**headers: str) -> TestClient:
    asgi = app_mod.build(
        token=token_file(TOKEN),
        bind="127.0.0.1",
        port=PORT,
        allowed_hosts=app_mod.loopback_hosts(PORT),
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


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "192.168.1.5", "::", "example.com", "127.0.0.2", "::ffff:127.0.0.1"]
)
def test_only_loopback_binds(host: str) -> None:
    with pytest.raises(ConfigError, match=r"loopback|IP address|IPv4 address"):
        loopback_address(host)


def test_loopback_names() -> None:
    assert loopback_address("localhost") == "127.0.0.1"
    assert loopback_address("::1") == "::1"
    assert loopback_address("0:0:0:0:0:0:0:1") == "::1"  # canonical, as the allowlist has it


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


def test_a_state_file_nobody_holds_is_stale_even_with_a_live_pid(tmp_path: Path) -> None:
    # A killed daemon leaves the file; its pid may belong to another process now.
    state = {"pid": os.getpid(), "bind": "127.0.0.1", "port": PORT, "token_path": "t"}
    (tmp_path / "daemon.json").write_text(json.dumps({**state, "version": "0"}))
    assert state_mod.read(tmp_path) is None
    assert not (tmp_path / "daemon.json").exists()


@pytest.mark.parametrize(
    "raw", [{"pid": 0}, {"pid": -1}, {"pid": "1"}, {"port": 0}, {"bind": 1}, [], "x"]
)
def test_a_malformed_state_file_is_not_a_daemon(tmp_path: Path, raw: object) -> None:
    base = {
        "pid": os.getpid(),
        "bind": "127.0.0.1",
        "port": PORT,
        "token_path": "t",
        "version": "0",
    }
    instance = state_mod.Instance(tmp_path)
    instance.acquire()
    try:
        data = {**base, **raw} if isinstance(raw, dict) else raw
        (tmp_path / "daemon.json").write_text(json.dumps(data))
        assert state_mod.read(tmp_path) is None
    finally:
        instance.release()


def test_a_newer_state_file_is_still_read(tmp_path: Path) -> None:
    instance = state_mod.Instance(tmp_path)
    instance.acquire()
    try:
        data = {"pid": os.getpid(), "bind": "::1", "port": PORT, "token_path": "t", "version": "9"}
        (tmp_path / "daemon.json").write_text(json.dumps({**data, "future": True}))
        found = state_mod.read(tmp_path)
        assert found is not None and found.url == f"http://[::1]:{PORT}"
    finally:
        instance.release()


@pytest.fixture
def unusable_runtime_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No /run/user/<uid> and a temporary fallback that is not a directory: the
    case where platformdirs raises PermissionError (containers, su shells)."""
    monkeypatch.setattr(state_mod, "default_dir", REAL_DEFAULT_DIR)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(platformdirs.unix, "runtime_base_problem", lambda *a, **k: "is missing")
    temp = tmp_path / "tmp"
    temp.mkdir()
    (temp / f"runtime-{os.geteuid()}").write_text("")  # a file where the directory goes
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.setattr(tempfile, "tempdir", str(temp))


linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the XDG runtime directory lookup"
)


@linux_only
@pytest.mark.usefixtures("unusable_runtime_dir")
def test_an_unusable_runtime_dir_is_an_xlr_error_naming_xdg_runtime_dir() -> None:
    with pytest.raises(XlrError, match="Set XDG_RUNTIME_DIR") as caught:
        state_mod.default_dir()
    assert isinstance(caught.value.__cause__, PermissionError)
    assert state_mod.read() is None  # no daemon can run from here: commands run in-process


@linux_only
@pytest.mark.usefixtures("unusable_runtime_dir", "configured_env")
def test_daemon_start_explains_an_unusable_runtime_dir(runner: CliRunner) -> None:
    result = runner.invoke(app, ["daemon", "start", "--port", "0"])
    out = cli_output(result)
    assert result.exit_code != 0 and isinstance(result.exception, SystemExit)
    assert "XDG_RUNTIME_DIR" in out and "Traceback" not in out
    status = runner.invoke(app, ["daemon", "status"])
    assert status.exit_code == 1 and "No daemon running" in status.stdout


@linux_only
def test_a_usable_runtime_dir_is_used_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "xdg-run"
    run.mkdir(mode=0o700)
    monkeypatch.setattr(state_mod, "default_dir", REAL_DEFAULT_DIR)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(run))
    assert state_mod.default_dir() == run / "xlr"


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


def _call(
    asgi: object, scope: dict[str, object], first: dict[str, object]
) -> list[dict[str, object]]:
    import asyncio

    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return first

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    asyncio.run(asgi(scope, receive, send))
    return sent


def _asgi() -> object:
    return app_mod.build(
        token=token_file(TOKEN),
        bind="127.0.0.1",
        port=PORT,
        allowed_hosts=app_mod.loopback_hosts(PORT),
    )


@pytest.mark.parametrize(
    ("extra", "status"),
    [
        ([("host", "evil:1")], 400),  # a second Host after ours
        ([("authorization", "Bearer x")], 400),
        ([("origin", "null")], 403),
        ([], 200),
    ],
)
def test_ambiguous_or_opaque_headers_are_refused(extra: list[tuple[str, str]], status: int) -> None:
    headers = [("host", f"127.0.0.1:{PORT}"), ("authorization", f"Bearer {TOKEN}"), *extra]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/health",
        "raw_path": b"/health",
        "root_path": "",
        "query_string": b"",
        "headers": [(k.encode(), v.encode()) for k, v in headers],
        "http_version": "1.1",
        "scheme": "http",
        "server": ("127.0.0.1", PORT),
        "client": ("127.0.0.1", 1),
    }
    sent = _call(_asgi(), scope, {"type": "http.request", "body": b"", "more_body": False})
    assert sent[0]["status"] == status


def test_a_request_without_host_is_refused() -> None:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/health",
        "raw_path": b"/health",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {TOKEN}".encode())],
        "http_version": "1.0",
        "scheme": "http",
        "server": ("127.0.0.1", PORT),
        "client": ("127.0.0.1", 1),
    }
    sent = _call(_asgi(), scope, {"type": "http.request", "body": b"", "more_body": False})
    assert sent[0]["status"] == 403


def test_websockets_are_checked_too() -> None:
    scope = {"type": "websocket", "path": "/", "headers": [(b"host", b"evil.example")]}
    sent = _call(_asgi(), scope, {"type": "websocket.connect"})
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_a_websocket_that_passes_the_checks_is_closed_too() -> None:
    """SECURITY.md: the daemon offers no WebSocket interface at all."""
    headers = [
        (b"host", f"127.0.0.1:{PORT}".encode()),
        (b"authorization", f"Bearer {TOKEN}".encode()),
    ]
    for path in ("/", "/v1/sessions"):
        scope = {"type": "websocket", "path": path, "headers": headers}
        sent = _call(_asgi(), scope, {"type": "websocket.connect"})
        assert [m["type"] for m in sent] == ["websocket.close"]  # never accepted


def test_two_first_starts_agree_on_one_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "daemon-token"
    real_read = auth._read
    calls = 0

    def racing_read(p: Path) -> tuple[str, auth.FileKey]:
        nonlocal calls
        calls += 1
        if calls == 1:  # the other process creates the file right after our miss
            other = auth._temp_with(p, "o" * 43)
            os.link(other, p)
            other.unlink()
            raise FileNotFoundError(p)
        return real_read(p)

    monkeypatch.setattr(auth, "_read", racing_read)
    assert auth.ensure(path) == "o" * 43
    assert path.read_text().strip() == "o" * 43
    assert [p.name for p in tmp_path.iterdir()] == ["daemon-token"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file types")
def test_a_token_path_that_is_not_a_regular_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "daemon-token"
    os.mkfifo(path, 0o600)
    with pytest.raises(XlrError, match="not a regular file"):
        auth.ensure(path)
    path.unlink()
    target = tmp_path / "elsewhere"
    auth.ensure(target)
    path.symlink_to(target)
    with pytest.raises(XlrError, match="Cannot read"):
        auth.ensure(path)  # O_NOFOLLOW


@pytest.mark.skipif(
    os.name != "posix" or getattr(os, "getuid", lambda: 0)() == 0,
    reason="needs a non-root POSIX user",
)
def test_an_unwritable_config_dir_is_an_error_not_a_traceback(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    try:
        with pytest.raises(XlrError, match="Cannot create the daemon token"):
            auth.ensure(locked / "cfg" / "daemon-token")
    finally:
        locked.chmod(0o700)


def test_without_the_extra_start_says_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllama_remote.daemon import server

    monkeypatch.setitem(sys.modules, "uvicorn", None)
    with pytest.raises(ConfigError, match=r"xllama-remote\[daemon\]"):
        server.serve("127.0.0.1", 0)


@pytest.mark.skipif(os.name != "posix", reason="signals")
@pytest.mark.parametrize("sig", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_real_daemon_serves_and_cleans_up_on_every_stop_signal(tmp_path: Path, sig: str) -> None:
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
        "XLR_BASE_URL": "http://xbox.invalid:11434/v1",  # never contacted: no turn runs
    }
    (tmp_path / "run").mkdir(mode=0o700)
    proc = subprocess.Popen(
        [sys.executable, "-m", "xllama_remote", "daemon", "start", "--port", "0"],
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
        token = (tmp_path / "cfg" / "xlr" / "daemon-token").read_text().strip()
        url = f"http://127.0.0.1:{state['port']}/health"
        # Right after the state file appears: the socket already listens.
        assert httpx.get(url, headers={"authorization": f"Bearer {token}"}).status_code == 200
        assert httpx.get(url).status_code == 401
        proc.send_signal(getattr(signal, sig))
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert not state_file.exists()


@pytest.mark.skipif(os.name != "posix", reason="signals")
def test_a_rotation_takes_effect_in_a_running_daemon_without_a_restart(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
        "XLR_BASE_URL": "http://xbox.invalid:11434/v1",  # never contacted: no turn runs
    }
    (tmp_path / "run").mkdir(mode=0o700)
    proc = subprocess.Popen(
        [sys.executable, "-m", "xllama_remote", "daemon", "start", "--port", "0"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    state_file = tmp_path / "run" / "xlr" / "daemon.json"
    token_path = tmp_path / "cfg" / "xlr" / "daemon-token"
    try:
        for _ in range(200):
            if state_file.exists():
                break
            time.sleep(0.05)
        url = f"http://127.0.0.1:{json.loads(state_file.read_text())['port']}/health"
        old = token_path.read_text().strip()
        assert httpx.get(url, headers={"authorization": f"Bearer {old}"}).status_code == 200
        rotated = subprocess.run(
            [sys.executable, "-m", "xllama_remote", "daemon", "token", "--rotate"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        new = token_path.read_text().strip()
        assert new != old
        assert httpx.get(url, headers={"authorization": f"Bearer {old}"}).status_code == 401
        assert httpx.get(url, headers={"authorization": f"Bearer {new}"}).status_code == 200
        assert proc.poll() is None  # the same process: no restart
        assert rotated.stdout.strip() == str(token_path)
        assert "next request" in rotated.stderr
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    for shown in (rotated.stdout, rotated.stderr, out, err):
        assert old not in shown and new not in shown


def test_the_app_follows_the_token_file(tmp_path: Path) -> None:
    path = tmp_path / "daemon-token"
    client = TestClient(
        app_mod.build(
            token=token_file("a" * 43, path),
            bind="127.0.0.1",
            port=PORT,
            allowed_hosts=app_mod.loopback_hosts(PORT),
        ),
        base_url=f"http://127.0.0.1:{PORT}",
    )

    def status(token: str) -> int:
        return client.get("/health", headers={"authorization": f"Bearer {token}"}).status_code

    assert status("a" * 43) == 200
    auth.rotate(path)
    rotated = auth.read(path)
    assert status("a" * 43) == 401 and status(rotated) == 200
    with path.open("w") as fh:  # an edit in place: the same file, another length
        fh.write("b" * 50 + "\n")
    assert status(rotated) == 401 and status("b" * 50) == 200


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_an_unusable_token_file_accepts_no_token_until_fixed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "daemon-token"
    token = token_file("a" * 43, path)
    assert token.current() == "a" * 43
    path.chmod(0o644)  # readable by others: no longer a secret
    with caplog.at_level("WARNING", logger="xllama_remote.daemon.auth"):
        assert token.current() is None
        assert token.current() is None  # logged once, not on every request
    path.unlink()
    with caplog.at_level("WARNING", logger="xllama_remote.daemon.auth"):
        assert token.current() is None
    assert len(caplog.records) == 2
    assert "open to other users" in caplog.records[0].getMessage()
    assert all("a" * 43 not in r.getMessage() for r in caplog.records)
    assert not auth.matches(token.current(), f"Bearer {'a' * 43}")
    write_token(path, "c" * 43)
    assert token.current() == "c" * 43


def test_a_long_token_path_is_printed_on_one_line(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deep = tmp_path.joinpath(*["a-rather-long-folder-name"] * 5) / "daemon-token"
    deep.parent.mkdir(parents=True)
    monkeypatch.setattr("xllama_remote.daemon.auth.default_path", lambda: deep)
    shown = runner.invoke(app, ["daemon", "token"])
    assert shown.exit_code == 0 and shown.stdout == f"{deep}\n"

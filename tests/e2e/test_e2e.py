# SPDX-License-Identifier: MIT
"""End to end without a console: real ``xlr`` processes and a real daemon
against the fake xllama (``tests/fakes/xllama.py``).

These are the live checks of the daemon series (#39–#47), automated: every
piece talks over real sockets, as on a PC with a console on the LAN. The
processes get an environment of their own (no proxies, no real config or
cache, the default busy retry), so the developer's machine cannot change
the result.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.fakes.xllama import FakeXllama
from tests.support import processes
from tests.support.wait import until

pytest.importorskip("starlette", reason="the [daemon] extra")

KEEPALIVE_S = 0.5  # the console's is 5 s; short here, same behaviour
# On Windows, USERPROFILE is the home folder, and SYSTEMROOT, TEMP and TMP are
# what Python itself needs (sockets, temporary files). COVERAGE_PROCESS_CONFIG
# is set by coverage's subprocess patch (pyproject) so a coverage run measures
# these processes too; absent otherwise.
PASSED = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "USERPROFILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "COVERAGE_PROCESS_CONFIG",
)


class Env:
    """XDG dirs of their own, the fake console, and a way to run ``xlr``."""

    def __init__(self, root: Path, fake: FakeXllama) -> None:
        self.root, self.fake = root, fake
        self.work = root / "work"
        self.work.mkdir()
        self.vars = {name: os.environ[name] for name in PASSED if name in os.environ}
        self.vars.update(processes.dirs(root))
        self.vars.update(
            XLR_BASE_URL=fake.url,
            XLR_OFFLINE="1",
            XLR_WAIT="15",  # the busy retry on, as by default (30 s)
            NO_PROXY="127.0.0.1,localhost",
            NO_COLOR="1",
            LANG="C.UTF-8",
            TZ="UTC",
        )

    def xlr(
        self, *args: str, stdin: str = "", timeout: float = 60
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "xllama_remote", *args],
            input=stdin,
            capture_output=True,
            encoding="utf-8",  # what xlr writes on every OS (output.utf8_streams)
            env=self.vars,
            cwd=self.work,
            timeout=timeout,
            check=False,
        )

    def daemon_files(self) -> tuple[Path, Path]:
        """The daemon's state file and token, where these processes keep them."""
        return processes.daemon_files(self.vars)


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    with FakeXllama(keepalive_s=KEEPALIVE_S) as fake:
        yield Env(tmp_path, fake)


class Daemon:
    def __init__(self, env: Env) -> None:
        self.env = env
        self.log = env.root / "daemon.log"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "xllama_remote", "daemon", "start", "--port", "0"],
            env=env.vars,
            cwd=env.work,
            stdout=subprocess.DEVNULL,
            stderr=self.log.open("w"),
            **processes.NEW_GROUP,
        )
        try:
            state, token_file = env.daemon_files()
            deadline = time.monotonic() + 30
            while not state.exists():
                if self.proc.poll() is not None:
                    raise RuntimeError("the daemon exited: " + self.log.read_text())
                if time.monotonic() > deadline:
                    raise TimeoutError("the daemon did not start: " + self.log.read_text())
                time.sleep(0.05)
            self.state = json.loads(state.read_text())
            token = token_file.read_text().strip()
        except BaseException:
            self.kill()
            raise
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{self.state['port']}",
            headers={"authorization": f"Bearer {token}", "x-xlr-client": "e2e"},
            timeout=httpx.Timeout(30),  # a stream silent for 30 s is a failure
            trust_env=False,
        )

    def events(
        self, sid: str, on: Callable[[dict[str, Any]], None] | None = None
    ) -> list[dict[str, Any]]:
        out = []
        with self.http.stream("GET", f"/v1/sessions/{sid}/events") as reply:
            for line in reply.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    out.append(event)
                    if on is not None:
                        on(event)
        return out

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)

    def stop(self) -> int:
        if hasattr(self, "http"):
            self.http.close()
        if self.proc.poll() is None:
            processes.stop(self.proc)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.kill()
        return self.proc.returncode


@pytest.fixture
def daemon(env: Env) -> Iterator[Daemon]:
    assert env.xlr("trust", str(env.work)).returncode == 0
    running = Daemon(env)
    try:
        yield running
    finally:
        running.stop()


def test_in_process_chat_and_tools_without_a_daemon(env: Env) -> None:
    chat = env.xlr("run", "-t", "none", "ciao console")
    assert chat.returncode == 0, chat.stderr
    assert "ok: ciao console" in chat.stdout
    (env.work / "notes.txt").write_text("il numero è 42\n", encoding="utf-8")
    tools = env.xlr("run", "--trust", "[read notes.txt]")
    assert tools.returncode == 0, tools.stderr
    assert "done:" in tools.stdout and "42" in tools.stdout


def test_run_json_reports_the_length_stop_per_step_without_a_daemon(env: Env) -> None:
    result = env.xlr("run", "--trust", "-t", "read", "-o", "json", "[length]")
    out = json.loads(result.stdout)
    assert out["finish_reason"] == "length" and out["stopped"] == "truncated"
    assert result.returncode == 1  # cut off is not an answer
    assert out["trace"][-1]["finish_reason"] == "length" and out["trace"][-1]["empty"] is True
    assert out["warnings"]  # dropped before: -o json printed no events


def test_stream_json_result_lists_the_warnings_it_streamed(env: Env) -> None:
    result = env.xlr("run", "--trust", "-t", "read", "-o", "stream-json", "[length]")
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    streamed = [line["message"] for line in lines if line.get("type") == "warning"]
    [end] = [line for line in lines if line.get("type") == "result"]
    assert streamed and end["warnings"] == streamed
    assert end["trace"][-1]["finish_reason"] == "length"


def test_run_json_through_the_daemon_keeps_the_trace(env: Env, daemon: Daemon) -> None:
    result = env.xlr("run", "-t", "read", "-o", "json", "[length]")
    out = json.loads(result.stdout)
    assert out["finish_reason"] == "length"
    assert [s["finish_reason"] for s in out["trace"]] == ["length"]
    assert out["stopped"] == "truncated" and result.returncode == 1


def test_xlr_run_goes_through_the_daemon_and_cleans_up(env: Env, daemon: Daemon) -> None:
    (env.work / "notes.txt").write_text("il numero è 42\n", encoding="utf-8")
    result = env.xlr("run", "-t", "read", "-o", "json", "[read notes.txt]")
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert "42" in out["final"] and out["session"] is None
    assert daemon.http.get("/v1/sessions").json()["sessions"] == []  # temporary, deleted


def test_without_a_terminal_a_write_is_denied_with_that_reason(env: Env, daemon: Daemon) -> None:
    result = env.xlr("run", "-t", "edit", "-o", "json", "[write x.txt]")
    assert result.returncode == 0, result.stderr
    tool = next(m for m in json.loads(result.stdout)["messages"] if m["role"] == "tool")
    assert "no interactive terminal" in tool["content"]
    assert not (env.work / "x.txt").exists()


def test_the_repl_attaches_and_saves_through_the_daemon(env: Env, daemon: Daemon) -> None:
    result = env.xlr("--plain-repl", "-t", "none", stdin="ciao repl\n/status\n/exit\n")
    assert result.returncode == 0, result.stderr
    assert "attached to the local daemon" in result.stderr
    assert "ok: ciao repl" in result.stdout
    [info] = daemon.http.get("/v1/sessions").json()["sessions"]
    assert info["messages"] == 3
    assert info["id"] in env.xlr("sessions", "ls").stdout
    # Closed when the REPL ended, so --no-daemon may use it again.
    again = env.xlr("sessions", "resume", info["id"], "--no-daemon", "-t", "none", "--plain-repl")
    assert again.returncode == 0, again.stderr


def test_an_approval_over_the_api_runs_the_tool(env: Env, daemon: Daemon) -> None:
    sid = daemon.http.post("/v1/sessions", json={"tools": "edit", "cwd": str(env.work)}).json()[
        "id"
    ]
    daemon.http.post(f"/v1/sessions/{sid}/messages", json={"content": "[write y.txt]"})

    def answer(event: dict[str, Any]) -> None:
        if event["type"] == "approval":
            daemon.http.post(
                f"/v1/sessions/{sid}/approvals/{event['approval']}", json={"allow": True}
            )

    kinds = [e["type"] for e in daemon.events(sid, answer)]
    assert kinds[-1] == "done" and "tool_result" in kinds
    assert (env.work / "y.txt").read_text() == "hi"


def test_one_console_request_at_a_time_and_cancel_frees_the_console(
    env: Env, daemon: Daemon
) -> None:
    one = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    two = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    daemon.http.post(f"/v1/sessions/{one}/messages", json={"content": "[slow] lungo"})
    seen: list[dict[str, Any]] = []
    texted = threading.Event()

    def collect(event: dict[str, Any]) -> None:
        seen.append(event)
        if event["type"] == "text":
            texted.set()

    reader = threading.Thread(target=daemon.events, args=(one, collect))
    reader.start()
    assert texted.wait(15), seen  # the console is now in the middle of a reply
    queued = daemon.http.post(f"/v1/sessions/{two}/messages", json={"content": "x"})
    assert queued.status_code == 202  # it waits for the console instead of a 503
    waiting: list[dict[str, Any]] = []
    second = threading.Thread(target=daemon.events, args=(two, waiting.append))
    second.start()
    assert until(lambda: {"type": "queue", "ahead": 1} in waiting, 15), waiting
    start = time.monotonic()
    assert daemon.http.post(f"/v1/sessions/{one}/cancel").status_code == 202
    reader.join(15)
    # Cancel lands at the next line from the console: within a keepalive.
    assert seen[-1]["type"] == "cancelled"
    assert time.monotonic() - start < KEEPALIVE_S * 4
    # The daemon's gate is free at once and the queued turn goes; the console
    # notices the client left at its next write, so the queued turn may meet
    # its 503 and retries it.
    second.join(30)
    assert not second.is_alive()
    queue = [e for e in waiting if e["type"] == "queue"]
    assert queue == [{"type": "queue", "ahead": 1}, {"type": "queue", "ahead": 0}]
    assert waiting[-1]["final"] == "ok: x"
    assert env.fake.peak == 1 and env.fake.disconnects == 1


def test_reasoning_length_and_prefix_reuse_reach_the_client(env: Env, daemon: Daemon) -> None:
    sid = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    daemon.http.post(f"/v1/sessions/{sid}/messages", json={"content": "[think] ciao"})
    events = daemon.events(sid)
    assert any(e["type"] == "reasoning" for e in events)
    first = events[-1]
    assert first["final"] == "ok: ciao" and first["usage"]["reasoning_tokens"] > 0
    daemon.http.post(f"/v1/sessions/{sid}/messages", json={"content": "[length]"})
    second = daemon.events(sid)[-1]
    assert second["final"] == "" and second["finish_reason"] == "length"
    assert second["stopped"] == "truncated"
    # Append-only history: the whole first request, and its reply, are reused.
    assert second["usage"]["cached_tokens"] >= first["usage"]["prompt_tokens"]


def test_the_web_page_is_served_and_the_daemon_stops_cleanly(env: Env, daemon: Daemon) -> None:
    page = httpx.get(f"http://127.0.0.1:{daemon.state['port']}/", trust_env=False)
    assert page.status_code == 200 and "app.js" in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert daemon.stop() == 0
    assert not env.daemon_files()[0].exists()


def _settings(attrs: list[Any]) -> list[Any]:
    """The terminal's settings without PENDIN, which is the kernel's state, not
    a setting: macOS (BSD) sets it whenever ICANON is turned back on, so that
    input typed meanwhile is reprocessed, and clears it on the next read."""
    import termios

    lflag = attrs[3] & ~termios.PENDIN
    return [*attrs[:3], lflag, *attrs[4:]]


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="needs a pseudo-terminal (POSIX)")
@pytest.mark.parametrize("terminate", [False, True], ids=["exit", "sigterm"])
def test_fullscreen_restores_the_terminal(env: Env, terminate: bool) -> None:
    import pty
    import select
    import termios

    master, slave = pty.openpty()
    proc = None
    try:
        termios.tcsetwinsize(slave, (24, 80))
        original = termios.tcgetattr(slave)
        proc = subprocess.Popen(
            [sys.executable, "-m", "xllama_remote", "--no-daemon", "-t", "none"],
            env={**env.vars, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"},
            cwd=env.work,
            stdin=slave,
            stdout=slave,
            stderr=slave,
        )
        output = bytearray()
        deadline = time.monotonic() + 20
        while b"fake-chat" not in output:
            remaining = deadline - time.monotonic()
            assert remaining > 0, output.decode(errors="replace")
            if select.select([master], [], [], min(remaining, 0.5))[0]:
                output.extend(os.read(master, 65536))
            else:
                assert proc.poll() is None, output.decode(errors="replace")
        assert b"\x1b[?1049h" in output
        if terminate:
            proc.terminate()
        else:
            os.write(master, b"/exit\r")
        assert proc.wait(15) == (128 + signal.SIGTERM if terminate else 0)
        while select.select([master], [], [], 0)[0]:
            output.extend(os.read(master, 65536))
        assert b"\x1b[?1049l" in output
        assert _settings(termios.tcgetattr(slave)) == _settings(original)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)
        os.close(slave)


def test_saved_session_moves_between_cli_and_daemon(env: Env) -> None:
    workspace = env.work / "project"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("session-workspace-873")
    assert env.xlr("trust", str(workspace)).returncode == 0
    assert env.xlr("config", "tools", "auto").returncode == 0
    created = env.xlr(
        "--no-daemon", "--cwd", str(workspace), stdin="/tools read\n/lang it\n/thinking on\n/exit\n"
    )
    assert created.returncode == 0, created.stderr
    [info] = json.loads(env.xlr("sessions", "ls", "--json").stdout)
    sid = info["id"]
    daemon = Daemon(env)
    try:
        attached = env.xlr(
            "attach",
            sid,
            "--plain-repl",
            stdin="/status\n[read notes.txt]\n/lang auto\n/tools none\n/exit\n",
        )
        assert attached.returncode == 0, attached.stderr
        assert (
            str(workspace) in attached.stdout
            and "Tools: read · Language: Italian" in attached.stdout
        )
        assert "Show thinking: on" in attached.stdout and "session-workspace-873" in attached.stdout
        again = env.xlr("attach", sid, "--plain-repl", stdin="/status\n/exit\n")
        assert again.returncode == 0, again.stderr
        assert "Tools: none · Language: auto" in again.stdout
    finally:
        daemon.stop()
    resumed = env.xlr("run", "--cid", sid, "--lang", "de", "hello")
    assert resumed.returncode == 0, resumed.stderr
    saved = json.loads(env.xlr("sessions", "show", sid, "--json").stdout)
    assert (saved["tools"], saved["cwd"], saved["language"], saved["show_thinking"]) == (
        "none",
        str(workspace),
        "de",
        True,
    )

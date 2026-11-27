# SPDX-License-Identifier: MIT
"""End to end without a console: real ``xlr`` processes and a real daemon
against the fake xllama (``tests/fakes/xllama.py``).

These are the live checks of the daemon series (#39–#47), automated: every
piece talks over real sockets, as on a PC with a console on the LAN.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.fakes.xllama import FakeXllama

pytest.importorskip("starlette", reason="the [daemon] extra")
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX processes and signals")


class Env:
    """XDG dirs of their own, the fake console, and a way to run ``xlr``."""

    def __init__(self, root: Path, fake: FakeXllama) -> None:
        self.root, self.fake = root, fake
        self.work = root / "work"
        self.work.mkdir()
        (root / "run").mkdir(mode=0o700)
        self.vars = {
            **os.environ,
            "XDG_CONFIG_HOME": str(root / "cfg"),
            "XDG_RUNTIME_DIR": str(root / "run"),
            "XDG_DATA_HOME": str(root / "data"),
            "XLR_BASE_URL": fake.url,
            "XLR_OFFLINE": "1",
            "NO_COLOR": "1",
        }
        for name in ("XLR_TRUST", "XLR_PROFILE", "XLR_MODEL", "XLR_BACKEND"):
            self.vars.pop(name, None)

    def xlr(
        self, *args: str, stdin: str = "", timeout: float = 60
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "xllama_remote", *args],
            input=stdin,
            capture_output=True,
            text=True,
            env=self.vars,
            timeout=timeout,
            check=False,
        )


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    with FakeXllama() as fake:
        yield Env(tmp_path, fake)


class Daemon:
    def __init__(self, env: Env) -> None:
        self.env = env
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "xllama_remote", "daemon", "start", "--port", "0"],
            env=env.vars,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        state = env.root / "run" / "xlr" / "daemon.json"
        for _ in range(300):
            if state.exists():
                break
            time.sleep(0.05)
        self.state = json.loads(state.read_text())
        token = (env.root / "cfg" / "xlr" / "daemon-token").read_text().strip()
        self.http = httpx.Client(
            base_url=f"http://127.0.0.1:{self.state['port']}",
            headers={"authorization": f"Bearer {token}", "x-xlr-client": "e2e"},
            timeout=httpx.Timeout(30, read=None),
            trust_env=False,
        )

    def events(self, sid: str, on: Any = None) -> list[dict[str, Any]]:
        out = []
        with self.http.stream("GET", f"/v1/sessions/{sid}/events") as reply:
            for line in reply.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    out.append(event)
                    if on is not None:
                        on(event)
        return out

    def stop(self) -> str:
        self.http.close()
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(timeout=30)
        return self.proc.stderr.read() if self.proc.stderr else ""


@pytest.fixture
def daemon(env: Env) -> Iterator[Daemon]:
    assert env.xlr("trust", str(env.work)).returncode == 0
    running = Daemon(env)
    try:
        yield running
    finally:
        if running.proc.poll() is None:
            running.stop()


def test_in_process_chat_and_tools_without_a_daemon(env: Env) -> None:
    chat = env.xlr("run", "-t", "none", "ciao console")
    assert chat.returncode == 0, chat.stderr
    assert "ok: ciao console" in chat.stdout
    (env.work / "notes.txt").write_text("il numero è 42\n")
    tools = env.xlr("run", "--trust", "--cwd", str(env.work), "[read notes.txt]")
    assert tools.returncode == 0, tools.stderr
    assert "done:" in tools.stdout and "42" in tools.stdout


def test_xlr_run_goes_through_the_daemon_and_cleans_up(env: Env, daemon: Daemon) -> None:
    (env.work / "notes.txt").write_text("il numero è 42\n")
    result = env.xlr("run", "-t", "read", "--cwd", str(env.work), "-o", "json", "[read notes.txt]")
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert "42" in out["final"] and out["session"] is None
    assert daemon.http.get("/v1/sessions").json()["sessions"] == []  # temporary, deleted


def test_without_a_terminal_a_write_is_denied_with_that_reason(env: Env, daemon: Daemon) -> None:
    result = env.xlr("run", "-t", "edit", "--cwd", str(env.work), "-o", "json", "[write x.txt]")
    assert result.returncode == 0, result.stderr
    tool = [m for m in json.loads(result.stdout)["messages"] if m["role"] == "tool"][0]
    assert "no interactive terminal" in tool["content"]
    assert not (env.work / "x.txt").exists()


def test_the_repl_attaches_and_saves_through_the_daemon(env: Env, daemon: Daemon) -> None:
    result = env.xlr("--plain-repl", "-t", "none", stdin="ciao repl\n/status\n/exit\n")
    assert result.returncode == 0, result.stderr
    assert "attached to the local daemon" in result.stderr
    assert "ok: ciao repl" in result.stdout
    [info] = daemon.http.get("/v1/sessions").json()["sessions"]
    assert info["messages"] == 3
    listed = env.xlr("sessions", "ls")
    assert info["id"] in listed.stdout
    refused = env.xlr("sessions", "resume", info["id"], "--no-daemon", "-t", "none", "--plain-repl")
    assert refused.returncode == 0  # closed when the REPL ended: free for --no-daemon again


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


def test_the_console_sees_one_request_at_a_time_and_cancel_frees_it(
    env: Env, daemon: Daemon
) -> None:
    one = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    two = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    daemon.http.post(f"/v1/sessions/{one}/messages", json={"content": "[slow] lungo"})
    seen: list[dict[str, Any]] = []
    reader = threading.Thread(target=lambda: seen.extend(daemon.events(one)))
    reader.start()
    for _ in range(200):
        if any(e["type"] == "text" for e in seen):
            break
        time.sleep(0.05)
    busy = daemon.http.post(f"/v1/sessions/{two}/messages", json={"content": "x"})
    assert busy.status_code == 503 and busy.json()["error"]["busy_session"] == one
    start = time.monotonic()
    assert daemon.http.post(f"/v1/sessions/{one}/cancel").status_code == 202
    reader.join(15)
    assert seen[-1]["type"] == "cancelled" and time.monotonic() - start < 5
    assert env.fake.peak == 1
    for _ in range(100):  # the console sees the client leave and frees its slot
        if env.fake.disconnects:
            break
        time.sleep(0.05)
    assert env.fake.disconnects == 1
    ok = daemon.http.post(f"/v1/sessions/{two}/messages", json={"content": "dopo"})
    assert ok.status_code == 202
    assert daemon.events(two)[-1]["final"] == "ok: dopo"


def test_reasoning_and_an_empty_length_reply_reach_the_client(env: Env, daemon: Daemon) -> None:
    sid = daemon.http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    daemon.http.post(f"/v1/sessions/{sid}/messages", json={"content": "[think] ciao"})
    events = daemon.events(sid)
    assert any(e["type"] == "reasoning" for e in events)
    done = events[-1]
    assert done["final"] == "ok: ciao" and done["usage"]["reasoning_tokens"] > 0
    daemon.http.post(f"/v1/sessions/{sid}/messages", json={"content": "[length]"})
    done = daemon.events(sid)[-1]
    assert done["final"] == "" and done["finish_reason"] == "length"
    assert done["usage"]["cached_tokens"] > 0  # the second turn reuses the prefix


def test_the_web_page_is_served_and_the_daemon_stops_cleanly(env: Env, daemon: Daemon) -> None:
    page = httpx.get(f"http://127.0.0.1:{daemon.state['port']}/", trust_env=False)
    assert page.status_code == 200 and "app.js" in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    daemon.stop()
    assert daemon.proc.returncode == 0
    assert not (env.root / "run" / "xlr" / "daemon.json").exists()

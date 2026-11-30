# SPDX-License-Identifier: MIT
"""Commands of tools and hooks leave no process behind, and stop on a cancel."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from xllama_remote.harness import hooks, procs
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import ToolContext, ToolError, builtin, get_tools

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child of the shell may linger as a zombie until init reaps it.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ", 1)[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False  # reaped between the two checks: reading /proc then gives ESRCH


def _gone(pid: int, within: float = 3.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _pid(path: Path) -> int:
    end = time.monotonic() + 3
    while time.monotonic() < end:
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        time.sleep(0.02)
    raise AssertionError("no pid written")


def _shell(tmp_path: Path, cancel: CancelToken | None = None) -> tuple[object, ToolContext]:
    tool = {t.name: t for t in get_tools("all")}["run_shell"]
    perms = Permissions(cwd=tmp_path, sandbox="off")
    return tool, ToolContext(tmp_path, perms, cancel=cancel)


def test_a_timeout_kills_what_the_command_put_in_the_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builtin, "SHELL_TIMEOUT_S", 1)
    tool, ctx = _shell(tmp_path)
    started = time.monotonic()
    with pytest.raises(ToolError, match="timed out after 1s"):
        tool.run({"command": "sleep 300 & echo $! > bg.pid; wait"}, ctx)  # type: ignore[attr-defined]
    assert time.monotonic() - started < 1 + procs.REAP_S
    assert _gone(_pid(tmp_path / "bg.pid"))


def test_a_command_that_leaves_a_background_job_returns_and_the_job_ends(
    tmp_path: Path,
) -> None:
    tool, ctx = _shell(tmp_path)
    started = time.monotonic()
    out = tool.run({"command": "sleep 300 & echo $! > bg.pid; echo started"}, ctx)  # type: ignore[attr-defined]
    assert out == "exit 0\nstarted"
    assert time.monotonic() - started < 1 + procs.REAP_S
    assert _gone(_pid(tmp_path / "bg.pid"))


def test_a_cancel_stops_a_long_command(tmp_path: Path) -> None:
    cancel = CancelToken()
    tool, ctx = _shell(tmp_path, cancel)
    threading.Timer(0.3, cancel.cancel).start()
    started = time.monotonic()
    with pytest.raises(TurnCancelled):
        tool.run({"command": "echo $$ > sh.pid; sleep 30"}, ctx)  # type: ignore[attr-defined]
    assert time.monotonic() - started < 2
    assert _gone(_pid(tmp_path / "sh.pid"))


def test_output_and_exit_code_are_kept(tmp_path: Path) -> None:
    done = procs.run("cat; echo err >&2; exit 3", shell=True, cwd=tmp_path, timeout=5, input="in\n")
    assert (done.returncode, done.stdout, done.stderr) == (3, "in\n", "err\n")


def test_a_hook_that_times_out_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hooks, "HOOK_TIMEOUT_S", 1)
    command = "sleep 300 & echo $! > hook.pid; wait"
    # A guard that does not answer lets nothing through, as one that cannot start.
    guard = hooks.run(
        "pre_tool", {"tool": "read_file"}, [HookSpec("pre_tool", command)], cwd=tmp_path
    )
    assert guard.block and guard.message == f"hook {command!r} timed out"
    assert _gone(_pid(tmp_path / "hook.pid"))
    # After the call, a hook that times out is only a warning.
    after = hooks.run(
        "post_tool", {"tool": "read_file"}, [HookSpec("post_tool", command)], cwd=tmp_path
    )
    assert not after.block and after.warnings == (f"hook {command!r} timed out",)
    assert _gone(_pid(tmp_path / "hook.pid"))


def test_a_cancel_stops_a_hook(tmp_path: Path) -> None:
    cancel = CancelToken()
    threading.Timer(0.3, cancel.cancel).start()
    spec = HookSpec("pre_tool", f"{sys.executable} -c 'import time; time.sleep(30)'")
    started = time.monotonic()
    with pytest.raises(TurnCancelled):
        hooks.run("pre_tool", {"tool": "read_file"}, [spec], cwd=tmp_path, cancel=cancel)
    assert time.monotonic() - started < 2

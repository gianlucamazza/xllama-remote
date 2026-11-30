# SPDX-License-Identifier: MIT
"""Run a command for a tool or a hook, and leave nothing of it behind.

``subprocess.run(..., timeout=)`` kills only the process it started: the
shell. What the command put in the background (``npm run dev &``, a test
server) keeps running, and keeps the output pipes open, so a timeout could
wait on it for good. Here the command gets a process group of its own, and
the whole group is killed when it times out, when the turn is cancelled, and
when the command is done: the same as the sandbox, whose tree dies with it
(``--die-with-parent``). A cancel is seen within ``POLL_S``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path

from xllama_remote.harness.cancel import CancelToken

POLL_S = 0.25
REAP_S = 5.0  # after the kill, how long to wait for the pipes to close


def run(
    cmd: str | list[str],
    *,
    cwd: Path,
    timeout: float,
    shell: bool,
    input: str | None = None,
    cancel: CancelToken | None = None,
) -> subprocess.CompletedProcess[str]:
    """Like ``subprocess.run(capture_output=True, text=True)``.

    Raises :class:`subprocess.TimeoutExpired` after ``timeout`` seconds and
    :class:`~xllama_remote.harness.cancel.TurnCancelled` on a cancel; either
    way the process group is gone first."""
    proc = subprocess.Popen(
        cmd,
        shell=shell,
        cwd=cwd,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # its own process group, away from the terminal
    )
    deadline = time.monotonic() + timeout
    send = input
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(cmd, timeout)
            if cancel is not None:
                cancel.check()
            try:
                # A retry after a timeout loses no output; input goes with the first call.
                out, err = proc.communicate(send, timeout=min(POLL_S, left))
            except subprocess.TimeoutExpired:
                send = None
                if proc.poll() is None:
                    continue
                # The shell is done, but what it left in the background holds
                # the pipes open: end the group, then the output is complete.
                _signal_group(proc)
                out, err = proc.communicate(timeout=REAP_S)
            return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    finally:
        _kill_group(proc)


def _signal_group(proc: subprocess.Popen[str]) -> None:
    # The group's id is the shell's pid, which is not reused while any member
    # of the group is alive; once none is, killpg finds nothing.
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass  # the group is already gone


def _kill_group(proc: subprocess.Popen[str]) -> None:
    _signal_group(proc)
    if proc.returncode is None:
        # Something may have left the group and hold the pipes: do not wait on it.
        with suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=REAP_S)
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None and not pipe.closed:
            pipe.close()

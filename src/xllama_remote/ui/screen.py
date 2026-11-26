# SPDX-License-Identifier: MIT
"""The REPL's own screen: a clean one on open, the terminal as it was on close.

The xterm alternate screen (``CSI ?1049 h/l``), as vim, less and htop use
it: the conversation never lands in the shell's scrollback, and leaving
puts back exactly what was on screen before ``xlr``. Inside it most
terminals have no mouse scrollback; ``/history`` replays earlier exchanges.
"""

from __future__ import annotations

import os
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import TextIO

ENTER = "\x1b[?1049h\x1b[H\x1b[2J"  # alternate screen, cursor home, clear
LEAVE = "\x1b[?1049l"


@contextmanager
def alternate_screen(stream: TextIO, *, enabled: bool) -> Iterator[None]:
    """Run the block on the alternate screen; always leave it, even on errors,
    Ctrl+C or SIGTERM (turned into SystemExit so this ``finally`` runs).

    Ctrl+Z during a turn suspends with the normal screen shown and comes back
    to the REPL's screen on ``fg``; at the prompt prompt_toolkit ignores it."""
    if not enabled:
        yield
        return

    def show(sequence: str) -> None:
        stream.write(sequence)
        stream.flush()

    previous: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():

        def terminate(signum: int, _frame: FrameType | None) -> None:
            raise SystemExit(128 + signum)

        def suspend(signum: int, _frame: FrameType | None) -> None:
            show(LEAVE)
            signal.signal(signal.SIGTSTP, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTSTP)  # stops here until fg/SIGCONT
            signal.signal(signal.SIGTSTP, suspend)
            show(ENTER)

        previous[signal.SIGTERM] = signal.signal(signal.SIGTERM, terminate)
        if hasattr(signal, "SIGTSTP"):
            previous[signal.SIGTSTP] = signal.signal(signal.SIGTSTP, suspend)
    show(ENTER)
    try:
        yield
    finally:
        show(LEAVE)
        for signum, handler in previous.items():
            signal.signal(signum, handler)  # type: ignore[arg-type]

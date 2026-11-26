# SPDX-License-Identifier: MIT
"""The REPL's own screen: a clean one on open, the terminal as it was on close.

The xterm alternate screen (``CSI ?1049 h/l``), as vim, less and htop use
it: the conversation never lands in the shell's scrollback, and leaving
puts back exactly what was on screen before ``xlr``. Inside it most
terminals have no mouse scrollback; ``/history`` replays earlier exchanges.
"""

from __future__ import annotations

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
    Ctrl+C or SIGTERM (turned into SystemExit so this ``finally`` runs)."""
    if not enabled:
        yield
        return
    previous = None
    if threading.current_thread() is threading.main_thread():

        def terminate(signum: int, _frame: FrameType | None) -> None:
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
    stream.write(ENTER)
    stream.flush()
    try:
        yield
    finally:
        stream.write(LEAVE)
        stream.flush()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)

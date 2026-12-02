# SPDX-License-Identifier: MIT
"""Output conventions: data on stdout, diagnostics on stderr, ``--json`` everywhere."""

from __future__ import annotations

import codecs
import io
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TextIO

from rich.console import Console

_TERMINAL_CONTROLS = dict.fromkeys(
    code for code in (*range(32), *range(127, 160)) if code not in (9, 10)
)


def literal(text: str) -> str:
    """Strip terminal control characters while retaining tabs and newlines."""
    return text.translate(_TERMINAL_CONTROLS)


def use_color(stream: TextIO | None = None) -> bool:
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    if os.environ.get("CLICOLOR_FORCE"):
        return True
    return bool(getattr(stream, "isatty", lambda: False)())


def is_tty(stream: TextIO | None = None) -> bool:
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)())


# Terminal capabilities: one definition each, used by every caller.


def can_ask() -> bool:
    """A person can answer a question: stdin and stderr are terminals."""
    return is_tty(sys.stdin) and is_tty(sys.stderr)


def can_redraw(stream: TextIO) -> bool:
    """Cursor control works on ``stream`` (erase a line, move the cursor)."""
    return is_tty(stream) and os.environ.get("TERM") != "dumb"


def interactive() -> bool:
    """The full-screen-capable terminal the editor, pickers and the alternate
    screen need: all three streams are terminals and ``TERM`` is not dumb."""
    return can_ask() and is_tty(sys.stdout) and os.environ.get("TERM") != "dumb"


def utf8_streams() -> None:
    """Write stdout and stderr as UTF-8 on every OS.

    A terminal already takes any character (Windows: Python writes its console
    through the wide-character API). A pipe or a file on Windows gets the ANSI
    code page (cp1252), which holds neither xlr's marks (●, ⎿) nor most of a
    model's reply, and Python raises on the first such character: ``xlr run``
    piped or with ``-o json`` failed there. Called once at start."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and codecs.lookup(stream.encoding).name != "utf-8":
            stream.reconfigure(encoding="utf-8")


def out() -> Console:
    # Constructed per call so CliRunner's stdout redirection is honoured.
    # soft_wrap: a line is never cut by Rich (80 columns in a pipe), so a path,
    # an id or a log line reaches a script whole; a terminal wraps it itself.
    return Console(no_color=not use_color(), highlight=False, soft_wrap=True)


_diagnostics: ContextVar[Console | None] = ContextVar("xlr_diagnostics", default=None)


@contextmanager
def diagnostics_to(stream: TextIO) -> Iterator[None]:
    """Send worker diagnostics to the active fullscreen output stream."""
    token = _diagnostics.set(Console(file=stream, highlight=False, soft_wrap=True))
    try:
        yield
    finally:
        _diagnostics.reset(token)


def err() -> Console:
    if (console := _diagnostics.get()) is not None:
        return console
    return Console(stderr=True, no_color=not use_color(sys.stderr), highlight=False, soft_wrap=True)


def emit_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def emit_jsonl(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

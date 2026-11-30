# SPDX-License-Identifier: MIT
"""Where the fullscreen chat logs: a file, never the terminal it draws on.

Without a handler, Python's last-resort logger writes a record to stderr: over
the alternate screen that garbles the chat, and the text is gone when the chat
exits. While the chat runs, records go to a rotating file in the user's log
folder instead, and an error shown in the chat says where to find it."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

from platformdirs import user_log_dir

from xllama_remote.api.config import APP_AUTHOR, APP_NAME

LOG_BYTES = 1_000_000
LOG_BACKUPS = 3


def log_path() -> Path:
    return Path(user_log_dir(APP_NAME, APP_AUTHOR)) / "xlr.log"


def shown(path: Path) -> str:
    """The path as the user would type it: ``~`` for the home folder."""
    try:
        return "~/" + str(path.relative_to(Path.home()))
    except ValueError:
        return str(path)


@contextmanager
def to_file(path: Path | None = None) -> Iterator[Path | None]:
    """Send log records to ``path`` (default ``log_path()``) for the duration.

    Yields the file, or None when it cannot be opened; either way nothing is
    written to the terminal."""
    target = path if path is not None else log_path()
    handler: logging.Handler
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            target, maxBytes=LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
        )
    except OSError:
        handler, opened = logging.NullHandler(), None
    else:
        opened = target
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield opened
    finally:
        root.removeHandler(handler)
        handler.close()

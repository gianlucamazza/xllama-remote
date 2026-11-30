# SPDX-License-Identifier: MIT
"""Sent drafts, kept across runs for ↑ and Ctrl+R.

Saved in the user state folder (``~/.local/state/xlr/history`` on Linux),
private to the user (0600), and only for a saved chat: ``--no-save`` keeps
them in memory, like the conversation. The file keeps the last ``KEEP``
drafts; a longer one is cut back when the chat starts."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from platformdirs import user_state_dir
from prompt_toolkit.history import FileHistory, History, InMemoryHistory

from xllama_remote.api.atomic import replace_file
from xllama_remote.api.config import APP_AUTHOR, APP_NAME

KEEP = 1000


def history_path() -> Path:
    return Path(user_state_dir(APP_NAME, APP_AUTHOR)) / "history"


class DraftHistory(FileHistory):
    """prompt_toolkit's file format, read back to the last ``KEEP`` drafts."""

    def load_history_strings(self) -> Iterable[str]:
        for count, text in enumerate(super().load_history_strings()):  # newest first
            if count >= KEEP:
                return
            yield text


def _trim(path: Path) -> None:
    """Rewrite the file with its last ``KEEP`` drafts when it holds more."""
    drafts = list(DraftHistory(str(path)).load_history_strings())
    total = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#"))
    if total <= KEEP:
        return
    # FileHistory writes its format; a folder of this call's own keeps two
    # chats that start together from sharing the file it writes.
    with TemporaryDirectory(dir=path.parent) as folder:
        written = Path(folder) / "history"
        fresh = FileHistory(str(written))
        for text in reversed(drafts):
            fresh.store_string(text)
        data = written.read_bytes()
    replace_file(path, data, mode=0o600)


def draft_history(*, saved: bool, path: Path | None = None) -> History:
    """A file history for a saved chat, else an in-memory one (also when the
    file cannot be used)."""
    if not saved:
        return InMemoryHistory()
    target = path if path is not None else history_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(mode=0o600, exist_ok=True)
        os.chmod(target, 0o600)
        _trim(target)
    except (OSError, UnicodeDecodeError):
        return InMemoryHistory()
    return DraftHistory(str(target))

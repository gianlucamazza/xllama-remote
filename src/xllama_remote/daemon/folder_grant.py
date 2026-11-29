# SPDX-License-Identifier: MIT
"""Local consent for one CLI controller, daemon session and resolved workspace.

An exclusive SQLite transaction in xlr's protected config directory is the
grant. The daemon probes with read-only connections, so simultaneous checks
cannot grant access to one another. Closing or killing the CLI releases it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from xllama_remote.api.errors import ConfigError
from xllama_remote.daemon import auth


def _path(client: str, session: str, folder: Path) -> Path:
    scope = json.dumps([client, session, str(folder)]).encode()
    return auth.default_path().parent / "folder-grants" / hashlib.sha256(scope).hexdigest()


@contextmanager
def hold(client: str, session: str, folder: Path) -> Iterator[None]:
    path = _path(client, session, folder)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Activated by a turn worker or the launcher, released by the launcher.
        db = sqlite3.connect(path, timeout=0, check_same_thread=False)
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error:
            db.close()
            raise
    except (OSError, sqlite3.Error) as exc:
        raise ConfigError(f"Could not grant session access to {folder}: {exc}") from exc
    try:
        yield
    finally:
        db.close()
        path.unlink(missing_ok=True)


def active(client: str, session: str, folder: Path) -> bool:
    path = _path(client, session, folder)
    if not path.is_file():
        return False
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            db.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error as exc:
        return getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY
    return False

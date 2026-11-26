# SPDX-License-Identifier: MIT
"""The daemon's bearer token: one ``0600`` file under the platform config dir.

The config dir is a protected path for tools (``harness/permissions``), so a
model cannot read the token with ``read_file``. There is no OS keyring in v1
(ADR 0001: one more dependency, and it fails on headless sessions)."""

from __future__ import annotations

import hmac
import os
import secrets
import stat
from pathlib import Path

from platformdirs import user_config_dir

from xllama_remote.api.errors import XlrError

FILE_NAME = "daemon-token"


def default_path() -> Path:
    return Path(user_config_dir("xlr", "gianlucamazza")) / FILE_NAME


def _new() -> str:
    return secrets.token_urlsafe(32)


def _write(path: Path, value: str) -> None:
    """Write atomically, readable by this user only from the first byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(value + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read(path: Path) -> str:
    """The token in ``path``; refuses a file other users can read or change."""
    try:
        info = path.stat()
        value = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise XlrError(f"Cannot read the daemon token {path}: {exc}") from exc
    if os.name == "posix" and info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise XlrError(f"The daemon token {path} is open to other users: chmod 600 {path}")
    if len(value) < 32:
        raise XlrError(f"The daemon token {path} is too short; run `xlr daemon token --rotate`.")
    return value


def ensure(path: Path | None = None) -> str:
    """The existing token, or a new one written on first start."""
    path = path or default_path()
    try:
        return read(path)
    except FileNotFoundError:
        value = _new()
        _write(path, value)
        return value


def rotate(path: Path | None = None) -> None:
    """Replace the token; clients holding the old one get 401 from now on."""
    _write(path or default_path(), _new())


def matches(expected: str, header: str | None) -> bool:
    """``Authorization: Bearer <token>``, compared in constant time."""
    if not header:
        return False
    scheme, _, given = header.partition(" ")
    if scheme.lower() != "bearer" or not given:
        return False
    return hmac.compare_digest(expected.encode(), given.strip().encode())

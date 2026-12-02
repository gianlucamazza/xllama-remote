# SPDX-License-Identifier: MIT
"""The daemon's bearer token: one ``0600`` file under the platform config dir.

The config dir is a protected path for tools (``harness/permissions``), so a
model cannot read the token with ``read_file``. There is no OS keyring in v1
(ADR 0001: one more dependency, and it fails on headless sessions)."""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import stat
import threading
from pathlib import Path

from platformdirs import user_config_dir

from xllama_remote.api.atomic import POSIX_MODES
from xllama_remote.api.errors import XlrError

FILE_NAME = "daemon-token"

log = logging.getLogger(__name__)


def default_path() -> Path:
    return Path(user_config_dir("xlr", "gianlucamazza")) / FILE_NAME


def _temp_with(path: Path, value: str) -> Path:
    """A new private file next to ``path`` holding ``value`` (fsynced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(value + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return temp


# What identifies one version of the token file: a rotation renames a new
# file into place (new inode); an edit in place changes the times or size, a
# chmod or chown the mode or owner (times alone can repeat within a clock tick).
FileKey = tuple[int, ...]


def _key(info: os.stat_result) -> FileKey:
    return (
        *(info.st_dev, info.st_ino, info.st_mode, info.st_uid),
        *(info.st_mtime_ns, info.st_ctime_ns, info.st_size),
    )


def read(path: Path) -> str:
    """The token in ``path``. Refuses anything but a regular file of this user
    that nobody else can read or change (checked on the open descriptor)."""
    return _read(path)[0]


def _read(path: Path) -> tuple[str, FileKey]:
    """:func:`read`, with the key of the very file it read."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise XlrError(f"Cannot read the daemon token {path}: {exc.strerror or exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise XlrError(f"The daemon token {path} is not a regular file.")
        if POSIX_MODES:
            if info.st_uid != os.getuid():
                raise XlrError(f"The daemon token {path} belongs to another user.")
            if info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                raise XlrError(f"The daemon token {path} is open to other users: chmod 600 {path}")
        raw = fh.read(4096)
    try:
        value = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        value = ""
    if len(value) < 32:
        raise XlrError(f"The daemon token {path} is not valid; run `xlr daemon token --rotate`.")
    return value, _key(info)


def ensure(path: Path | None = None) -> str:
    """The existing token, or a new one written on first start.

    Creation links a finished file into place, which fails if another process
    created one first: then that one is used, so two first starts agree."""
    return _ensure(path or default_path())[0]


def _ensure(path: Path) -> tuple[str, FileKey]:
    try:
        return _read(path)
    except FileNotFoundError:
        pass
    try:
        temp = _temp_with(path, secrets.token_urlsafe(32))
        try:
            os.link(temp, path)
        except FileExistsError:
            pass  # someone else won; read theirs below
        finally:
            temp.unlink(missing_ok=True)
    except OSError as exc:
        raise XlrError(f"Cannot create the daemon token {path}: {exc.strerror or exc}") from exc
    return _read(path)


def rotate(path: Path | None = None) -> None:
    """Replace the token; clients holding the old one get 401 from now on,
    from a running daemon too (:class:`TokenFile` reads the new file)."""
    path = path or default_path()
    try:
        temp = _temp_with(path, secrets.token_urlsafe(32))
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    except OSError as exc:
        raise XlrError(f"Cannot replace the daemon token {path}: {exc.strerror or exc}") from exc


class TokenFile:
    """The token a running daemon accepts: what its file holds now.

    Each request costs one ``lstat``; when the file is another one than the
    token was read from (``xlr daemon token --rotate``, an edit), it is read
    again, so the old token gets 401 at once and no restart is needed. A file
    that cannot be used any more (removed, open to other users, not valid)
    accepts no token until it is fixed, and the reason goes to the log. The
    token itself is never logged."""

    def __init__(self, path: Path, *, create: bool = False) -> None:
        """Read ``path`` (raises :class:`FileNotFoundError` when it is not
        there), or with ``create`` make it first as :func:`ensure` does."""
        self.path = path
        self._value: str | None
        self._key: FileKey | None
        self._value, self._key = _ensure(path) if create else _read(path)
        self._lock = threading.Lock()

    def current(self) -> str | None:
        """The token to accept now, or None when the file cannot be used."""
        try:
            key: FileKey | None = _key(os.lstat(self.path))
        except OSError:
            key = None
        with self._lock:
            if key != self._key:
                try:
                    self._value, self._key = _read(self.path)
                except (OSError, XlrError) as exc:
                    self._value, self._key = None, key
                    log.warning("daemon token refused until it is fixed: %s", exc)
            return self._value


def matches(expected: str | None, header: str | None) -> bool:
    """``Authorization: Bearer <token>``, compared in constant time; nothing
    matches when there is no token to expect."""
    if not header or expected is None:
        return False
    scheme, _, given = header.partition(" ")
    if scheme.lower() != "bearer" or not given:
        return False
    return hmac.compare_digest(expected.encode(), given.strip().encode())

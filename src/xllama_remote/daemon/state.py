# SPDX-License-Identifier: MIT
"""Which daemon is running: a lock held for its lifetime and a state file.

The lock (``daemon.lock``) is the truth: a second start fails while it is held,
and the OS releases it when the daemon dies, however it dies. The state file
(``daemon.json``: pid, bind, port, token path, open sessions) says where the
daemon is; :func:`read` trusts it only while the lock is held, so a file left
by a killed daemon (and a pid reused since) is never taken for a live one."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from filelock import FileLock, Timeout
from platformdirs import user_runtime_dir

from xllama_remote.api.errors import XlrError


def default_dir() -> Path:
    """The user's runtime directory for xlr (``$XDG_RUNTIME_DIR/xlr``).

    platformdirs raises :class:`PermissionError` when there is none it can
    use (no ``/run/user/<uid>`` and an unsafe temporary fallback, as in some
    containers and ``su`` shells); that is an :class:`XlrError` here."""
    try:
        return Path(user_runtime_dir("xlr", "gianlucamazza"))
    except PermissionError as exc:
        raise XlrError(
            f"No usable runtime directory for the daemon ({exc}). Set XDG_RUNTIME_DIR "
            "to a directory you own that only you can use (mode 0700)."
        ) from exc


@dataclass(frozen=True)
class DaemonState:
    pid: int
    bind: str
    port: int
    token_path: str
    version: str
    sessions: list[str] = field(default_factory=list)
    session_folder_grants: bool = False

    @property
    def url(self) -> str:
        """Where a client on this machine reaches it (loopback for a wildcard bind)."""
        bind = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.bind, self.bind)
        host = f"[{bind}]" if ":" in bind else bind
        return f"http://{host}:{self.port}"


def _lock(directory: Path) -> FileLock:
    return FileLock(directory / "daemon.lock")


class Instance:
    """The running daemon's claim on ``directory``: lock first, then state."""

    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or default_dir()
        self.lock = _lock(self.dir)
        self.path = self.dir / "daemon.json"

    def acquire(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.lock.acquire(timeout=0)
        except Timeout as exc:
            running = read(self.dir)
            where = f" (pid {running.pid}, {running.url})" if running else ""
            raise XlrError(f"A daemon is already running{where}: `xlr daemon status`.") from exc
        except OSError as exc:
            raise XlrError(f"Cannot use the daemon directory {self.dir}: {exc}") from exc

    def publish(self, state: DaemonState) -> None:
        temp = self.path.with_name(f".daemon.{secrets.token_hex(4)}.json")
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(state), fh)
            os.replace(temp, self.path)
        except OSError as exc:
            raise XlrError(f"Cannot write the daemon state {self.path}: {exc}") from exc
        finally:
            temp.unlink(missing_ok=True)

    def release(self) -> None:
        self.path.unlink(missing_ok=True)
        self.lock.release()


def _parse(raw: object) -> DaemonState | None:
    if not isinstance(raw, dict):
        return None
    known = {f.name for f in fields(DaemonState)}
    values = {k: v for k, v in raw.items() if k in known}  # a newer daemon may write more
    try:
        state = DaemonState(**values)
    except TypeError:
        return None
    pid, port = state.pid, state.port
    if not (isinstance(pid, int) and pid > 0 and isinstance(port, int) and 0 < port < 65536):
        return None
    if not isinstance(state.bind, str) or not isinstance(state.token_path, str):
        return None
    return state


def read(directory: Path | None = None) -> DaemonState | None:
    """The running daemon's state, or None when no daemon holds the lock.

    Without a usable runtime directory no daemon can run from this
    environment (``xlr daemon start`` says why), so that is None too: a
    command that only looks for one still runs in-process."""
    if directory is None:
        try:
            directory = default_dir()
        except XlrError:
            return None
    path = directory / "daemon.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    lock = _lock(directory)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return _parse(raw)  # held: a daemon is running
    except OSError:
        return None
    try:  # free: the file is what a killed daemon left behind
        path.unlink(missing_ok=True)
    finally:
        lock.release()
    return None

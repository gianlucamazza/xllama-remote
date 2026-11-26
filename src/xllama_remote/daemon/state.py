# SPDX-License-Identifier: MIT
"""Which daemon is running: a lock held for its lifetime and a state file.

The lock (``daemon.lock``) is the single-instance guard: a second start fails
while it is held, and a crashed daemon leaves no stale lock (the OS releases
it). The state file (``daemon.json``: pid, bind, port, token path, open
sessions) is what other processes read to find the daemon."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

from filelock import FileLock, Timeout
from platformdirs import user_runtime_dir

from xllama_remote.api.errors import XlrError


def default_dir() -> Path:
    return Path(user_runtime_dir("xlr", "gianlucamazza"))


@dataclass(frozen=True)
class DaemonState:
    pid: int
    bind: str
    port: int
    token_path: str
    version: str
    sessions: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        host = f"[{self.bind}]" if ":" in self.bind else self.bind
        return f"http://{host}:{self.port}"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists, owned by someone else
    return True


class Instance:
    """The running daemon's claim on ``directory``: lock first, then state."""

    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or default_dir()
        self.lock = FileLock(self.dir / "daemon.lock")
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
        finally:
            temp.unlink(missing_ok=True)

    def release(self) -> None:
        self.path.unlink(missing_ok=True)
        self.lock.release()


def read(directory: Path | None = None) -> DaemonState | None:
    """The running daemon's state, or None (no file, or its process is gone)."""
    path = (directory or default_dir()) / "daemon.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        state = DaemonState(**raw)
    except (OSError, ValueError, TypeError):
        return None
    return state if pid_alive(state.pid) else None

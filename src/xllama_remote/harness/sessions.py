# SPDX-License-Identifier: MIT
"""Append-only JSONL conversation store.

The xllama server is stateless: every turn resends the history. A session is
one file under the platform data dir, ``<id>.jsonl``; line 1 is a header
(``{"type": "session", ...}``), every later line one chat message.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from platformdirs import user_data_dir

from xllama_remote.api.errors import XlrError
from xllama_remote.harness import environment

Message = dict[str, Any]


def default_root() -> Path:
    return Path(user_data_dir("xlr", "gianlucamazza")) / "sessions"


@dataclass(frozen=True)
class SessionInfo:
    id: str
    model: str | None
    title: str
    created: float
    updated: float
    messages: int


@dataclass
class Session:
    id: str
    path: Path
    model: str | None = None
    created: float = field(default_factory=time.time)
    messages: list[Message] = field(default_factory=list)

    def append(self, message: Message) -> None:
        self.messages.append(message)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "message", "message": message}, ensure_ascii=False))
            fh.write("\n")

    def extend(self, messages: list[Message]) -> None:
        for message in messages:
            self.append(message)

    def rewrite(self, messages: list[Message]) -> None:
        """Replace the stored history (``/compact``, ``/clear``)."""
        self.messages = []
        self._write_header()
        self.extend(messages)

    def _write_header(self) -> None:
        header = {"type": "session", "id": self.id, "model": self.model, "created": self.created}
        self.path.write_text(json.dumps(header) + "\n", encoding="utf-8")

    @property
    def title(self) -> str:
        for message in self.messages:
            if environment.is_block(message):
                continue
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                text: str = " ".join(message["content"].split())
                return text[:60]
        return "(empty)"


class SessionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_root()

    def _path(self, session_id: str) -> Path:
        if not session_id or any(c in session_id for c in "/\\.") or len(session_id) > 64:
            raise XlrError(f"Invalid session id {session_id!r}.")
        return self.root / f"{session_id}.jsonl"

    def create(self, model: str | None = None) -> Session:
        self.root.mkdir(parents=True, exist_ok=True)
        session_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        session = Session(session_id, self._path(session_id), model=model)
        session._write_header()
        return session

    def load(self, session_id: str) -> Session:
        path = self._path(session_id)
        if not path.is_file():
            raise XlrError(f"No session {session_id!r}. Run `xlr sessions ls`.")
        session = Session(session_id, path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line after a crash
            if record.get("type") == "session":
                session.model = record.get("model")
                session.created = float(record.get("created") or session.created)
            elif record.get("type") == "message" and isinstance(record.get("message"), dict):
                session.messages.append(record["message"])
        return session

    def _files(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(self.root.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)

    def latest(self) -> Session | None:
        files = self._files()
        return self.load(files[0].stem) if files else None

    def list(self) -> list[SessionInfo]:
        out: list[SessionInfo] = []
        for path in self._files():
            session = self.load(path.stem)
            out.append(
                SessionInfo(
                    session.id,
                    session.model,
                    session.title,
                    session.created,
                    path.stat().st_mtime,
                    len(session.messages),
                )
            )
        return out

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise XlrError(f"No session {session_id!r}.")
        path.unlink()

# SPDX-License-Identifier: MIT
"""JSONL conversation store with append-only turns and atomic rewrites.

The xllama server is stateless: every turn resends the history. A session is
one file under the platform data dir, ``<id>.jsonl``; line 1 is a header
(``{"type": "session", ...}``). Later lines hold turn batches or individual
messages, as written by older versions and after compaction.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from filelock import FileLock, Timeout
from platformdirs import user_data_dir

from xllama_remote.api.errors import XlrError
from xllama_remote.harness import environment
from xllama_remote.harness.compaction import SUMMARY_PREFIX
from xllama_remote.harness.reasoning import strip as strip_reasoning

Message = dict[str, Any]
Revision = tuple[int, int, int, int, int]


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    try:
        # One stable lock for the store. Sessions can be replaced or deleted.
        with FileLock(path.parent / ".sessions.lock", timeout=2, preserve_lock_file=True):
            yield
    except Timeout as exc:
        raise XlrError("Session store is busy. Try again.") from exc
    except OSError as exc:
        raise XlrError(f"Cannot access session {path.stem}: {exc}") from exc


def _revision(stat: os.stat_result) -> Revision:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_revision(path: Path) -> Revision | None:
    """The file's revision by its path, the way a later check reads it.

    Always by path with no handle of ours open: on Windows a path's stat can
    differ from the stat of a handle that just wrote (the directory entry's
    size and time are brought up to date when the handle closes), so a
    revision from ``os.fstat`` would never match the next check."""
    try:
        return _revision(path.stat())
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise XlrError(f"Cannot read session {path.stem}: {exc}") from exc


class SessionChanged(XlrError):
    """Another process wrote the session since this one read it."""


class InvalidSessionId(XlrError):
    pass


class SessionNotFound(XlrError):
    def __init__(self, session_id: str) -> None:
        super().__init__(f"No session {session_id!r}. Run `xlr sessions ls`.")


def display_question(message: Message) -> str | None:
    content = message.get("content")
    if (
        message.get("role") != "user"
        or not isinstance(content, str)
        or environment.is_block(message)
    ):
        return None
    if content.startswith(SUMMARY_PREFIX):
        # This format joins generated context and the original prompt with
        # blank lines, which can also occur inside either part.
        return "[compacted question]"
    return content


def display_exchanges(messages: Iterable[Message]) -> Iterator[tuple[str, str]]:
    """Visible conversation for a resumed transcript or the /history command."""
    question = None
    answers: list[str] = []
    for message in messages:
        prompt = display_question(message)
        if prompt is not None:
            if question is not None:
                yield question, "\n".join(answers)
            question, answers = prompt, []
        elif question is not None and message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str) and not message.get("tool_calls"):
                answer = strip_reasoning(content)
                if answer.strip():
                    answers.append(answer)
    if question is not None:
        yield question, "\n".join(answers)


def display_timeline(messages: Iterable[Message]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """A resumed fullscreen transcript in order: ``("user", text, {})``,
    ``("assistant", text, {})``, ``("tool_call", name, {"tool", "args"})``,
    ``("tool_result", text, {})`` and ``("no_reply", "", {})`` for a question
    left without an answer. The same messages as ``display_exchanges`` show,
    plus the tool activity in between; environment blocks stay hidden."""
    question = False
    answered = False
    for message in messages:
        prompt = display_question(message)
        if prompt is not None:
            if question and not answered:
                yield "no_reply", "", {}
            question, answered = True, False
            yield "user", prompt, {}
            continue
        if not question:
            continue
        role = message.get("role")
        content = message.get("content")
        calls = message.get("tool_calls")
        if role == "assistant" and isinstance(calls, list) and calls:
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                function = function if isinstance(function, dict) else {}
                name = str(function.get("name") or "?")
                args = function.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                shown = args if isinstance(args, dict) else {}
                yield "tool_call", name, {"tool": name, "args": shown}
        elif role == "assistant" and isinstance(content, str):
            answer = strip_reasoning(content)
            if answer.strip():
                answered = True
                yield "assistant", answer, {}
        elif role == "tool" and isinstance(content, str):
            yield "tool_result", content, {}
    if question and not answered:
        yield "no_reply", "", {}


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
    # Where the conversation's tools run and with which profile (ADR 0001).
    cwd: str | None = None
    tools: str | None = None
    mode: str | None = None  # "accept-edits" lets writes in cwd run without asking
    # Header keys this version does not use, kept on rewrite so a newer
    # version's fields (e.g. a session's working directory) survive.
    extra: dict[str, Any] = field(default_factory=dict)
    language: str | None = None  # absent inherits config; "auto" mirrors the user
    show_thinking: bool = False
    _revision: Revision | None = field(default=None, init=False, repr=False)
    _truncate_at: int | None = field(default=None, init=False, repr=False)

    def check_current(self) -> None:
        self._check_revision(self._revision)

    def _check_revision(self, expected: Revision | None) -> None:
        if _read_revision(self.path) != expected:
            raise SessionChanged(f"Session {self.id} changed on disk. Exit and reopen the session.")

    def append(self, message: Message) -> None:
        self.extend([message])

    def extend(self, messages: list[Message], *, model: str | None = None) -> None:
        """Append a whole batch as one record. Its newline marks completion."""
        expected = self._revision
        batch = list(messages)
        record = {"type": "turn", "messages": batch, "model": model}
        data = (json.dumps(record, ensure_ascii=False) + "\n").encode()
        with _locked(self.path):
            self._check_revision(expected)
            restored = False
            try:
                with self.path.open("r+b", buffering=0) as fh:
                    end = fh.seek(0, os.SEEK_END)
                    start = self._truncate_at if self._truncate_at is not None else end
                    if start:
                        fh.seek(start - 1)
                        if fh.read(1) != b"\n":
                            data = b"\n" + data  # a valid legacy record can lack a final newline
                    fh.seek(start)
                    try:
                        if start != end:
                            fh.truncate()
                        if fh.write(data) != len(data):
                            raise OSError("short session write")
                        os.fsync(fh.fileno())
                    except (OSError, KeyboardInterrupt):
                        # Restore the previous committed prefix. A torn tail can be discarded.
                        with suppress(OSError):
                            fh.truncate(start)
                            os.fsync(fh.fileno())
                            restored = True
                        raise
            except BaseException:
                if restored:
                    self._truncate_at = None
                    with suppress(XlrError):
                        self._revision = _read_revision(self.path)
                raise
            # Once the handle is closed: see _read_revision.
            revision = _read_revision(self.path)
            self.messages.extend(batch)
            if model is not None:
                self.model = model
            self._truncate_at, self._revision = None, revision

    def set_model(self, model: str) -> None:
        """Record a /model switch now (an atomic header rewrite), so /clear,
        /compact and resume before the next turn keep the new model."""
        self.set_header(model=model)

    def set_header(
        self,
        *,
        model: str | None = None,
        cwd: str | None = None,
        tools: str | None = None,
        mode: str | None = None,
        language: str | None = None,
        show_thinking: bool | None = None,
    ) -> bool:
        """Commit changed settings together. An omitted field retains its current value."""
        changes = {
            key: value
            for key, value in {
                "model": model,
                "cwd": cwd,
                "tools": tools,
                "mode": mode,
                "language": language,
                "show_thinking": show_thinking,
            }.items()
            if value is not None and value != getattr(self, key)
        }
        if not changes:
            return False
        previous = {key: getattr(self, key) for key in changes}
        for key, value in changes.items():
            setattr(self, key, value)
        try:
            self.rewrite(self.messages)
        except BaseException:
            for key, value in previous.items():
                setattr(self, key, value)
            raise
        return True

    def metadata(self) -> dict[str, Any]:
        """Known durable fields shared by the file header, CLI and daemon."""
        return {
            "id": self.id,
            "model": self.model,
            "created": self.created,
            "cwd": self.cwd,
            "tools": self.tools,
            "mode": self.mode,
            "language": self.language,
            "show_thinking": self.show_thinking,
        }

    def rewrite(self, messages: list[Message]) -> None:
        """Replace the stored history (`/compact`, `/clear`)."""
        expected = self._revision
        header = {**self.extra, "type": "session", **self.metadata()}
        records: list[dict[str, Any]] = [header]
        records.extend({"type": "message", "message": message} for message in messages)
        data = (
            "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
        ).encode()
        with _locked(self.path):
            self._check_revision(expected)
            temp_path: Path | None = None
            try:
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as fh:
                    temp_path = Path(fh.name)
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                try:
                    os.replace(temp_path, self.path)
                except KeyboardInterrupt:
                    # If rename already completed, publish the new snapshot in memory.
                    if temp_path.exists():
                        raise
                revision = _revision(self.path.stat())
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            self.messages = list(messages)
            self._truncate_at, self._revision = None, revision

    @property
    def title(self) -> str:
        for message in self.messages:
            question = display_question(message)
            if question is not None:
                return " ".join(question.split())[:60]
        return "(empty)"


class SessionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_root()

    def _path(self, session_id: str) -> Path:
        if not session_id or any(c in session_id for c in "/\\.\0") or len(session_id) > 64:
            raise InvalidSessionId(f"Invalid session id {session_id!r}.")
        return self.root / f"{session_id}.jsonl"

    def create(
        self,
        model: str | None = None,
        *,
        cwd: str | None = None,
        tools: str | None = None,
        mode: str | None = None,
    ) -> Session:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise XlrError(f"Cannot create session directory: {exc}") from exc
        session_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        session = Session(
            session_id, self._path(session_id), model=model, cwd=cwd, tools=tools, mode=mode
        )
        session.rewrite([])
        return session

    def load(self, session_id: str, *, lock: bool = True) -> Session:
        """Read a session. ``lock=False`` is for read-only listing: turns are
        appended one record per line (an unfinished last line is skipped
        below) and rewrites replace the file atomically, so a reader without
        the lock sees a complete version; only writers need the revision."""
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(session_id)
        session = Session(session_id, path)
        with _locked(path) if lock else nullcontext():
            try:
                with path.open("rb") as fh:
                    data = fh.read()
            except FileNotFoundError as exc:
                raise SessionNotFound(session_id) from exc
            session._revision = _read_revision(path)  # under the same lock as the read
        lines = data.split(b"\n")
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if index == len(lines) - 1:
                    session._truncate_at = len(data) - len(line)
                continue
            if not isinstance(record, dict):
                continue
            if record.get("type") == "session":
                session.model = record.get("model")
                session.created = float(record.get("created") or session.created)
                cwd, tools, mode = record.get("cwd"), record.get("tools"), record.get("mode")
                session.cwd = cwd if isinstance(cwd, str) else None
                session.tools = tools if isinstance(tools, str) else None
                session.mode = mode if isinstance(mode, str) else None
                language = record.get("language")
                session.language = language if isinstance(language, str) else None
                session.show_thinking = record.get("show_thinking") is True
                known = {"type", *session.metadata()}
                session.extra = {k: v for k, v in record.items() if k not in known}
            elif record.get("type") == "message" and isinstance(record.get("message"), dict):
                session.messages.append(record["message"])
            elif record.get("type") == "turn":
                if index == len(lines) - 1:
                    session._truncate_at = len(data) - len(line)
                    continue
                messages = record.get("messages")
                if isinstance(messages, list) and all(isinstance(m, dict) for m in messages):
                    session.messages.extend(messages)
                    model = record.get("model")
                    if isinstance(model, str):
                        session.model = model
        return session

    def _files(self) -> list[tuple[float, Path]]:
        files = []
        for path in self.root.glob("*.jsonl"):
            try:
                files.append((path.stat().st_mtime, path))
            except FileNotFoundError:
                continue  # another process deleted the session
        return sorted(files, reverse=True)

    def latest(self) -> Session | None:
        for _, path in self._files():
            try:
                return self.load(path.stem)
            except SessionNotFound:
                continue
        return None

    def list(self) -> list[SessionInfo]:
        out: list[SessionInfo] = []
        for updated, path in self._files():
            try:
                # No lock per file: listing never writes (a lock was ~40% of
                # the time on 500 large sessions).
                session = self.load(path.stem, lock=False)
            except SessionNotFound:
                continue
            out.append(
                SessionInfo(
                    session.id,
                    session.model,
                    session.title,
                    session.created,
                    updated,
                    len(session.messages),
                )
            )
        return out

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise SessionNotFound(session_id)
        with _locked(path):
            try:
                path.unlink()
            except FileNotFoundError as exc:
                raise SessionNotFound(session_id) from exc

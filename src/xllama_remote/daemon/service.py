# SPDX-License-Identifier: MIT
"""Sessions and turns inside the daemon, without HTTP (ADR 0001, #41).

The daemon is the writer of the session store while it runs. Each open
session holds a :class:`SessionRuntime` (and its MCP hub). A turn runs on a
worker thread and appends its events to a :class:`TurnLog`, which event
streams read and replay from (``Last-Event-ID``).

One turn at a time in the whole process: the console has one compute slot,
so a turn on another session gets :class:`Busy` (503) instead of a second
console request. A second turn on the same session is a :class:`Conflict`
(409). Tool approvals are not routed yet (#42): without an approver a tool
that needs asking is denied, as with no terminal.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xllama_remote.api.client import StreamEvent
from xllama_remote.api.errors import XlrError
from xllama_remote.harness.agent import AgentEvent
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.sessions import Session, SessionNotFound, SessionStore
from xllama_remote.harness.tools.registry import known_profile

log = logging.getLogger(__name__)
Event = dict[str, Any]
MAX_MESSAGE_CHARS = 200_000


class ServiceError(XlrError):
    """An API error: ``status`` and ``code`` for ``{"error": {"code", "message"}}``."""

    status = 400
    code = "bad_request"

    def __init__(self, message: str, **fields: Any) -> None:
        super().__init__(message)
        self.fields = fields


class BadRequest(ServiceError):
    pass


class NotFound(ServiceError):
    status, code = 404, "not_found"


class Conflict(ServiceError):
    status = 409

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Busy(ServiceError):
    status, code = 503, "busy"

    def __init__(self, session_id: str) -> None:
        super().__init__(
            f"Another session ({session_id}) is generating; the console has one slot.",
            busy_session=session_id,
        )


class TurnLog:
    """One turn's events, numbered ``<turn>-<seq>``; readers wait for more."""

    def __init__(self, turn: int) -> None:
        self.turn = turn
        self.events: list[Event] = []
        self.done = False
        self._cond = threading.Condition()

    def add(self, event: Event) -> None:
        with self._cond:
            self.events.append({"id": f"{self.turn}-{len(self.events)}", **event})
            self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self.done = True
            self._cond.notify_all()

    def wait(self, after: int, timeout: float) -> tuple[list[Event], bool]:
        """Events from index ``after`` (waiting up to ``timeout`` for one), and
        whether the turn has ended."""
        with self._cond:
            self._cond.wait_for(lambda: len(self.events) > after or self.done, timeout)
            return self.events[after:], self.done


@dataclass
class OpenSession:
    id: str
    runtime: SessionRuntime[ConversationState]
    close: Callable[[], None]
    turn: int = 0
    log: TurnLog | None = None
    worker: threading.Thread | None = None
    cancel: CancelToken | None = None

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()


# open_runtime(session) -> (runtime, close): built by the CLI layer, which knows
# the config, the client, the model rules and the MCP servers.
OpenRuntime = Callable[[Session], tuple[SessionRuntime[ConversationState], Callable[[], None]]]


@dataclass
class Service:
    store: SessionStore
    open_runtime: OpenRuntime
    trusted: Callable[[Path], bool]
    # Told the open session ids whenever they change (the daemon's state file
    # lists them, so a --no-daemon process can refuse those sessions, #43).
    on_open: Callable[[list[str]], None] | None = None
    sessions: dict[str, OpenSession] = field(default_factory=dict)
    busy: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # -- sessions ----------------------------------------------------------

    def list_sessions(self) -> list[dict[str, Any]]:
        return [info.__dict__ for info in self.store.list()]

    def create(self, *, model: str | None, tools: str, cwd: str | None) -> dict[str, Any]:
        if not known_profile(tools):
            raise BadRequest(f"Unknown tool profile {tools!r}.")
        where: str | None = None
        if cwd is not None:
            path = Path(cwd)
            if not path.is_absolute() or not path.is_dir():
                raise BadRequest(f"cwd must be an existing absolute folder, not {cwd!r}.")
            where = str(path.resolve())
        if tools != "none":
            if where is None:
                raise BadRequest("A session with tools needs a cwd (the folder they act in).")
            if not self.trusted(Path(where)):
                raise BadRequest(
                    f"{where} is not a trusted folder for tools; run `xlr trust {where}` "
                    "or create the session with tools none.",
                )
        session = self.store.create(model=model, cwd=where, tools=tools)
        return self._header(session)

    def get(self, session_id: str) -> dict[str, Any]:
        session = self._load(session_id, lock=False)
        out = self._header(session)
        out["messages"] = session.messages
        current = self.sessions.get(session_id)
        out["turn"] = (
            {"number": current.turn, "running": current.running}
            if current and current.turn
            else None
        )
        return out

    def delete(self, session_id: str) -> None:
        with self._lock:
            current = self.sessions.get(session_id)
            if current is not None and current.running:
                raise Conflict("turn_running", "A turn is running; cancel it first.")
            if current is not None:
                del self.sessions[session_id]
                self._opened()
        if current is not None:
            current.close()
        try:
            self.store.delete(session_id)
        except SessionNotFound as exc:
            raise NotFound(str(exc)) from exc

    def open_ids(self) -> list[str]:
        return list(self.sessions)

    # -- turns -------------------------------------------------------------

    def post(self, session_id: str, content: object) -> int:
        """Start a turn; returns its number. Its events go to :meth:`log_of`."""
        if not isinstance(content, str) or not content.strip():
            raise BadRequest('Send {"content": "<text>"} with some text.')
        if len(content) > MAX_MESSAGE_CHARS:
            raise BadRequest(f"A message is limited to {MAX_MESSAGE_CHARS} characters.")
        with self._lock:
            current = self._open(session_id)
            if current.running:
                raise Conflict("turn_running", "A turn is already running on this session.")
            if self.busy is not None:
                raise Busy(self.busy)
            self.busy = session_id
            current.turn += 1
            turn_log = TurnLog(current.turn)
            current.log, current.cancel = turn_log, CancelToken()
            worker = threading.Thread(
                target=self._run,
                args=(current, content, turn_log, current.cancel),
                name=f"xlr-turn-{session_id}",
                daemon=True,
            )
            current.worker = worker
            worker.start()
            return current.turn

    def cancel(self, session_id: str) -> None:
        current = self.sessions.get(session_id)
        if current is None or not current.running or current.cancel is None:
            raise Conflict("no_turn", "No turn is running on this session.")
        current.cancel.cancel()

    def log_of(self, session_id: str) -> TurnLog | None:
        """The current (or last) turn's log; None before the first turn."""
        self._load(session_id, lock=False)  # 404 for an unknown id
        current = self.sessions.get(session_id)
        return current.log if current else None

    def shutdown(self, timeout: float = 10.0) -> None:
        """Cancel running turns, wait for them, close every session."""
        with self._lock:
            open_sessions = list(self.sessions.values())
            self.sessions.clear()
        for current in open_sessions:
            if current.cancel is not None:
                current.cancel.cancel()
        for current in open_sessions:
            if current.worker is not None:
                current.worker.join(timeout)
            current.close()

    # -- internals ---------------------------------------------------------

    def _load(self, session_id: str, *, lock: bool = True) -> Session:
        try:
            return self.store.load(session_id, lock=lock)
        except SessionNotFound as exc:
            raise NotFound(str(exc)) from exc

    def _open(self, session_id: str) -> OpenSession:
        current = self.sessions.get(session_id)
        if current is not None:
            return current
        session = self._load(session_id)
        if (session.tools or "none") != "none" and session.cwd is None:
            raise Conflict(
                "no_cwd",
                "This session has no recorded folder for its tools (an older xlr "
                "rewrote it); open it in the REPL, or create a new one.",
            )
        runtime, close = self.open_runtime(session)
        current = OpenSession(session_id, runtime, close)
        self.sessions[session_id] = current
        self._opened()
        return current

    def _opened(self) -> None:
        if self.on_open is not None:
            self.on_open(list(self.sessions))

    @staticmethod
    def _header(session: Session) -> dict[str, Any]:
        return {
            "id": session.id,
            "model": session.model,
            "created": session.created,
            "cwd": session.cwd,
            "tools": session.tools,
            "title": session.title,
        }

    def _run(self, current: OpenSession, content: str, turn: TurnLog, cancel: CancelToken) -> None:
        runtime = current.runtime

        def on_delta(event: StreamEvent) -> None:
            if event.reasoning:
                turn.add({"type": "reasoning", "text": event.reasoning})
            if event.text:
                turn.add({"type": "text", "text": event.text})

        def on_event(event: AgentEvent) -> None:
            turn.add({"type": event.kind, "message": event.message, **event.data})

        try:
            turn.add({"type": "turn", "model": runtime.state.model, "tools": runtime.state.tools})
            if runtime.state.agent:
                result = runtime.agent_turn(
                    content, on_delta=on_delta, on_event=on_event, cancel=cancel
                )
                done: Event = {
                    "final": result.final,
                    "stopped": result.stopped,
                    "steps": result.steps,
                    "model": result.model or runtime.state.model,
                    "usage": result.usage,
                }
            else:
                reply = runtime.chat_turn(content, on_event=on_delta, cancel=cancel)
                done = {
                    "final": reply.text,
                    "stopped": "done",
                    "finish_reason": reply.finish_reason,
                    "model": reply.model,
                    "usage": reply.usage,
                }
            turn.add({"type": "done", **done})
        except TurnCancelled:
            turn.add({"type": "cancelled", "message": "The turn was cancelled; nothing saved."})
        except XlrError as exc:
            turn.add({"type": "error", "message": str(exc)})
        except Exception as exc:  # a bug must end the turn, not the daemon
            log.exception("turn failed")
            turn.add({"type": "error", "message": f"internal error: {type(exc).__name__}"})
        finally:
            with self._lock:
                if self.busy == current.id:
                    self.busy = None
            turn.finish()

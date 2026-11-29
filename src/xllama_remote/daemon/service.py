# SPDX-License-Identifier: MIT
"""Sessions and turns inside the daemon, without HTTP (ADR 0001, #41).

The daemon is the writer of the session store while it runs. Each open
session holds a :class:`SessionRuntime` (and its MCP hub). A turn runs on a
worker thread and appends its events to a :class:`TurnLog`; event streams
await new events on the server's loop (no thread per subscriber) and replay
from ``Last-Event-ID``.

One turn at a time in the whole process: the console has one compute slot,
so a turn on another session gets :class:`Busy` (503) instead of a second
console request. A second turn on the same session is a :class:`Conflict`
(409). A tool that needs asking is asked of the client (an ``approval``
event, answered with :meth:`Service.answer`); no answer is a deny (#42).

Locking: ``_lock`` guards only the in-memory tables (open sessions, who is
running, who holds the console). Opening a session (model list, MCP servers)
and closing one happen outside it.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xllama_remote.api.errors import XlrError
from xllama_remote.api.wire import StreamEvent
from xllama_remote.daemon import folder_grant
from xllama_remote.daemon.gate import ConsoleGate
from xllama_remote.harness.agent import AgentEvent, TurnLimits
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.permissions import ApprovalRequest, Decision
from xllama_remote.harness.runtime import ConversationState, NotCompacted, SessionRuntime
from xllama_remote.harness.sessions import (
    InvalidSessionId,
    Session,
    SessionChanged,
    SessionNotFound,
    SessionStore,
)
from xllama_remote.harness.tools.registry import known_profile

log = logging.getLogger(__name__)
Event = dict[str, Any]
MAX_MESSAGE_CHARS = 200_000
# Session modes a client may set. Not "yolo": over HTTP every write and
# command that needs asking is asked (ADR 0001, #42).
MODES = ("default", "accept-edits")
LAST_LOGS = 64  # closed sessions whose last turn a late subscriber can still read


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
        # "" is a request not bound to a session (daemon/gate.UNBOUND).
        who = f"Another session ({session_id})" if session_id else "Another request"
        super().__init__(
            f"{who} is using the console; it has one slot.",
            busy_session=session_id or None,
        )


class NotCompactedError(ServiceError):
    status, code = 502, "not_compacted"


class ShuttingDown(ServiceError):
    status, code = 503, "shutting_down"

    def __init__(self) -> None:
        super().__init__("The daemon is stopping.")


class TurnLog:
    """One turn's events, numbered ``<epoch>.<turn>-<seq>``.

    The epoch is random per daemon start, so an id a client kept from before
    a restart never matches a new turn. Readers on an asyncio loop await
    :meth:`next`; the worker thread wakes them with ``call_soon_threadsafe``."""

    def __init__(self, epoch: str, turn: int) -> None:
        self.prefix = f"{epoch}.{turn}"
        self.events: list[Event] = []
        self.done = False
        self.readers = 0  # event streams reading this turn now (approval grace)
        # Since when nobody reads the turn (None while someone does). The grace
        # runs from here, not from each approval: a client gone long ago does
        # not get 30 s more per question.
        self.alone_since: float | None = time.monotonic()
        self.pending: Event | None = None  # the open approval's event, re-sent on reconnect
        self.pending_index = -1
        self.answered: set[str] = set()  # this turn's resolved approval ids
        self.unanswered = False  # an approval timed out: the rest of the turn is denied
        self._lock = threading.Lock()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    def attach(self) -> None:
        with self._lock:
            self.readers += 1
            self.alone_since = None

    def detach(self) -> None:
        with self._lock:
            self.readers -= 1
            if self.readers == 0:
                self.alone_since = time.monotonic()

    def ask(self, event: Event) -> Event:
        """Add an approval question and make it the pending one, atomically, so
        a reader that connects in between still gets it re-sent."""
        with self._lock:
            stored = {"id": f"{self.prefix}-{len(self.events)}", **event}
            self.events.append(stored)
            self.pending, self.pending_index = stored, len(self.events) - 1
            self._wake()
            return stored

    def settle(self, approval_id: str) -> None:
        with self._lock:
            self.pending, self.pending_index = None, -1
            self.answered.add(approval_id)

    def pending_before(self, index: int) -> Event | None:
        """The open question if a reader starting at ``index`` would miss it."""
        with self._lock:
            return self.pending if self.pending is not None and self.pending_index < index else None

    def add(self, event: Event) -> Event:
        with self._lock:
            stored = {"id": f"{self.prefix}-{len(self.events)}", **event}
            self.events.append(stored)
            self._wake()
            return stored

    def finish(self) -> None:
        with self._lock:
            self.done = True
            self._wake()

    def wake(self) -> None:
        """Wake every reader (daemon shutdown)."""
        with self._lock:
            self._wake()

    def _wake(self) -> None:
        for loop, flag in self._waiters:
            try:
                loop.call_soon_threadsafe(flag.set)
            except RuntimeError:  # that loop is closed: its reader is gone
                pass

    def since(self, after: int) -> tuple[list[Event], bool]:
        with self._lock:
            return self.events[after:], self.done

    async def next(self, after: int, timeout: float) -> tuple[list[Event], bool]:
        """Events from index ``after``, waiting up to ``timeout`` for one."""
        flag = asyncio.Event()
        waiter = (asyncio.get_running_loop(), flag)
        with self._lock:
            if len(self.events) > after or self.done:
                return self.events[after:], self.done
            self._waiters.add(waiter)
        try:
            await asyncio.wait_for(flag.wait(), timeout)
        except TimeoutError:
            pass
        finally:
            with self._lock:
                self._waiters.discard(waiter)
        return self.since(after)

    def start_after(self, last_event_id: str | None) -> int:
        """The index to replay from: after ``last_event_id`` if it is one of
        this turn's ids, else from the start."""
        prefix, _, seq = (last_event_id or "").rpartition("-")
        return int(seq) + 1 if prefix == self.prefix and seq.isdigit() else 0


class Pending:
    """One approval waiting for the controller; the first answer wins."""

    def __init__(self, request: ApprovalRequest) -> None:
        self.id = secrets.token_hex(4)
        self.request = request
        self.decision: Decision | None = None
        self._done = threading.Event()
        self._lock = threading.Lock()

    def resolve(self, allow: bool, reason: str) -> bool:
        with self._lock:
            if self.decision is not None:
                return False
            self.decision = Decision(allow, reason)
        self._done.set()
        return True

    def wait(self, seconds: float) -> bool:
        return self._done.wait(seconds)


@dataclass
class OpenSession:
    id: str
    runtime: SessionRuntime[ConversationState]
    close: Callable[[], None]
    turn: int = 0
    log: TurnLog | None = None
    worker: threading.Thread | None = None
    cancel: CancelToken | None = None
    running: bool = False  # set and cleared under Service._lock
    exclusive: bool = False  # running a PATCH, clear or compact, not a turn
    pending: Pending | None = None  # the approval this turn waits for
    # Monotonic time of the last open, turn or operation end (``_lock``); the
    # idle close counts from it, or from the end of the controller's grace.
    last_active: float = field(default_factory=time.monotonic)


# open_runtime(session) -> (runtime, close): built by the CLI layer, which knows
# the config, the client, the model rules and the MCP servers.
OpenRuntime = Callable[[Session], tuple[SessionRuntime[ConversationState], Callable[[], None]]]


@dataclass
class Lease:
    """Who controls a session. Taken by the client that posts a turn or opens
    its event stream; held while that client streams, while its turn runs,
    and for ``reconnect_grace_s`` after both end (a phone that loses Wi-Fi
    gets its session, and its pending approval, back; nobody else does)."""

    client: str
    streams: int = 0
    held_until: float = 0.0  # monotonic; the grace after the last stream or turn


ANONYMOUS = "anonymous"  # a client that sends no X-Xlr-Client


@dataclass
class Service:
    store: SessionStore
    open_runtime: OpenRuntime
    trusted: Callable[[Path], bool]
    # Told the open session ids whenever they change (the daemon's state file
    # lists them, so a --no-daemon process can refuse those sessions, #43).
    on_open: Callable[[list[str]], None] | None = None
    # The models a session can switch to (``harness/model_choice`` rows from
    # the backend's list), built by the CLI layer; None lists nothing.
    model_choices: Callable[[], list[ModelChoice]] | None = None
    sessions: dict[str, OpenSession] = field(default_factory=dict)
    # One console request at a time across sessions (daemon/gate.py); the
    # CLI layer sets the same gate as the console client's compute_gate.
    gate: ConsoleGate = field(default_factory=ConsoleGate)
    # session id -> the controller: the client whose event stream is open on
    # it, and how many streams it holds (a reconnect may overlap a dying one).
    leases: dict[str, Lease] = field(default_factory=dict)
    closing: bool = False
    epoch: str = field(default_factory=lambda: secrets.token_hex(3))
    # How long an approval waits for an answer, and for a client to come back
    # when none is reading the turn (ADR 0001); both end in a deny.
    approval_timeout_s: float = 300.0
    reconnect_grace_s: float = 30.0
    # Close an open session nobody has used for this long (#68); 0 never does.
    # The file stays, and the next message opens it again.
    idle_close_s: float = 0.0

    @property
    def busy(self) -> str | None:
        """The session whose request is with the console now, if any."""
        return self.gate.holder

    # -- controllers ---------------------------------------------------------

    def _lease_active(self, session_id: str, lease: Lease) -> bool:
        if lease.streams > 0 or time.monotonic() < lease.held_until:
            return True
        current = self.sessions.get(session_id)  # a bool read; no _lock needed
        return current is not None and current.running

    def _check_controller(self, session_id: str, client: str) -> None:
        """Only the controller may act on a session it holds (``_leases_lock``)."""
        lease = self.leases.get(session_id)
        if lease is None or lease.client == client:
            return
        if self._lease_active(session_id, lease):
            raise Conflict(
                "controller_attached",
                "Another client is attached to this session; it is in use.",
            )
        del self.leases[session_id]  # expired: free again

    def check_controller(self, session_id: str, client: str) -> None:
        with self._leases_lock:
            self._check_controller(session_id, client)

    def claim(self, session_id: str, client: str) -> bool:
        """Make ``client`` the controller (409 if another holds the session).
        True when this call created the lease (so a failed post can drop it)."""
        with self._leases_lock:
            self._check_controller(session_id, client)
            created = session_id not in self.leases
            lease = self.leases.setdefault(session_id, Lease(client))
            lease.held_until = max(lease.held_until, time.monotonic() + self.reconnect_grace_s)
            return created

    def _unclaim(self, session_id: str, client: str) -> None:
        with self._leases_lock:
            lease = self.leases.get(session_id)
            if lease is not None and lease.client == client and lease.streams == 0:
                del self.leases[session_id]

    def attach(self, session_id: str, client: str) -> None:
        """An event stream opened: ``client`` becomes (or stays) the controller."""
        with self._leases_lock:
            self._check_controller(session_id, client)
            lease = self.leases.setdefault(session_id, Lease(client))
            lease.streams += 1

    def detach(self, session_id: str, client: str) -> None:
        with self._leases_lock:
            lease = self.leases.get(session_id)
            if lease is None or lease.client != client:
                return
            lease.streams -= 1
            if lease.streams <= 0:
                lease.streams = 0
                lease.held_until = time.monotonic() + self.reconnect_grace_s

    def _turn_ended(self, session_id: str) -> None:
        with self._leases_lock:
            lease = self.leases.get(session_id)
            if lease is not None:
                lease.held_until = max(lease.held_until, time.monotonic() + self.reconnect_grace_s)

    def __post_init__(self) -> None:
        if self.approval_timeout_s <= 0 or self.reconnect_grace_s <= 0:
            raise ValueError("approval_timeout_s and reconnect_grace_s must be positive")
        if self.idle_close_s < 0:
            raise ValueError("idle_close_s must be 0 (never) or positive")

    # Turn numbers count across the whole daemon, so a session closed and
    # opened again never reuses an event id.
    turns: int = 0
    # The last turn of a session that is no longer open (closed, or dropped
    # after "changed on disk"), so a client that subscribes late still sees
    # how it ended.
    # At most LAST_LOGS of them, the most recent: with idle sessions closing
    # on their own, a daemon that runs for weeks would otherwise keep a turn
    # of every session it ever opened.
    last_logs: dict[str, TurnLog] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Only for ``leases``, so the event loop never waits on ``_lock`` (held
    # across disk writes by other threads). Lock order: ``_leases_lock`` may
    # be taken while ``_lock`` is held, never the other way round.
    _leases_lock: threading.Lock = field(default_factory=threading.Lock)
    _updating: set[str] = field(default_factory=set)  # sessions inside update()

    # -- sessions ----------------------------------------------------------

    def list_sessions(self) -> list[dict[str, Any]]:
        return [info.__dict__ for info in self.store.list()]

    def models(self) -> dict[str, Any]:
        """``GET /v1/models``: the rows of the REPL's ``/model`` picker. Empty
        when the backend lists nothing (a switch is then not checked, the
        ``harness/model_choice`` rules); a list that cannot be read raises
        the client's error (502 ``backend_error``), never an empty list."""
        rows = self.model_choices() if self.model_choices is not None else []
        return {
            "models": [
                {"id": r.id, "display": r.display, "active": r.active, "on_backend": r.on_backend}
                for r in rows
            ]
        }

    def create(
        self, *, model: str | None, tools: str, cwd: str | None, mode: str = "default"
    ) -> dict[str, Any]:
        if not known_profile(tools):
            raise BadRequest(f"Unknown tool profile {tools!r}.")
        if mode not in MODES:
            raise BadRequest(f"mode must be one of {', '.join(MODES)}, not {mode!r}.")
        where: str | None = None
        if cwd is not None:
            path = Path(cwd)
            if not path.is_absolute() or not path.is_dir():
                raise BadRequest(f"cwd must be an existing absolute folder, not {cwd!r}.")
            where = str(path.resolve())
        if tools != "none":
            if where is None:
                raise BadRequest("A session with tools needs a cwd (the folder they act in).")
            self._check_folder(where)
        session = self.store.create(model=model, cwd=where, tools=tools, mode=mode)
        return self._header(session)

    def get(self, session_id: str) -> dict[str, Any]:
        session = self._load(session_id, lock=False)
        out = self._header(session)
        out["messages"] = session.messages
        with self._lock:
            current = self.sessions.get(session_id)
            out["turn"] = (
                {"number": current.turn, "running": current.running}
                if current and current.turn
                else None
            )
        return out

    def delete(self, session_id: str, client: str = ANONYMOUS) -> None:
        self.check_controller(session_id, client)
        with self._lock:
            current = self.sessions.get(session_id)
            if current is not None and current.running:
                raise Conflict("turn_running", "A turn is running; cancel it first.")
            # The file goes while the lock is held, so a post cannot reopen it
            # in between (_open re-checks the file before inserting).
            self._delete_file(session_id)
            self.last_logs.pop(session_id, None)
            self._unclaim(session_id, client)
            if current is not None:
                del self.sessions[session_id]
                self._opened()
        if current is not None:
            current.close()

    # -- settings and history (what the REPL's slash commands need, #43) -----

    @contextmanager
    def _exclusive(self, session_id: str, client: str) -> Iterator[OpenSession]:
        """Hold the open session like a turn: no turn starts meanwhile, and its
        console requests are the session's in the gate. A lease this call
        created is dropped again if the operation fails."""
        created = self.claim(session_id, client)
        try:
            current = self._open(session_id, client)
            with self._lock:
                if self.closing:
                    raise ShuttingDown()
                if self.sessions.get(session_id) is not current:
                    raise Conflict("session_closed", "The session was closed; try again.")
                if current.running:
                    raise Conflict("turn_running", "A turn is running; cancel it first.")
                current.running, current.exclusive = True, True
        except BaseException:
            if created:
                self._unclaim(session_id, client)
            raise
        self.gate.bind(session_id)
        try:
            yield current
        except BaseException:
            if created:
                self._unclaim(session_id, client)
            raise
        finally:
            self.gate.unbind()
            self._turn_ended(session_id)
            with self._lock:
                current.running, current.exclusive = False, False
                current.last_active = time.monotonic()

    def update(self, session_id: str, client: str, changes: dict[str, Any]) -> dict[str, Any]:
        """``PATCH /v1/sessions/{id}``: model, tools, cwd, mode, language."""
        unknown = set(changes) - {"model", "tools", "cwd", "mode", "language", "show_thinking"}
        if unknown:
            raise BadRequest(f"Unknown fields: {', '.join(sorted(unknown))}.")
        for name, value in changes.items():
            if name == "show_thinking":
                if not isinstance(value, bool):
                    raise BadRequest("show_thinking must be a boolean.")
            elif value is not None and not isinstance(value, str):
                raise BadRequest(f"{name} must be a string.")
        tools, cwd, mode = changes.get("tools"), changes.get("cwd"), changes.get("mode")
        if tools is not None and not known_profile(tools):
            raise BadRequest(f"Unknown tool profile {tools!r}.")
        if mode is not None and mode not in MODES:
            raise BadRequest(f"mode must be one of {', '.join(MODES)}, not {mode!r}.")
        if cwd is not None:
            path = Path(cwd)
            if not path.is_absolute() or not path.is_dir():
                raise BadRequest(f"cwd must be an existing absolute folder, not {cwd!r}.")
            cwd = str(path.resolve())
        created = self.claim(session_id, client)
        try:
            with self._lock:
                if session_id in self._updating:
                    raise Conflict("session_busy", "The session is being updated; try again.")
                current = self.sessions.get(session_id)
                if current is not None and current.running:
                    raise Conflict("turn_running", "A turn is running; cancel it first.")
                self._updating.add(session_id)  # no turn starts until both phases are done
        except BaseException:
            if created:  # refused: the lease this call took goes back
                self._unclaim(session_id, client)
            raise
        try:
            if tools is not None or cwd is not None or mode is not None:
                self._rewrite_header(session_id, client, current, tools, cwd, mode)
            out: dict[str, Any] = {}
            with self._exclusive(session_id, client) as opened:
                runtime = opened.runtime
                if "language" in changes:
                    runtime.set_language(changes["language"])
                if "show_thinking" in changes:
                    runtime.set_show_thinking(changes["show_thinking"])
                if changes.get("model"):
                    done = runtime.switch_model(changes["model"])
                    out["switch"] = {
                        "ok": done.ok,
                        "error": done.error,
                        "notes": list(done.notes),
                        "warnings": list(done.warnings),
                        "previous": done.previous,
                    }
                out.update(self._state(opened))
            return out
        except BaseException:
            if created:
                self._unclaim(session_id, client)
            raise
        finally:
            with self._lock:
                self._updating.discard(session_id)

    def _rewrite_header(
        self,
        session_id: str,
        client: str,
        current: OpenSession | None,
        tools: str | None,
        cwd: str | None,
        mode: str | None,
    ) -> None:
        """Write the new folder, tools or mode. The tool set, folder and MCP
        servers are fixed when a session opens, so an open one is closed and
        the caller opens it again; nothing reopens when nothing changed. The
        old folder is not checked: this is how a moved or untrusted one is
        replaced."""
        session = current.runtime.session if current is not None else self._load(session_id)
        assert session is not None  # the daemon always writes its sessions
        new_tools = tools if tools is not None else (session.tools or "none")
        new_cwd = cwd if cwd is not None else session.cwd
        if new_tools != "none":
            if new_cwd is None:
                raise BadRequest("Tools need a cwd (the folder they act in).")
            self._check_folder(new_cwd, session_id, client)
        if not session.set_header(cwd=cwd, tools=tools, mode=mode) or current is None:
            return
        with self._lock:
            if self.sessions.get(session_id) is current:
                self._forget(current)
        current.close()

    def clear(self, session_id: str, client: str = ANONYMOUS) -> dict[str, Any]:
        with self._exclusive(session_id, client) as current:
            current.runtime.clear()
            return self._state(current)

    def compact(self, session_id: str, client: str, *, trim: bool) -> dict[str, Any]:
        with self._exclusive(session_id, client) as current:
            try:
                done = current.runtime.compact(trim=trim)
            except NotCompacted as exc:
                raise NotCompactedError(str(exc)) from exc
            return {
                "before": done.before,
                "after": done.after,
                "summary": done.summary,
                **self._state(current),
            }

    @staticmethod
    def _state(current: OpenSession) -> dict[str, Any]:
        """What a client shows about an open session (the REPL's status bar)."""
        st = current.runtime.state
        session = current.runtime.session
        return {
            "model": st.model,
            "tools": st.tools,
            "cwd": str(st.cwd) if st.cwd is not None else None,
            "mode": (session.mode if session else None) or "default",
            "language": st.language,
            "show_thinking": st.show_thinking,
            "n_ctx": st.n_ctx,
            "max_tokens": st.max_tokens,
            "max_tools": st.max_tools,
            "reasoning": st.reasoning,
            "context": current.runtime.context_tokens()[0],
            "context_reported": current.runtime.context_reported is not None,
        }

    def state_of(self, session_id: str, client: str = ANONYMOUS) -> dict[str, Any]:
        """``GET /v1/sessions/{id}/state``: opens the session if needed."""
        self.check_controller(session_id, client)
        return self._state(self._open(session_id, client))

    def warm(self, session_id: str, client: str = ANONYMOUS) -> None:
        """``POST /v1/sessions/{id}/warm``: start the session's prompt warm-up
        (SessionRuntime.warm). An interactive client asks for it when the user
        is about to type: at start and after a model switch."""
        self.check_controller(session_id, client)
        self._open(session_id, client).runtime.warm()

    def close_session(self, session_id: str, client: str = ANONYMOUS) -> None:
        """Forget the open session (and stop its MCP servers); the file stays.
        The next message opens it again from disk."""
        with self._lock:
            self.check_controller(session_id, client)
            if session_id in self._updating:
                raise Conflict("session_busy", "The session is being updated; try again.")
            current = self.sessions.get(session_id)
            if current is None:
                self._load(session_id, lock=False)  # 404 for an unknown id
            else:
                if current.running:
                    raise Conflict("turn_running", "A turn is running; cancel it first.")
                self._forget(current)
            # Explicit exit releases the controller. Network drops still get the reconnect grace.
            self._unclaim(session_id, client)
        if current is not None:
            current.close()

    # -- turns -------------------------------------------------------------

    def post(
        self,
        session_id: str,
        content: object,
        client: str = ANONYMOUS,
        limits: dict[str, Any] | None = None,
    ) -> int:
        """Start a turn; returns its number. Its events go to :meth:`log_of`.
        ``limits`` (``max_steps``, ``max_tokens``, ``temperature``) apply to
        this turn only (#69)."""
        if not isinstance(content, str) or not content.strip():
            raise BadRequest('Send {"content": "<text>"} with some text.')
        if len(content) > MAX_MESSAGE_CHARS:
            raise BadRequest(f"A message is limited to {MAX_MESSAGE_CHARS} characters.")
        try:
            turn_limits = TurnLimits.parse(limits or {})
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        created = self.claim(session_id, client)  # the poster controls the turn
        try:
            current = self._open(session_id, client)
            with self._lock:
                if self.closing:
                    raise ShuttingDown()
                if self.sessions.get(session_id) is not current:
                    raise Conflict("session_closed", "The session was closed; send again.")
                if current.running:
                    raise Conflict("turn_running", "A turn is already running on this session.")
                if session_id in self._updating:
                    raise Conflict("session_busy", "The session is being updated; try again.")
                holder = self.gate.holder
                if holder is not None and holder != session_id:
                    # A new turn waits for nobody: a turn already running reaches
                    # the console in order, a new one is told to retry. With no
                    # turn running, the session's own holder is its warm-up,
                    # which the turn waits for (SessionRuntime.warm).
                    raise Busy(holder)
                state = current.runtime.state
                if turn_limits.fields() and not state.agent:
                    raise BadRequest("Turn limits apply to sessions with tools.")
                if state.agent and state.cwd is not None:
                    self._check_folder(str(state.cwd), session_id, client)
                self.turns += 1
                current.turn = self.turns
                turn_log = TurnLog(self.epoch, current.turn)
                cancel = CancelToken()
                worker = threading.Thread(
                    target=self._run,
                    args=(current, content, turn_log, cancel, client, turn_limits),
                    name=f"xlr-turn-{session_id}",
                    daemon=True,
                )
                current.log, current.cancel, current.worker = turn_log, cancel, worker
                current.running = True
                try:
                    worker.start()
                except BaseException:
                    current.running = False
                    raise
                return current.turn
        except BaseException:
            if created:  # a refused post leaves nobody holding the session
                self._unclaim(session_id, client)
            raise

    def cancel(self, session_id: str, client: str = ANONYMOUS) -> None:
        self.check_controller(session_id, client)
        with self._lock:
            current = self.sessions.get(session_id)
            turn = current is not None and current.running and not current.exclusive
            token = current.cancel if turn and current is not None else None
            pending = current.pending if current is not None else None
        if token is None:
            self._load(session_id, lock=False)  # 404 for an unknown id
            raise Conflict("no_turn", "No turn is running on this session.")
        token.cancel()
        if pending is not None:  # do not wait for the approval's own clock
            pending.resolve(False, "the turn was cancelled")

    def answer(
        self,
        session_id: str,
        approval_id: str,
        allow: object,
        client: str = ANONYMOUS,
        reason: object = None,
    ) -> None:
        """The controller's answer to an approval (``POST …/approvals/{id}``)."""
        if not isinstance(allow, bool):
            raise BadRequest('Send {"allow": true} or {"allow": false}.')
        self.check_controller(session_id, client)
        with self._lock:
            current = self.sessions.get(session_id)
            pending = current.pending if current is not None else None
            last = current.log if current is not None else self.last_logs.get(session_id)
            done = last is not None and approval_id in last.answered
        if pending is not None and pending.id == approval_id:
            # A client may say why it declines (e.g. no terminal to ask on);
            # an allow always reads the same.
            why = (
                "".join(c for c in reason if c.isprintable()).strip()[:200]
                if isinstance(reason, str)
                else ""
            )
            # Always "declined by the user" first: a client's words can never
            # read like an approval to the model.
            text = "approved by the user" if allow else "declined by the user"
            if not allow and why:
                text += f": {why}"
            if pending.resolve(allow, text):
                return
            done = True
        if done:
            raise Conflict("approval_resolved", "That approval was already answered or ended.")
        self._load(session_id, lock=False)  # 404 for an unknown session
        raise NotFound(f"No approval {approval_id!r} on this session.")

    def log_of(self, session_id: str) -> TurnLog | None:
        """The current (or last) turn's log; None before the first turn."""
        self._load(session_id, lock=False)  # 404 for an unknown id
        with self._lock:
            current = self.sessions.get(session_id)
            return current.log if current else self.last_logs.get(session_id)

    def begin_shutdown(self) -> None:
        """Refuse new turns, cancel running ones and wake every event stream,
        so open connections end and the server can stop."""
        with self._lock:
            self.closing = True
            open_sessions = list(self.sessions.values())
        for current in open_sessions:
            if current.cancel is not None:
                current.cancel.cancel()
            if current.log is not None:
                current.log.wake()
            if current.pending is not None:
                current.pending.resolve(False, "the daemon is stopping")

    def shutdown(self, timeout: float = 10.0) -> None:
        """Stop everything: cancel turns, wait for them, close every session.
        A turn still running after ``timeout`` (a tool that ignores the cancel)
        keeps its session open; the process is about to exit anyway."""
        self.begin_shutdown()
        with self._lock:
            open_sessions = list(self.sessions.values())
        deadline = time.monotonic() + timeout  # one wait for all, not one per session
        for current in open_sessions:
            if current.worker is not None:
                current.worker.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            idle = [c for c in open_sessions if not c.running]
            for current in idle:
                self.sessions.pop(current.id, None)
        for current in idle:
            current.close()

    @property
    def idle_check_s(self) -> float:
        """How often the daemon looks for idle sessions: a quarter of the
        limit, and at least once a minute (0: it does not). A session closes
        within the limit plus one interval."""
        return min(60.0, self.idle_close_s / 4) if self.idle_close_s > 0 else 0.0

    def close_idle(self) -> list[str]:
        """Close the open sessions idle for ``idle_close_s``: no turn or
        operation running, no approval waiting, and no controller (no event
        stream open, the reconnect grace over). Their MCP servers stop and
        they leave the state file's list; the files stay. Returns their ids."""
        if self.idle_close_s <= 0:
            return []
        now = time.monotonic()
        idle: list[OpenSession] = []
        with self._lock:
            if self.closing:
                return []
            for current in list(self.sessions.values()):
                if (
                    current.running
                    or current.pending is not None
                    or current.id in self._updating
                    or self.gate.holder == current.id  # its warm-up is at the console
                ):
                    continue
                with self._leases_lock:
                    lease = self.leases.get(current.id)
                    if lease is not None and self._lease_active(current.id, lease):
                        continue
                    since = max(current.last_active, lease.held_until if lease else 0.0)
                    if now - since < self.idle_close_s:
                        continue
                    self.leases.pop(current.id, None)  # expired: nobody controls it
                self._forget(current, publish=False)
                idle.append(current)
            if idle:
                self._opened()  # one state-file write for the whole check
        for current in idle:
            try:
                current.close()
            except Exception:  # one session's MCP server must not stop the others closing
                log.exception("could not close idle session %s", current.id)
        if idle:
            log.info("closed idle sessions: %s", ", ".join(c.id for c in idle))
        return [c.id for c in idle]

    # -- internals ---------------------------------------------------------

    def _check_folder(
        self, where: str, session_id: str | None = None, client: str = ANONYMOUS
    ) -> None:
        path = Path(where)
        if not path.is_dir() or path.resolve() != path:
            raise Conflict(
                "cwd_moved",
                f"The session's folder {where} is gone or now points elsewhere.",
            )
        if not self.trusted(path) and not (
            session_id and folder_grant.active(client, session_id, path)
        ):
            raise Conflict(
                "untrusted_cwd",
                f"{where} is not a trusted folder for tools; run `xlr trust {where}`.",
            )

    def _load(self, session_id: str, *, lock: bool = True) -> Session:
        try:
            return self.store.load(session_id, lock=lock)
        except (SessionNotFound, InvalidSessionId) as exc:
            raise NotFound(str(exc)) from exc

    def _delete_file(self, session_id: str) -> None:
        try:
            self.store.delete(session_id)
        except (SessionNotFound, InvalidSessionId) as exc:
            raise NotFound(str(exc)) from exc

    def _open(self, session_id: str, client: str = ANONYMOUS) -> OpenSession:
        with self._lock:
            current = self.sessions.get(session_id)
            if current is not None:  # in use again: not idle, whatever the caller does next
                current.last_active = time.monotonic()
        if current is not None:
            state = current.runtime.state
            if state.agent and state.cwd is not None:
                self._check_folder(str(state.cwd), session_id, client)
            return current
        session = self._load(session_id)
        tools = session.tools or "none"
        if tools != "none":
            if session.cwd is None:
                raise Conflict(
                    "no_cwd",
                    "This session has no recorded folder for its tools (an older xlr "
                    "rewrote it); open it in the REPL, or create a new one.",
                )
            self._check_folder(session.cwd, session_id, client)
        runtime, close = self.open_runtime(session)  # slow: models, MCP servers
        runtime.warm_enabled = True
        runtime.warm_setup = lambda: self._warm_setup(session_id)
        opened = OpenSession(session_id, runtime, close)
        with self._lock:
            existing = self.sessions.get(session_id)
            gone = not session.path.exists()  # deleted while it was opening
            closing = self.closing
            if existing is None and not gone and not closing:
                self.sessions[session_id] = opened
                self.last_logs.pop(session_id, None)
                self._opened()
                return opened
        close()  # lost a race: another post opened it, or it went away
        if existing is not None:
            return existing
        if closing:
            raise ShuttingDown()
        raise NotFound(f"No session {session_id!r}.")

    def _warm_setup(self, session_id: str) -> bool:
        """On a warm-up's thread: its request is the session's in the gate, so
        that session's next turn is not refused for it (:meth:`post_turn`).
        Skipped while another request holds the console."""
        if self.gate.holder is not None:
            return False
        self.gate.bind(session_id)
        return True

    def _forget(self, current: OpenSession, *, publish: bool = True) -> None:
        """Drop an open session from the table (``_lock`` held); keep its last turn."""
        del self.sessions[current.id]
        if current.log is not None:
            self.last_logs.pop(current.id, None)  # re-inserted as the newest
            self.last_logs[current.id] = current.log
            while len(self.last_logs) > LAST_LOGS:
                del self.last_logs[next(iter(self.last_logs))]
        if publish:
            self._opened()

    def _opened(self) -> None:
        """Publish the open ids (called with ``_lock`` held)."""
        if self.on_open is None:
            return
        try:
            self.on_open(list(self.sessions))
        except XlrError:
            log.exception("could not publish the open sessions")

    @staticmethod
    def _header(session: Session) -> dict[str, Any]:
        return {**session.metadata(), "mode": session.mode or "default", "title": session.title}

    def _approval(
        self, current: OpenSession, turn: TurnLog, cancel: CancelToken, request: ApprovalRequest
    ) -> Decision:
        """Ask the client and wait (on the turn's worker thread).

        Ends with the controller's answer, or a deny: no answer within
        ``approval_timeout_s``, no client reading the turn for
        ``reconnect_grace_s``, a cancel, or the daemon stopping."""
        if cancel.cancelled or self.closing:  # never ask on behalf of a dead turn
            return Decision(False, "the turn was cancelled")
        if turn.unanswered:
            return Decision(False, "an earlier approval in this turn went unanswered")
        pending = Pending(request)
        with self._lock:
            current.pending = pending
        try:
            wall_deadline = time.time() + self.approval_timeout_s
            turn.ask(
                {
                    "type": "approval",
                    "approval": pending.id,
                    "tool": request.tool,
                    "target": request.target,
                    "summary": request.summary,
                    "write_workspace": request.write_workspace,
                    "timeout_s": self.approval_timeout_s,
                    "expires_at": round(wall_deadline, 3),  # what is left, after a reconnect
                }
            )
            clock = time.monotonic
            deadline = clock() + self.approval_timeout_s
            tick = max(0.01, min(0.25, self.reconnect_grace_s / 4, self.approval_timeout_s / 4))
            while not pending.wait(tick):
                now = clock()
                alone = turn.alone_since
                if cancel.cancelled or self.closing:
                    pending.resolve(False, "the turn was cancelled")
                elif now >= deadline:
                    turn.unanswered = True
                    pending.resolve(False, f"no answer within {self.approval_timeout_s:g} s")
                elif alone is not None and now - alone >= self.reconnect_grace_s:
                    pending.resolve(False, "no client connected to answer")
            decision = pending.decision
            assert decision is not None
            if decision.allowed and (cancel.cancelled or self.closing):
                # Allowed, then cancelled before it could run: the cancel wins.
                decision = Decision(False, "the turn was cancelled")
        finally:
            pending.resolve(False, "the approval ended")  # no-op once answered
            with self._lock:
                current.pending = None
            turn.settle(pending.id)
        turn.add(
            {
                "type": "approval_resolved",
                "approval": pending.id,
                "allow": decision.allowed,
                "reason": decision.reason,
            }
        )
        return decision

    def _run(
        self,
        current: OpenSession,
        content: str,
        turn: TurnLog,
        cancel: CancelToken,
        client: str,
        limits: TurnLimits,
    ) -> None:
        runtime = current.runtime

        def on_delta(event: StreamEvent) -> None:
            if event.reasoning:
                turn.add({"type": "reasoning", "text": event.reasoning})
            if event.text:
                turn.add({"type": "text", "text": event.text})

        def on_event(event: AgentEvent) -> None:
            if event.kind == "reasoning":  # without streaming: one shape for clients
                turn.add({"type": "reasoning", "text": event.message})
                return
            turn.add({"type": event.kind, "message": event.message, **event.data})

        def approve(request: ApprovalRequest) -> Decision:
            return self._approval(current, turn, cancel, request)

        changed = False
        end: Event
        # This thread's console requests are the session's, and a cancel stops
        # it waiting for the console as well (daemon/gate.py).
        self.gate.bind(current.id, cancel.check)
        try:
            # The user's message too: a client that (re)connects mid-turn shows it
            # before the turn is saved.
            turn.add(
                {
                    "type": "turn",
                    "model": runtime.state.model,
                    "tools": runtime.state.tools,
                    "content": content,
                }
            )
            if runtime.state.agent:
                cwd = runtime.state.cwd
                assert cwd is not None

                def check_workspace() -> None:
                    self._check_folder(str(cwd), current.id, client)

                check_workspace()
                result = runtime.agent_turn(
                    content,
                    on_delta=on_delta,
                    on_event=on_event,
                    cancel=cancel,
                    approve=approve,
                    check_workspace=check_workspace,
                    limits=limits,
                )
                end = {
                    "type": "done",
                    "final": result.final,
                    "stopped": result.stopped,
                    "steps": result.steps,
                    "model": result.model or runtime.state.model,
                    "usage": result.usage,
                    "last_usage": result.last_usage,
                    "finish_reason": result.finish_reason,
                    "trace": [step.as_dict() for step in result.trace],
                }
            else:
                reply = runtime.chat_turn(content, on_event=on_delta, cancel=cancel)
                end = {
                    "type": "done",
                    "final": reply.text,
                    "stopped": "truncated" if reply.finish_reason == "length" else "done",
                    "finish_reason": reply.finish_reason,
                    "model": reply.model,
                    "usage": reply.usage,
                    "budget": reply.budget,
                }
            context, reported = runtime.context_tokens()
            end.update(
                context=context,
                context_reported=reported,
                full=runtime.newly_full(),
                # The session's model; ``model`` is what the backend's reply named.
                session_model=runtime.state.model,
            )
        except TurnCancelled:
            end = {"type": "cancelled", "message": "The turn was cancelled; nothing saved."}
        except XlrError as exc:
            # Before the turn (check_current) or when saving it (wrapped).
            changed = isinstance(exc, SessionChanged) or isinstance(exc.__cause__, SessionChanged)
            end = {"type": "error", "message": str(exc)}
            if changed:
                end["code"] = "session_changed"
                end["message"] += " The next message reopens it from disk."
        except Exception as exc:  # a bug must end the turn, not the daemon
            log.exception("turn failed")
            end = {"type": "error", "message": f"internal error: {type(exc).__name__}"}
        finally:
            self.gate.unbind()
        drop = False
        self._turn_ended(current.id)  # first: the controller keeps it for the grace
        with self._lock:  # free the session before saying so: a post right after works
            current.running = False
            current.last_active = time.monotonic()
            if changed and self.sessions.get(current.id) is current:
                self._forget(current)
                drop = True
        turn.add(end)
        turn.finish()
        if drop:
            current.close()

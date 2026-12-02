# SPDX-License-Identifier: MIT
"""A turn's event log and its pending approvals: what late subscribers replay
and what an approval waits on (``Service`` keeps one per session)."""

from __future__ import annotations

import asyncio
import secrets
import threading
import time
from contextlib import suppress

from xllama_remote.daemon.turn_end import Event
from xllama_remote.harness.permissions import ApprovalRequest, Decision


class TurnLog:
    """One turn's events, numbered ``<epoch>.<turn>-<seq>``.

    The epoch is random per daemon start, so an id a client kept from before
    a restart never matches a new turn. Readers on an asyncio loop await
    :meth:`next`; the worker thread wakes them with ``call_soon_threadsafe``."""

    def __init__(self, epoch: str, turn: int) -> None:
        self.prefix = f"{epoch}.{turn}"
        # Every event of the turn, kept for late and reconnecting readers until
        # the next turn replaces the log. Not capped, by measurement (#179,
        # scripts/bench_turnlog.py, CPython 3.12): about 250 bytes per event,
        # one event per streamed token, so 24 MiB at 100 000 tokens and 239 MiB
        # at 1 000 000. A turn's tokens are bounded by its steps (8 by default,
        # 50 at most) times one reply each, and a reply by the model's context
        # (xllama's chat models: 4096 at most), so about 205 000 tokens and
        # 49 MiB at worst on a console; the default 8 x 512-token replies hold
        # about 1 MiB. Revisit if a backend with a far larger context makes
        # million-token turns real.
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
            with suppress(RuntimeError):  # that loop is closed: its reader is gone
                loop.call_soon_threadsafe(flag.set)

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

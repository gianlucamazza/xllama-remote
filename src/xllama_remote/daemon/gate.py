# SPDX-License-Identifier: MIT
"""One console request at a time across the daemon's sessions (ADR 0001).

The console has one compute slot (xllama ``docs/api-endpoint.md``,
«Concurrency»). The gate is held per console request, not per turn: a turn
waiting on an approval or running a tool does not block other sessions. A
turn that needs the console while another request holds it waits its turn,
in arrival order. A *new* turn arriving while the gate is held queues in the
same order with an :class:`Admission`: it reports how many requests are
ahead of it, gives up after its deadline (:class:`QueueTimeout`), and at most
:data:`MAX_WAITING_TURNS` new turns wait at once (:class:`QueueFull`).

The waiting side runs on a turn's worker thread, which :meth:`bind` tags with
its session id and a cancel check, so a cancelled turn stops waiting.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

TICK_S = 0.25  # how often a waiting turn looks at its cancel check and deadline
UNBOUND = ""  # the holder when a thread not bound to a session uses the console
# New turns that may wait for the console at once: one PC, a handful of
# clients (terminal, phone tab, proxy clients). More than that means something
# is wrong, and an immediate answer is more useful than a long queue.
MAX_WAITING_TURNS = 4


class QueueTimeout(Exception):
    """A new turn waited for the console past its admission deadline."""

    def __init__(self, waited_s: float) -> None:
        super().__init__(f"waited {waited_s:.0f} s for the console")
        self.waited_s = waited_s


class QueueFull(Exception):
    """:data:`MAX_WAITING_TURNS` new turns already wait for the console."""


@dataclass(frozen=True)
class Admission:
    """How a new turn waits for its first console request: until ``deadline``
    (the gate's clock), told the requests ahead of it through ``on_wait``
    whenever that number changes, and ``on_wait(0)`` once when admitted."""

    deadline: float
    on_wait: Callable[[int], None]


class ConsoleGate:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._cond = threading.Condition()
        self._holder: str | None = None
        self._queue: deque[object] = deque()
        self._local = threading.local()
        # Waiting slots taken by :meth:`reserve_waiting` whose turn has not
        # queued yet, and the queued tickets that carry an admission.
        self._reserved = 0
        self._admitting: set[object] = set()
        # What admission deadlines are measured in (tests move it forward).
        self.clock = clock

    @property
    def holder(self) -> str | None:
        """The session whose request is with the console now, if any."""
        with self._cond:
            return self._holder

    @property
    def waiting_turns(self) -> int:
        """New turns waiting for the console: queued with an admission, or
        reserved by :meth:`reserve_waiting` and about to queue."""
        with self._cond:
            return self._reserved + len(self._admitting)

    def reserve_waiting(self) -> None:
        """Take a waiting slot for a new turn that will queue, or raise
        :class:`QueueFull`. The slot passes to the turn's admission when it
        queues, and is freed when it leaves the queue (admitted, timed out,
        cancelled) or when its thread unbinds without having queued."""
        with self._cond:
            if self._reserved + len(self._admitting) >= MAX_WAITING_TURNS:
                raise QueueFull()
            self._reserved += 1

    def release_waiting(self) -> None:
        """Give back a slot from :meth:`reserve_waiting` that no thread was bound with."""
        with self._cond:
            self._release_reserved()

    def _release_reserved(self) -> None:
        # An admission bound without a reservation (no cap asked for) has
        # none to give back.
        if self._reserved > 0:
            self._reserved -= 1

    def bind(
        self,
        owner: str,
        check: Callable[[], None] | None = None,
        *,
        admission: Admission | None = None,
    ) -> None:
        """Tag the calling thread: its requests are ``owner``'s. The first
        request after a bind with an ``admission`` waits as a new turn does;
        later ones wait as today (unbounded, cancellable), so an admitted turn
        is never cut off mid-run."""
        self._drop_admission()
        self._local.owner, self._local.check = owner, check
        self._local.admission = admission

    def unbind(self) -> None:
        self._drop_admission()
        self._local.owner, self._local.check = None, None

    def _drop_admission(self) -> None:
        """An admission never used (the turn ended before asking the console)
        frees its waiting slot."""
        if getattr(self._local, "admission", None) is not None:
            self._local.admission = None
            with self._cond:
                self._release_reserved()

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Not re-entrant: a thread that holds it must not ask again."""
        owner = getattr(self._local, "owner", None) or UNBOUND
        check: Callable[[], None] | None = getattr(self._local, "check", None)
        admission: Admission | None = getattr(self._local, "admission", None)
        self._local.admission = None  # only the first request of the turn is bounded
        ticket = object()
        with self._cond:
            self._queue.append(ticket)
            if admission is not None:
                self._release_reserved()  # the slot is now this queued ticket
                self._admitting.add(ticket)
        try:
            self._wait_turn(ticket, owner, check, admission)
        except BaseException:
            with self._cond:
                if ticket in self._queue:
                    self._queue.remove(ticket)
                self._admitting.discard(ticket)
                self._cond.notify_all()  # the next waiter may be at the head now
            raise
        try:
            if admission is not None:
                admission.on_wait(0)
            yield
        finally:
            with self._cond:
                self._holder = None
                self._cond.notify_all()

    def _wait_turn(
        self,
        ticket: object,
        owner: str,
        check: Callable[[], None] | None,
        admission: Admission | None,
    ) -> None:
        """Wait until ``ticket`` is first and the console free, then hold it.
        ``on_wait`` and ``check`` run without ``_cond`` held: they may take
        other locks, or read :attr:`holder`."""
        started = self.clock()
        shown: int | None = None
        while True:
            with self._cond:
                if self._queue[0] is ticket and self._holder is None:
                    self._queue.popleft()
                    self._admitting.discard(ticket)
                    self._holder = owner
                    return
                ahead = self._queue.index(ticket) + (1 if self._holder is not None else 0)
            if admission is not None:
                if ahead != shown:
                    shown = ahead
                    admission.on_wait(ahead)
                now = self.clock()
                if now >= admission.deadline:
                    raise QueueTimeout(now - started)
            if check is not None:
                check()  # a cancelled turn leaves the queue
            with self._cond:
                if self._queue[0] is not ticket or self._holder is not None:
                    self._cond.wait(TICK_S)

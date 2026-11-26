# SPDX-License-Identifier: MIT
"""One console request at a time across the daemon's sessions (ADR 0001).

The console has one compute slot (xllama ``docs/api-endpoint.md``,
«Concurrency»). The gate is held per console request, not per turn: a turn
waiting on an approval or running a tool does not block other sessions. A
turn that needs the console while another request holds it waits its turn,
in arrival order; only a *new* turn arriving while the gate is held is
refused (503 busy).

The waiting side runs on a turn's worker thread, which :meth:`bind` tags with
its session id and a cancel check, so a cancelled turn stops waiting.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

TICK_S = 0.25  # how often a waiting turn looks at its cancel check
UNBOUND = ""  # the holder when a thread not bound to a session uses the console


class ConsoleGate:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._holder: str | None = None
        self._queue: deque[object] = deque()
        self._local = threading.local()

    @property
    def holder(self) -> str | None:
        """The session whose request is with the console now, if any."""
        with self._cond:
            return self._holder

    def bind(self, owner: str, check: Callable[[], None] | None = None) -> None:
        """Tag the calling thread: its requests are ``owner``'s."""
        self._local.owner, self._local.check = owner, check

    def unbind(self) -> None:
        self._local.owner, self._local.check = None, None

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Not re-entrant: a thread that holds it must not ask again."""
        owner = getattr(self._local, "owner", None) or UNBOUND
        check: Callable[[], None] | None = getattr(self._local, "check", None)
        ticket = object()
        with self._cond:
            self._queue.append(ticket)
            try:
                while self._queue[0] is not ticket or self._holder is not None:
                    self._cond.wait(TICK_S)
                    if check is not None:
                        check()  # a cancelled turn leaves the queue
            except BaseException:
                self._queue.remove(ticket)
                self._cond.notify_all()
                raise
            self._queue.popleft()
            self._holder = owner
        try:
            yield
        finally:
            with self._cond:
                self._holder = None
                self._cond.notify_all()

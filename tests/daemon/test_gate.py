# SPDX-License-Identifier: MIT
"""The console gate's admission queue for new turns (daemon/gate.py), without HTTP."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest

from tests.support.clock import Clock
from tests.support.wait import until
from xllama_remote.daemon.gate import (
    MAX_WAITING_TURNS,
    Admission,
    ConsoleGate,
    QueueFull,
    QueueTimeout,
)
from xllama_remote.harness.cancel import CancelToken, TurnCancelled

FAR = 1e9  # a deadline no test reaches


class Turn:
    """A thread that binds as ``name`` (with an admission when ``seen`` is
    given), asks for the console and holds it until ``release`` is set."""

    def __init__(
        self,
        gate: ConsoleGate,
        name: str,
        *,
        deadline: float | None = FAR,
        check: Callable[[], None] | None = None,
        order: list[str] | None = None,
    ) -> None:
        self.gate, self.name = gate, name
        self.seen: list[int] = []
        self.release = threading.Event()
        self.holding = threading.Event()
        self.error: BaseException | None = None
        self.admission = (
            None if deadline is None else Admission(deadline=deadline, on_wait=self.seen.append)
        )
        self.check = check
        self.order = order
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        self.gate.bind(self.name, self.check, admission=self.admission)
        try:
            with self.gate.hold():
                if self.order is not None:
                    self.order.append(self.name)
                self.holding.set()
                self.release.wait(10)
        except BaseException as exc:
            self.error = exc
        finally:
            self.gate.unbind()

    def join(self) -> None:
        self.thread.join(10)
        assert not self.thread.is_alive()


def _queued(gate: ConsoleGate, n: int) -> bool:
    with gate._cond:
        return len(gate._queue) == n


def test_admission_reports_position_and_admits_in_order() -> None:
    gate = ConsoleGate()
    order: list[str] = []
    holder = Turn(gate, "H", deadline=None, order=order)
    assert holder.holding.wait(5)
    a = Turn(gate, "A", order=order)
    assert until(lambda: a.seen == [1])
    b = Turn(gate, "B", order=order)
    assert until(lambda: b.seen == [2])
    assert gate.waiting_turns == 2
    holder.release.set()
    assert a.holding.wait(5)
    assert until(lambda: b.seen == [2, 1])
    a.release.set()
    assert b.holding.wait(5)
    b.release.set()
    for turn in (holder, a, b):
        turn.join()
    assert a.seen == [1, 0] and b.seen == [2, 1, 0]
    assert order == ["H", "A", "B"]
    assert gate.holder is None and gate.waiting_turns == 0


def test_admission_times_out_and_leaves_the_queue() -> None:
    clock = Clock()
    gate = ConsoleGate(clock)
    holder = Turn(gate, "H", deadline=None)
    assert holder.holding.wait(5)
    late = Turn(gate, "A", deadline=clock() + 300)
    assert until(lambda: late.seen == [1])
    after = Turn(gate, "B", deadline=None)
    assert until(lambda: _queued(gate, 2))
    clock.advance(300)
    late.join()
    assert isinstance(late.error, QueueTimeout) and late.error.waited_s == 300
    assert late.seen == [1]  # never admitted
    assert gate.waiting_turns == 0 and _queued(gate, 1)
    holder.release.set()
    assert after.holding.wait(5)  # the timed-out ticket left nothing stuck
    after.release.set()
    holder.join()
    after.join()


def test_cancel_while_queued_leaves_the_queue() -> None:
    gate = ConsoleGate()
    holder = Turn(gate, "H", deadline=None)
    assert holder.holding.wait(5)
    token = CancelToken()
    cancelled = Turn(gate, "A", check=token.check)
    assert until(lambda: cancelled.seen == [1])
    after = Turn(gate, "B")
    assert until(lambda: after.seen == [2])
    token.cancel()
    cancelled.join()
    assert isinstance(cancelled.error, TurnCancelled)
    assert until(lambda: after.seen == [2, 1])  # moved up when the ticket left
    assert gate.waiting_turns == 1
    holder.release.set()
    assert after.holding.wait(5)
    after.release.set()
    holder.join()
    after.join()
    assert after.seen == [2, 1, 0] and gate.waiting_turns == 0


def test_only_the_first_hold_is_bounded() -> None:
    clock = Clock()
    gate = ConsoleGate(clock)
    admitted = threading.Event()
    go_on = threading.Event()
    got_it_again = threading.Event()
    errors: list[BaseException] = []
    seen: list[int] = []
    looks = [0]  # how often the waiting request looked at its cancel check

    def check() -> None:
        looks[0] += 1

    def turn() -> None:
        gate.bind("A", check, admission=Admission(deadline=clock() + 300, on_wait=seen.append))
        try:
            with gate.hold():
                admitted.set()
                go_on.wait(10)
            with gate.hold():  # past the deadline, behind another request
                got_it_again.set()
        except BaseException as exc:
            errors.append(exc)
        finally:
            gate.unbind()

    worker = threading.Thread(target=turn, daemon=True)
    worker.start()
    assert admitted.wait(5) and seen == [0]
    blocker = Turn(gate, "H", deadline=None)  # queues behind the admitted turn
    assert until(lambda: _queued(gate, 1))
    go_on.set()
    assert blocker.holding.wait(5)
    assert until(lambda: _queued(gate, 1))  # the turn's second request waits
    clock.advance(10_000)
    after = looks[0]
    assert until(lambda: looks[0] >= after + 2)  # a full wait round past the deadline
    assert not got_it_again.is_set()  # still waiting: no timeout after admission
    assert errors == [] and seen == [0]
    blocker.release.set()
    assert got_it_again.wait(5)
    worker.join(5)
    blocker.join()
    assert errors == [] and gate.holder is None


def test_waiting_cap() -> None:
    gate = ConsoleGate()
    for _ in range(MAX_WAITING_TURNS):
        gate.reserve_waiting()
    assert gate.waiting_turns == MAX_WAITING_TURNS == 4
    with pytest.raises(QueueFull):
        gate.reserve_waiting()
    # A reservation passes to the admission of the turn that queues with it,
    # and is freed when that turn is admitted, or ends without queueing.
    gate.release_waiting()
    assert gate.waiting_turns == 3
    gate.bind("A", admission=Admission(deadline=FAR, on_wait=lambda _n: None))
    with gate.hold():
        assert gate.waiting_turns == 2
    gate.bind("B", admission=Admission(deadline=FAR, on_wait=lambda _n: None))
    gate.unbind()  # never asked the console
    assert gate.waiting_turns == 1
    gate.reserve_waiting()
    gate.reserve_waiting()
    gate.reserve_waiting()
    with pytest.raises(QueueFull):
        gate.reserve_waiting()


@pytest.mark.timeout(10)
def test_on_wait_runs_outside_the_lock() -> None:
    gate = ConsoleGate()
    holders: list[str | None] = []

    def on_wait(ahead: int) -> None:
        holders.append(gate.holder)  # takes the gate's lock: a deadlock if held

    holder = Turn(gate, "H", deadline=None)
    assert holder.holding.wait(5)
    done = threading.Event()

    def turn() -> None:
        gate.bind("A", admission=Admission(deadline=FAR, on_wait=on_wait))
        with gate.hold():
            done.set()
        gate.unbind()

    worker = threading.Thread(target=turn, daemon=True)
    worker.start()
    assert until(lambda: holders == ["H"])
    holder.release.set()
    assert done.wait(5)
    worker.join(5)
    holder.join()
    assert holders == ["H", "A"]  # the waiting report, then the admission's

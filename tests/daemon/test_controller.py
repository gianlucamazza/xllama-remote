# SPDX-License-Identifier: MIT
"""#44: one controller per session, one console request at a time across sessions."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.daemon.test_approvals import (  # noqa: E402
    Reader,
    _propose,
    _session,
    _wait_pending,
)
from tests.daemon.test_sessions import Console, _events, _reply, _setup, _wait_idle  # noqa: E402
from xllama_remote.daemon.gate import ConsoleGate  # noqa: E402
from xllama_remote.harness.cancel import CancelToken, TurnCancelled  # noqa: E402


def test_the_gate_serves_waiting_turns_in_arrival_order() -> None:
    gate = ConsoleGate()
    order: list[str] = []
    first_in = threading.Event()
    release = threading.Event()

    def turn(name: str, hold: threading.Event | None = None) -> None:
        gate.bind(name)
        with gate.hold():
            order.append(name)
            if hold is not None:
                first_in.set()
                hold.wait(5)

    holder = threading.Thread(target=turn, args=("a", release))
    holder.start()
    first_in.wait(5)
    assert gate.holder == "a"
    waiters = []
    for name in ("b", "c", "d"):
        t = threading.Thread(target=turn, args=(name,))
        t.start()
        waiters.append(t)
        time.sleep(0.05)  # arrive in this order
    release.set()
    for t in [holder, *waiters]:
        t.join(5)
    assert order == ["a", "b", "c", "d"] and gate.holder is None


def test_a_cancelled_turn_stops_waiting_for_the_console() -> None:
    gate = ConsoleGate()
    held = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with gate.hold():
            held.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    token = CancelToken()
    token.cancel()
    gate.bind("s2", token.check)
    start = time.monotonic()
    with pytest.raises(TurnCancelled):
        with gate.hold():
            pass
    assert time.monotonic() - start < 2
    release.set()
    t.join(5)
    with gate.hold():  # the cancelled ticket left the queue: nothing is stuck
        pass


class Counting(Console):
    """A console that records how many requests are in flight at once."""

    def __init__(self, replies: list[httpx.Response]) -> None:
        self.replies = iter(replies)
        super().__init__(lambda _r: next(self.replies))
        self.inflight = 0
        self.peak = 0
        self._count = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._count:
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        try:
            time.sleep(0.05)
            return super().__call__(request)
        finally:
            with self._count:
                self.inflight -= 1


def test_a_turn_waiting_on_an_approval_does_not_block_another_session(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    console = Counting(
        [
            _propose("write_file", {"path": "x.txt", "content": "1"}),  # session 1 asks
            _reply("chat answer"),  # session 2, meanwhile
            _reply("written"),  # session 1, after the allow
        ]
    )
    http, service, _, _ = _setup(tmp_path, console)
    one = _session(http, work)
    two = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{one}/messages", json={"content": "write x.txt"})
    reader = Reader(http, one)
    approval = _wait_pending(service, one)
    assert service.busy is None  # waiting for a person holds no console slot
    assert http.post(f"/v1/sessions/{two}/messages", json={"content": "hi"}).status_code == 202
    assert _events(http, two)[-1][1]["final"] == "chat answer"
    http.post(f"/v1/sessions/{one}/approvals/{approval}", json={"allow": True})
    assert reader.join()[-1][1]["type"] == "done"
    assert (work / "x.txt").exists() and console.peak == 1
    _wait_idle(service, one)
    _wait_idle(service, two)


def test_only_the_controller_acts_on_a_session(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    replies = iter([_propose("write_file", {"path": "x.txt", "content": "1"}), _reply("no")])
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: next(replies)))
    sid = _session(http, work)
    a, b = {"x-xlr-client": "phone-a"}, {"x-xlr-client": "laptop-b"}
    assert (
        http.post(f"/v1/sessions/{sid}/messages", json={"content": "w"}, headers=a).status_code
        == 202
    )
    reader = Reader(http, sid, **a)
    approval = _wait_pending(service, sid)
    for _ in range(200):
        if service.leases.get(sid):
            break
        time.sleep(0.01)
    taken = http.get(f"/v1/sessions/{sid}/events", headers=b)
    assert taken.status_code == 409 and taken.json()["error"]["code"] == "controller_attached"
    for path, body in (
        (f"/v1/sessions/{sid}/messages", {"content": "x"}),
        (f"/v1/sessions/{sid}/approvals/{approval}", {"allow": True}),
        (f"/v1/sessions/{sid}/cancel", None),
        (f"/v1/sessions/{sid}/close", None),
    ):
        refused = http.post(path, json=body, headers=b)
        assert refused.status_code == 409, path
        assert refused.json()["error"]["code"] == "controller_attached"
    assert http.delete(f"/v1/sessions/{sid}", headers=b).status_code == 409
    # The same client may open a second stream (a reconnect overlapping a dying one).
    again = Reader(http, sid, **a)
    assert (
        http.post(
            f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": False}, headers=a
        ).status_code
        == 204
    )
    reader.join()
    again.join()
    _wait_idle(service, sid)
    assert service.leases == {}  # streams closed: the session is free
    assert http.get(f"/v1/sessions/{sid}", headers=b).status_code == 200  # reads stay open


def test_a_client_id_must_be_well_formed(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    bad = http.post(
        f"/v1/sessions/{sid}/messages", json={"content": "x"}, headers={"x-xlr-client": "a b"}
    )
    assert bad.status_code == 400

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
    assert http.get(f"/v1/sessions/{sid}", headers=b).status_code == 200  # reads stay open
    # The controller keeps the session for the grace after its streams and turn end...
    held = http.post(f"/v1/sessions/{sid}/close", headers=b)
    assert held.status_code == 409
    service.reconnect_grace_s = 0.2  # ...then it is free (the next grace starts short)
    service.leases[sid].held_until = 0
    assert http.post(f"/v1/sessions/{sid}/close", headers=b).status_code == 204


def test_a_client_id_must_be_well_formed(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    bad = http.post(
        f"/v1/sessions/{sid}/messages", json={"content": "x"}, headers={"x-xlr-client": "a b"}
    )
    assert bad.status_code == 400


def _approval_turn(tmp_path: Path) -> tuple[Path, object, object, str]:
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    replies = iter([_propose("write_file", {"path": "x.txt", "content": "1"}), _reply("done")])
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: next(replies)))
    return work, http, service, _session(http, work)


A_ID, B_ID = {"x-xlr-client": "phone-a"}, {"x-xlr-client": "laptop-b"}


def test_nobody_else_takes_a_pending_approval_while_the_controller_reconnects(
    tmp_path: Path,
) -> None:
    work, http, service, sid = _approval_turn(tmp_path)
    service.reconnect_grace_s = 5
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "w"}, headers=A_ID)
    approval = _wait_pending(service, sid)  # A has not even opened a stream yet
    # B tries in the window between A's post and A's stream, and during A's drop.
    assert http.get(f"/v1/sessions/{sid}/events", headers=B_ID).status_code == 409
    stolen = http.post(
        f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": True}, headers=B_ID
    )
    assert stolen.status_code == 409 and not (work / "x.txt").exists()
    # A comes back and still gets the question, and answers it.
    reader = Reader(http, sid, **A_ID)
    for _ in range(200):
        if service.leases[sid].streams:
            break
        time.sleep(0.01)
    ok = http.post(f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": True}, headers=A_ID)
    assert ok.status_code == 204
    assert "approval" in [e["type"] for _, e in reader.join()]  # replayed from the start
    assert (work / "x.txt").exists()
    _wait_idle(service, sid)


def test_between_turns_the_controller_keeps_the_session_for_the_grace(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "one"}, headers=A_ID)
    _events(http, sid, **A_ID)
    _wait_idle(service, sid)
    other = http.post(f"/v1/sessions/{sid}/messages", json={"content": "two"}, headers=B_ID)
    assert other.status_code == 409 and other.json()["error"]["code"] == "controller_attached"
    assert http.delete(f"/v1/sessions/{sid}", headers=B_ID).status_code == 409
    assert (
        http.post(f"/v1/sessions/{sid}/messages", json={"content": "two"}, headers=A_ID).status_code
        == 202
    )
    _events(http, sid, **A_ID)
    _wait_idle(service, sid)


def test_a_refused_post_leaves_nobody_holding_the_session(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert (
        http.post(f"/v1/sessions/{sid}/messages", json={"content": " "}, headers=B_ID).status_code
        == 400
    )
    assert sid not in service.leases
    assert (
        http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"}, headers=A_ID).status_code
        == 202
    )
    _events(http, sid, **A_ID)
    _wait_idle(service, sid)


def test_a_cancelled_turn_stops_retrying_a_busy_console_and_frees_the_gate(tmp_path: Path) -> None:
    busy = {"error": {"message": "busy", "type": "xllama_error"}}
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: httpx.Response(503, json=busy)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    for _ in range(200):
        if service.busy == sid:
            break
        time.sleep(0.01)
    assert service.busy == sid  # retrying the console's 503, holding the daemon's gate
    start = time.monotonic()
    http.post(f"/v1/sessions/{sid}/cancel")
    _wait_idle(service, sid)
    assert time.monotonic() - start < 2 and service.busy is None
    log = service.log_of(sid)
    assert log is not None and log.events[-1]["type"] == "cancelled"
    assert store.load(sid).messages == []


def test_a_turn_queued_for_the_console_can_be_cancelled_over_http(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    release = threading.Event()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = request.content.decode()
        if '"tools"' in body and calls["n"] == 1:  # session 1 proposes a write
            return _propose("write_file", {"path": "x.txt", "content": "1"})
        if '"tools"' not in body:  # session 2 holds the console for a while
            release.wait(5)
        return _reply("ok")

    http, service, store, _ = _setup(tmp_path, Console(handler))
    one = _session(http, work)
    two = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{one}/messages", json={"content": "write"})
    reader = Reader(http, one)
    approval = _wait_pending(service, one)
    http.post(f"/v1/sessions/{two}/messages", json={"content": "slow"})
    for _ in range(200):
        if service.busy == two:
            break
        time.sleep(0.01)
    http.post(f"/v1/sessions/{one}/approvals/{approval}", json={"allow": True})
    time.sleep(0.3)  # session 1 wrote the file and now waits for the console
    assert service.busy == two
    start = time.monotonic()
    assert http.post(f"/v1/sessions/{one}/cancel").status_code == 202
    assert reader.join()[-1][1]["type"] == "cancelled"
    assert time.monotonic() - start < 2 and service.busy == two  # two still holds it
    release.set()
    _wait_idle(service, two)
    _wait_idle(service, one)
    assert store.load(one).messages == []

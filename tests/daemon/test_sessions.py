# SPDX-License-Identifier: MIT
"""Sessions and turns over the daemon's HTTP API (#41), against a scripted console."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.support.daemon import (
    Console,
    _events,
    _setup,
    _slow_stream,
    _wait_idle,
)

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.support.clock import Clock
from tests.support.sse import _chunk, _sse
from tests.support.wait import until
from xllama_remote.daemon.gate import MAX_WAITING_TURNS
from xllama_remote.daemon.service import Service
from xllama_remote.harness.sessions import Session, SessionStore


def test_create_list_read_and_delete(tmp_path: Path) -> None:
    http, _, store, _ = _setup(tmp_path, Console())
    created = http.post("/v1/sessions", json={"tools": "none"})
    assert created.status_code == 201
    sid = created.json()["id"]
    assert [s["id"] for s in http.get("/v1/sessions").json()["sessions"]] == [sid]
    one = http.get(f"/v1/sessions/{sid}").json()
    assert one["messages"] == [] and one["turn"] is None and one["tools"] == "none"
    assert http.get("/v1/sessions/nope").status_code == 404
    assert http.delete(f"/v1/sessions/{sid}").status_code == 204
    assert store.list() == []
    assert http.delete(f"/v1/sessions/{sid}").json()["error"]["code"] == "not_found"


def test_a_tool_session_needs_a_trusted_absolute_folder(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console(), trusted=False)
    assert http.post("/v1/sessions", json={"tools": "read"}).status_code == 400
    relative = http.post("/v1/sessions", json={"tools": "read", "cwd": "."})
    assert "absolute" in relative.json()["error"]["message"]
    untrusted = http.post("/v1/sessions", json={"tools": "read", "cwd": str(tmp_path)})
    assert "not a trusted folder" in untrusted.json()["error"]["message"]
    assert http.post("/v1/sessions", json={"tools": "nope"}).status_code == 400
    assert http.post("/v1/sessions", content=b"[1]").status_code == 400


def test_a_turn_streams_its_events_and_is_saved(tmp_path: Path) -> None:
    console = Console(
        lambda _r: _sse(
            _chunk({"content": "Ciao"}),
            _chunk({"content": " mondo"}, finish="stop"),
            "data: [DONE]\n\n",
        )
    )
    http, service, store, published = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    posted = http.post(f"/v1/sessions/{sid}/messages", json={"content": "ciao"})
    assert posted.status_code == 202 and posted.json() == {
        "turn": 1,
        "events": f"/v1/sessions/{sid}/events",
    }
    events = _events(http, sid)
    kinds = [e["type"] for _, e in events]
    assert kinds == ["turn", "text", "text", "done"]
    epoch = service.epoch
    assert [i for i, _ in events] == [f"{epoch}.1-{n}" for n in range(4)]
    assert events[-1][1]["final"] == "Ciao mondo"
    assert store.load(sid).messages[-1] == {"role": "assistant", "content": "Ciao mondo"}
    assert published == [[sid]]  # the state file lists the open session
    assert http.get(f"/v1/sessions/{sid}").json()["turn"] == {"number": 1, "running": False}
    # Replay from Last-Event-ID: only what came after it.
    again = _events(http, sid, **{"last-event-id": f"{epoch}.1-1"})
    assert [i for i, _ in again] == [f"{epoch}.1-2", f"{epoch}.1-3"]
    # Another turn, or an id from before a restart (same turn number): all of it.
    for stale in (f"{epoch}.0-5", "abcdef.1-1", "1-1", "junk"):
        replay = _events(http, sid, **{"last-event-id": stale})
        assert replay[0][0] == f"{epoch}.1-0"
    _wait_idle(service, sid)


def test_events_before_any_turn_end_at_once(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert _events(http, sid) == []
    assert http.get("/v1/sessions/nope/events").status_code == 404


def _queue(service: Service, sid: str) -> list[dict[str, Any]]:
    """The ``queue`` events of a session's current turn so far, as sent."""
    log = service.log_of(sid)
    events = [] if log is None else list(log.events)
    return [{k: v for k, v in e.items() if k != "id"} for e in events if e["type"] == "queue"]


def test_a_turn_waits_for_its_own_warm_up_and_others_queue(tmp_path: Path) -> None:
    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console, backend_kind="xllama")
    first = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{first}/warm").status_code == 202
    assert console.entered.wait(5) and service.busy == first  # the warm-up holds the slot
    other = http.post(f"/v1/sessions/{second}/messages", json={"content": "c"})
    assert other.status_code == 202  # queued behind the other session's warm-up
    assert until(lambda: _queue(service, second) == [{"type": "queue", "ahead": 1}])
    own = http.post(f"/v1/sessions/{first}/messages", json={"content": "a"})
    assert own.status_code == 202  # waits for its own warm-up, no queue events
    console.gate.set()
    _wait_idle(service, first)
    _wait_idle(service, second)
    assert _queue(service, second)[-1] == {"type": "queue", "ahead": 0}
    assert _queue(service, first) == []
    warm = console.requests[0]
    turn = next(r for r in console.requests if r["messages"][-1]["content"] == "a")
    assert warm["max_tokens"] == 1 and warm["stream"] is False
    assert warm["messages"] == turn["messages"][:-1]
    assert turn["messages"][-1] == {"role": "user", "content": "a"}
    assert len(console.requests) == 3 and console.peak == 1
    # Skipped while another request holds the console: nothing is queued for it.
    console.gate = threading.Event()
    console.entered.clear()
    before = len(console.requests)
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "b"}).status_code == 202
    assert console.entered.wait(5)
    assert http.post(f"/v1/sessions/{first}/warm").status_code == 202
    service.sessions[first].runtime._await_warm(None)  # it has decided before the slot frees
    console.gate.set()
    _wait_idle(service, second)
    assert [r["max_tokens"] == 1 for r in console.requests[before:]] == [False]


def test_one_turn_at_a_time_per_session_and_in_the_process(tmp_path: Path) -> None:
    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console)
    first = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{first}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5)
    same = http.post(f"/v1/sessions/{first}/messages", json={"content": "b"})
    assert same.status_code == 409 and same.json()["error"]["code"] == "turn_running"
    other = http.post(f"/v1/sessions/{second}/messages", json={"content": "c"})
    assert other.status_code == 202  # it waits for the console instead of a 503
    assert until(lambda: _queue(service, second) == [{"type": "queue", "ahead": 1}])
    deleting = http.delete(f"/v1/sessions/{first}")
    assert deleting.status_code == 409
    assert len(console.requests) == 1  # the queued turn has not reached the console
    console.gate.set()
    _wait_idle(service, first)
    _wait_idle(service, second)
    events = [e for _, e in _events(http, second)]
    kinds = [e["type"] for e in events]
    assert kinds[:3] == ["turn", "queue", "queue"] and kinds[-1] == "done"
    assert events[1:3] == [{"type": "queue", "ahead": 1}, {"type": "queue", "ahead": 0}]
    assert events[-1]["final"] == "hello"
    # In order, and never a second console request in flight.
    assert [r["messages"][-1]["content"] for r in console.requests] == ["a", "c"]
    assert console.peak == 1
    assert service.gate.waiting_turns == 0


def _hold_console(tmp_path: Path) -> tuple[Any, Service, SessionStore, Console, str]:
    """A daemon whose console is busy with a turn of the returned session
    until ``console.gate`` is set."""
    console = Console()
    console.gate = threading.Event()
    http, service, store, _ = _setup(tmp_path, console)
    holder = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{holder}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5) and service.busy == holder
    return http, service, store, console, holder


def test_a_full_queue_is_busy_with_retry_after(tmp_path: Path) -> None:
    http, service, _, console, holder = _hold_console(tmp_path)
    waiting = [http.post("/v1/sessions", json={"tools": "none"}).json()["id"] for _ in range(4)]
    for sid in waiting:
        assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "q"}).status_code == 202
    assert service.gate.waiting_turns == MAX_WAITING_TURNS == 4
    fifth = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    full = http.post(f"/v1/sessions/{fifth}/messages", json={"content": "q"})
    assert full.status_code == 503 and full.headers["retry-after"] == "2"
    error = full.json()["error"]
    assert error["code"] == "busy" and error["queue_full"] is True
    assert error["busy_session"] == holder
    console.gate.set()
    for sid in [holder, *waiting]:
        _wait_idle(service, sid)
    assert len(console.requests) == 5 and console.peak == 1
    assert service.gate.waiting_turns == 0


def test_queue_wait_zero_keeps_the_instant_busy(tmp_path: Path) -> None:
    http, service, _, console, holder = _hold_console(tmp_path)
    service.queue_wait_s = 0  # [daemon] queue_wait_s = 0
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    other = http.post(f"/v1/sessions/{second}/messages", json={"content": "c"})
    assert other.status_code == 503 and other.headers["retry-after"] == "2"
    assert other.json()["error"] == {
        "code": "busy",
        "message": f"Another session ({holder}) is using the console; it has one slot.",
        "busy_session": holder,
        "queue_full": False,
    }
    assert service.gate.waiting_turns == 0
    console.gate.set()
    _wait_idle(service, holder)
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "c"}).status_code == 202
    _wait_idle(service, second)


def test_a_queued_turn_times_out_and_saves_nothing(tmp_path: Path) -> None:
    http, service, store, console, holder = _hold_console(tmp_path)
    clock = Clock()
    service.clock = service.gate.clock = clock
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "c"}).status_code == 202
    assert until(lambda: _queue(service, second) == [{"type": "queue", "ahead": 1}])
    clock.advance(service.queue_wait_s)
    _wait_idle(service, second)
    end = _events(http, second)[-1][1]
    assert end == {
        "type": "error",
        "code": "queue_timeout",
        "message": "Waited 300 s for the console; nothing was sent. Try again.",
    }
    assert store.load(second).messages == []
    assert service.busy == holder and service.gate.waiting_turns == 0
    assert len(console.requests) == 1
    console.gate.set()
    _wait_idle(service, holder)


def test_cancel_while_queued(tmp_path: Path) -> None:
    http, service, store, console, holder = _hold_console(tmp_path)
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "c"}).status_code == 202
    assert until(lambda: _queue(service, second) == [{"type": "queue", "ahead": 1}])
    sent = len(console.requests)
    assert http.post(f"/v1/sessions/{second}/cancel").status_code == 202
    _wait_idle(service, second)
    assert _events(http, second)[-1][1]["type"] == "cancelled"
    assert len(console.requests) == sent  # nothing of that session reached the console
    assert store.load(second).messages == []
    assert service.gate.waiting_turns == 0
    console.gate.set()
    _wait_idle(service, holder)
    assert [r["messages"][-1]["content"] for r in console.requests] == ["a"]


def test_an_empty_or_huge_message_is_refused(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    for body in ({}, {"content": "  "}, {"content": 3}):
        assert http.post(f"/v1/sessions/{sid}/messages", json=body).status_code == 400
    big = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x" * 300_000})
    assert big.status_code == 400  # the 200 000-character message limit
    assert http.post(f"/v1/sessions/{sid}/messages", content=b"x" * 1_000_001).status_code == 400


def test_cancel_stops_at_the_next_line_and_saves_nothing(tmp_path: Path) -> None:
    stop = threading.Event()
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{sid}/cancel").status_code == 409  # nothing running
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    for _ in range(200):
        log = service.log_of(sid)
        if log and any(e["type"] == "text" for e in log.events):
            break
        time.sleep(0.01)
    assert http.post(f"/v1/sessions/{sid}/cancel").status_code == 202
    _wait_idle(service, sid)
    stop.set()
    kinds = [e["type"] for _, e in _events(http, sid)]
    assert kinds[-1] == "cancelled" and "done" not in kinds
    assert store.load(sid).messages == []
    assert service.busy is None


def test_a_failed_turn_reports_an_error_and_frees_the_slot(tmp_path: Path) -> None:
    bad = Console(lambda _r: httpx.Response(400, json={"error": {"message": "nope"}}))
    http, service, store, _ = _setup(tmp_path, bad)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    events = [e for _, e in _events(http, sid)]
    assert events[-1]["type"] == "error" and "nope" in events[-1]["message"]
    _wait_idle(service, sid)
    assert service.busy is None and store.load(sid).messages == []


def test_shutdown_cancels_running_turns_and_closes_sessions(tmp_path: Path) -> None:
    stop = threading.Event()
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    for _ in range(200):
        log = service.log_of(sid)
        if log and log.events:
            break
        time.sleep(0.01)
    service.shutdown(timeout=5)
    stop.set()
    assert service.sessions == {} and store.load(sid).messages == []


def test_a_session_list_from_another_process_still_works(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    _events(http, sid)
    _wait_idle(service, sid)
    # What `xlr sessions ls` does, without the daemon and without its lock.
    listed = SessionStore(tmp_path / "sessions").list()
    assert [(s.id, s.messages) for s in listed] == [(sid, 3)]  # environment, user, reply


def test_endpoints_need_the_token(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    assert http.get("/v1/sessions", headers={"authorization": ""}).status_code == 401


def test_a_post_right_after_done_is_never_refused(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    for n in range(30):
        posted = http.post(f"/v1/sessions/{sid}/messages", json={"content": f"m{n}"})
        assert posted.status_code == 202, posted.json()
        assert _events(http, sid)[-1][1]["type"] == "done"
        # The slot is free once "done" is visible, not a moment later.
        assert service.busy is None
        assert http.get(f"/v1/sessions/{sid}").json()["turn"]["running"] is False


def test_event_readers_wait_on_the_loop_not_on_threads() -> None:
    import asyncio

    from xllama_remote.daemon.turnlog import TurnLog

    turn = TurnLog("e", 1)

    async def main() -> list[int]:
        readers = [asyncio.create_task(turn.next(0, 10)) for _ in range(100)]
        await asyncio.sleep(0.05)
        threads = threading.active_count()
        threading.Thread(target=lambda: turn.add({"type": "text", "text": "x"})).start()
        results = await asyncio.wait_for(asyncio.gather(*readers), 5)
        assert threading.active_count() <= threads + 1
        return [len(events) for events, _ in results]

    assert asyncio.run(main()) == [1] * 100


def test_shutdown_wakes_event_streams_at_once(tmp_path: Path) -> None:
    import asyncio

    stop = threading.Event()
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    turn = service.log_of(sid)
    assert turn is not None

    async def wait_quiet() -> float:
        start = time.monotonic()
        index = len(turn.events) + 1000  # nothing will reach it: only a wake helps
        await turn.next(index, 10)
        return time.monotonic() - start

    async def main() -> float:
        reader = asyncio.create_task(wait_quiet())
        await asyncio.sleep(0.05)
        await asyncio.to_thread(service.begin_shutdown)
        return await reader

    assert asyncio.run(main()) < 2
    stop.set()
    _wait_idle(service, sid)
    assert service.closing
    refused = http.post(f"/v1/sessions/{sid}/messages", json={"content": "more"})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "shutting_down"


def test_unknown_or_invalid_ids_are_404_in_json(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    for method, path in (
        ("GET", "/v1/sessions/a..b"),
        ("POST", "/v1/sessions/a..b/messages"),
        ("POST", "/v1/sessions/nope/cancel"),
        ("POST", "/v1/sessions/nope/close"),
        ("DELETE", "/v1/sessions/a..b"),
    ):
        reply = http.request(method, path, json={"content": "x"})
        assert reply.status_code == 404, (method, path, reply.text)
        assert reply.json()["error"]["code"] == "not_found"


def test_a_config_error_while_opening_is_a_json_error(tmp_path: Path) -> None:
    from xllama_remote.api.errors import ConfigError

    def broken(_session: Session) -> None:
        raise ConfigError("No model to use: pass -m ID.")

    http, service, _, _ = _setup(tmp_path, Console(), on_open_runtime=broken)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    assert reply.status_code == 500
    assert reply.json()["error"] == {
        "code": "config_error",
        "message": "No model to use: pass -m ID.",
    }
    assert service.sessions == {} and service.busy is None


def test_a_session_deleted_while_it_opens_is_not_left_open(tmp_path: Path) -> None:
    closed: list[str] = []

    def delete_meanwhile(session: Session) -> None:
        session.path.unlink()  # what DELETE does while the MCP servers start
        closed.append(session.id)

    http, service, _, published = _setup(tmp_path, Console(), on_open_runtime=delete_meanwhile)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    assert reply.status_code == 404
    assert service.sessions == {} and published == [] and closed == [sid]


def test_trust_and_the_folder_are_checked_again_on_every_turn(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    trust = {"ok": True}
    http, service, _, _ = _setup(tmp_path, Console(), trusted=lambda _p: trust["ok"])
    sid = http.post("/v1/sessions", json={"tools": "read", "cwd": str(work)}).json()["id"]
    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "a"}).status_code == 202
    _events(http, sid)
    _wait_idle(service, sid)
    trust["ok"] = False  # `xlr untrust`, or the folder removed from the config
    untrusted = http.post(f"/v1/sessions/{sid}/messages", json={"content": "b"})
    assert untrusted.status_code == 409 and untrusted.json()["error"]["code"] == "untrusted_cwd"
    trust["ok"] = True
    work.rename(tmp_path / "moved")
    (tmp_path / "elsewhere").mkdir()
    work.symlink_to(tmp_path / "elsewhere")  # the stored folder now points elsewhere
    moved = http.post(f"/v1/sessions/{sid}/messages", json={"content": "c"})
    assert moved.status_code == 409 and moved.json()["error"]["code"] == "cwd_moved"


def test_a_session_changed_on_disk_is_reopened_by_the_next_message(tmp_path: Path) -> None:
    http, service, store, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "one"})
    _events(http, sid)
    _wait_idle(service, sid)
    store.load(sid).extend([{"role": "user", "content": "from the REPL"}])  # another writer
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "two"})
    last = _events(http, sid)[-1][1]
    assert last["type"] == "error" and last["code"] == "session_changed"
    _wait_idle(service, sid)
    assert sid not in service.sessions
    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "three"}).status_code == 202
    assert _events(http, sid)[-1][1]["type"] == "done"
    contents = [m.get("content") for m in store.load(sid).messages]
    assert "from the REPL" in contents and contents[-1] == "hello"


def test_close_forgets_the_open_session_but_keeps_the_file(tmp_path: Path) -> None:
    http, service, store, published = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    _events(http, sid)
    _wait_idle(service, sid)
    assert http.post(f"/v1/sessions/{sid}/close").status_code == 204
    assert sid not in service.sessions and published[-1] == []
    assert store.load(sid).messages  # still saved


def test_a_body_without_a_length_is_still_capped(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]

    def chunks() -> Iterator[bytes]:
        for _ in range(20):
            yield b"x" * 100_000

    reply = http.post(f"/v1/sessions/{sid}/messages", content=chunks())
    assert reply.status_code == 400 and "limited" in reply.json()["error"]["message"]


def test_dead_cli_cannot_authorize_a_new_folder_access(tmp_path: Path) -> None:
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from xllama_remote.daemon import folder_grant

    # Use the same isolated config root as the parent. Exit without unwinding
    # the context manager, leaving its database behind as a crashed CLI would.
    script = """
import os, sys
from pathlib import Path
from xllama_remote.daemon import auth, folder_grant
root = Path(sys.argv[1])
auth.default_path = lambda: root / "daemon-token"
with folder_grant.hold("client", "sid", root):
    print("ready", flush=True)
    sys.stdin.readline()
    os._exit(0)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as cli:
        assert cli.stdout is not None and cli.stdin is not None
        assert cli.stdout.readline().strip() == "ready"
        try:
            assert folder_grant.active("client", "sid", tmp_path)
        finally:
            cli.stdin.close()
            cli.wait(timeout=5)
    with ThreadPoolExecutor(max_workers=4) as readers:
        checks = [readers.submit(folder_grant.active, "client", "sid", tmp_path) for _ in range(12)]
    assert not any(check.result() for check in checks)


def test_a_refused_update_does_not_keep_the_session(tmp_path: Path) -> None:
    """A PATCH refused as session_busy or turn_running gives the lease it took
    back, so another client is not locked out for the reconnect grace."""
    from xllama_remote.daemon.service import Conflict

    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    service.leases.pop(sid, None)  # nobody controls it: the grace ran out

    service._updating.add(sid)
    with pytest.raises(Conflict, match="being updated"):
        service.update(sid, "phone", {"language": "it"})
    service._updating.discard(sid)
    assert sid not in service.leases

    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5)
    service.leases.pop(sid, None)  # the turn goes on with its client gone
    with pytest.raises(Conflict, match="turn is running"):
        service.update(sid, "phone", {"language": "it"})
    assert sid not in service.leases
    console.gate.set()
    _wait_idle(service, sid)
    service.update(sid, "laptop", {"language": "it"})  # another client can take it


def test_listing_sessions_reads_the_files_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every session file is read: on the loop it would stall all SSE streams."""
    http, service, _, _ = _setup(tmp_path, Console())
    on_loop: list[bool] = []
    real = service.list_sessions

    def spy() -> list[dict[str, Any]]:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real()

    monkeypatch.setattr(service, "list_sessions", spy)
    assert http.get("/v1/sessions").status_code == 200
    assert on_loop == [False]

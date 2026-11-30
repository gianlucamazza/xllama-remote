# SPDX-License-Identifier: MIT
"""#68: the daemon closes sessions nobody has used for ``idle_close_s``."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import typer

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.support.clock import Clock
from tests.support.daemon import (
    Console,
    _events,
    _setup,
    _wait_idle,
    _wait_pending,
    _write_then_answer,
)
from xllama_remote.cli import daemon as daemon_cli
from xllama_remote.daemon.service import ANONYMOUS, Service

# Margins wide enough for a slow CI host: "not yet" is checked well inside
# the limit, "now" well past it.
LIMIT = 0.3


def _idle(service: Service, seconds: float = LIMIT, *, real_time: bool = False) -> Clock:
    """Close sessions idle for ``seconds``; the service's clock moves only
    when the test says so, unless ``real_time`` (the daemon's own loop)."""
    clock = Clock()
    if not real_time:
        service.clock = clock
    service.idle_close_s = seconds
    service.reconnect_grace_s = 0.01  # the poster's controller grace ends at once
    return clock


def _chat(http: object, service: Service) -> str:
    sid = str(http.post("/v1/sessions", json={"tools": "none"}).json()["id"])
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    assert [e["type"] for _, e in _events(http, sid)][-1] == "done"
    _wait_idle(service, sid)
    return sid


def test_an_idle_session_is_closed_and_reopens_on_the_next_message(tmp_path: Path) -> None:
    http, service, store, published = _setup(tmp_path, Console())
    clock = _idle(service)
    sid = _chat(http, service)
    assert sid in service.sessions and published[-1] == [sid]
    closed: list[str] = []
    service.sessions[sid].close = lambda: closed.append(sid)  # stops its MCP servers
    writes = len(published)
    clock.advance(2 * LIMIT)
    assert service.close_idle() == [sid]
    assert sid not in service.sessions and published[-1] == [] and closed == [sid]
    assert len(published) == writes + 1
    assert sid not in service.leases
    assert store.load(sid).messages  # the file stays
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "again"})
    assert [e["type"] for _, e in _events(http, sid)][-1] == "done"
    assert sid in service.sessions


def test_a_session_used_within_the_limit_stays_open(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    _idle(service, seconds=60)
    sid = _chat(http, service)
    time.sleep(0.05)
    assert service.close_idle() == [] and sid in service.sessions


def test_a_session_with_a_controller_is_never_closed(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    clock = _idle(service)
    sid = _chat(http, service)
    service.attach(sid, ANONYMOUS)  # the poster opens its event stream
    clock.advance(2 * LIMIT)
    assert service.close_idle() == [] and sid in service.sessions
    service.detach(sid, ANONYMOUS)  # the grace starts now: idle counts from its end
    time.sleep(0.03)
    assert service.close_idle() == []
    clock.advance(2 * LIMIT)
    assert service.close_idle() == [sid]


def test_a_turn_with_the_console_is_never_closed(tmp_path: Path) -> None:
    # Running, no approval: the reply is held at the console.
    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console)
    clock = service.clock = Clock()
    service.idle_close_s = LIMIT
    sid = str(http.post("/v1/sessions", json={"tools": "none"}).json()["id"])
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    while not console.requests:
        time.sleep(0.01)
    service.leases[sid].held_until = 0.0  # the poster's grace over: only the turn holds it
    clock.advance(2 * LIMIT)
    assert service.sessions[sid].pending is None and service.sessions[sid].running
    assert service.close_idle() == [] and sid in service.sessions
    console.gate.set()
    _wait_idle(service, sid)


def test_a_turn_waiting_for_an_approval_is_never_closed(tmp_path: Path) -> None:
    # A turn waiting for an approval, with nobody reading it. The reconnect
    # grace stays long, so the approval is still waiting.
    work = tmp_path / "work"
    work.mkdir()
    http, service, _, _ = _setup(tmp_path, _write_then_answer())
    clock = service.clock = Clock()
    service.idle_close_s = LIMIT
    sid = str(http.post("/v1/sessions", json={"tools": "edit", "cwd": str(work)}).json()["id"])
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    approval = _wait_pending(service, sid)
    service.leases[sid].held_until = 0.0  # the poster's grace over: only the turn holds it
    clock.advance(2 * LIMIT)
    assert service.close_idle() == [] and sid in service.sessions
    service.answer(sid, approval, allow=False)
    _wait_idle(service, sid)


def test_a_session_warming_up_is_never_closed(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    clock = _idle(service)
    sid = _chat(http, service)
    clock.advance(2 * LIMIT)
    service.gate.bind(sid)  # as a warm-up's thread does (_warm_setup)
    try:
        with service.gate.hold():  # its request is at the console
            assert service.close_idle() == [] and sid in service.sessions
    finally:
        service.gate.unbind()
    assert service.close_idle() == [sid]


def test_zero_never_closes(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    clock = service.clock = Clock()
    sid = _chat(http, service)
    service.reconnect_grace_s = 0.01
    clock.advance(2 * LIMIT)
    assert service.idle_close_s == 0 and service.idle_check_s == 0
    assert service.close_idle() == [] and sid in service.sessions


def test_the_check_runs_at_a_quarter_of_the_limit_and_at_least_every_minute(tmp_path: Path) -> None:
    _, service, _, _ = _setup(tmp_path, Console())
    service.idle_close_s = 1800
    assert service.idle_check_s == 60
    service.idle_close_s = 40
    assert service.idle_check_s == 10
    with pytest.raises(ValueError, match="idle_close_s"):
        Service(service.store, service.open_runtime, trusted=service.trusted, idle_close_s=-1)


def test_the_daemon_checks_while_it_runs(tmp_path: Path) -> None:
    http, service, _, published = _setup(tmp_path, Console())
    _idle(service, seconds=0.2, real_time=True)  # checked every 0.05 s
    with http:  # runs the app's lifespan, as uvicorn does
        sid = _chat(http, service)
        deadline = time.monotonic() + 5
        while sid in service.sessions and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sid not in service.sessions and published[-1] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 1800.0),
        ("idle_close_s = 0", 0.0),
        ("idle_close_s = 60", 60.0),
        ("idle_close_s = 600", 600.0),
    ],
)
def test_the_setting(isolated_config: Path, text: str, expected: float) -> None:
    isolated_config.write_text(f"[daemon]\n{text}\n")
    assert daemon_cli._idle_close() == expected


@pytest.mark.parametrize("bad", ["-1", "true", '"30m"', "604801", "5", "59.9"])
def test_a_bad_setting_is_refused(isolated_config: Path, bad: str) -> None:
    isolated_config.write_text(f"[daemon]\nidle_close_s = {bad}\n")
    with pytest.raises(typer.Exit):
        daemon_cli._idle_close()

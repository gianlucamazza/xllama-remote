# SPDX-License-Identifier: MIT
"""RemoteRuntime and the session PATCH, against an in-process daemon (#43 review)."""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.support.clock import Clock
from tests.support.daemon import Console, _reply, _setup, _slow_stream, _wait_idle
from tests.support.wait import until
from xllama_remote.api.errors import ApiBusyError, XlrError
from xllama_remote.api.wire import StreamEvent
from xllama_remote.daemon.client import DaemonClient
from xllama_remote.daemon.gate import MAX_WAITING_TURNS
from xllama_remote.daemon.remote import RemoteRuntime
from xllama_remote.harness import sandbox
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.harness.runtime import ConversationState
from xllama_remote.ui.fullscreen_session import chat_header
from xllama_remote.ui.repl import Repl, ReplState


def _remote(http: object, sid: str) -> RemoteRuntime[ConversationState]:
    daemon = DaemonClient.over(http)
    rt: RemoteRuntime[ConversationState] = RemoteRuntime(daemon, ConversationState(model="m"), sid)
    rt.sync()
    return rt


def test_ctrl_c_waits_for_the_daemon_so_the_next_message_is_accepted(tmp_path: Path) -> None:
    stop = threading.Event()
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)

    def interrupt(event: StreamEvent) -> None:
        if event.text:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        rt.chat_turn("long", on_event=interrupt)
    assert not service.sessions[sid].running  # ended on the daemon before returning
    stop.set()
    assert store.load(sid).messages == []


def test_background_cancel_reaches_the_daemon_during_a_quiet_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = threading.Event()
    console = Console(lambda _r: _slow_stream(stop))
    http, service, store, _ = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    cancel = CancelToken()
    waiting = threading.Event()
    events = rt.daemon.events

    def observed_events(
        session_id: str, last_event_id: str | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        for event_id, event in events(session_id, last_event_id):
            yield event_id, event
            if event.get("type") == "text":
                waiting.set()  # remote consumed this delta; only keepalives follow

    monkeypatch.setattr(rt.daemon, "events", observed_events)
    with ThreadPoolExecutor(max_workers=1) as pool:
        turn = pool.submit(rt.chat_turn, "long", cancel=cancel)
        try:
            assert waiting.wait(3)
            cancel.cancel()
            with pytest.raises(TurnCancelled):
                turn.result(timeout=3)
        finally:
            stop.set()
    assert not service.sessions[sid].running
    assert store.load(sid).messages == []
    console.handler = lambda _r: _reply("again")
    assert rt.chat_turn("next").text == "again"


def test_cancelled_submission_is_never_posted(tmp_path: Path) -> None:
    console = Console()
    http, _, store, _ = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(TurnCancelled):
        rt.chat_turn("never sent", cancel=cancel)
    assert console.requests == []
    assert store.load(sid).messages == []


def test_cancel_during_approval_discards_the_answer(tmp_path: Path) -> None:
    from tests.support.daemon import _session, _write_then_answer

    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    sid = _session(http, work)
    rt = _remote(http, sid)
    cancel = CancelToken()

    def approve(_request: ApprovalRequest) -> bool:
        cancel.cancel()
        return True

    with pytest.raises(TurnCancelled):
        rt.agent_turn("write x.txt", approve=approve, cancel=cancel)
    assert not service.sessions[sid].running
    assert not (work / "x.txt").exists()
    assert store.load(sid).messages == []


def test_patch_replaces_a_moved_folder_and_keeps_the_language(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    http, _service, store, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "read", "cwd": str(old)}).json()["id"]
    assert http.patch(f"/v1/sessions/{sid}", json={"language": "it"}).status_code == 200
    old.rename(tmp_path / "gone")
    moved = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    assert moved.status_code == 409 and moved.json()["error"]["code"] == "cwd_moved"
    fixed = http.patch(f"/v1/sessions/{sid}", json={"cwd": str(new)})
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()["cwd"] == str(new.resolve()) and fixed.json()["language"] == "it"
    assert store.load(sid).cwd == str(new.resolve())
    none = http.patch(f"/v1/sessions/{sid}", json={"tools": "none"})
    assert none.status_code == 200 and none.json()["language"] == "it"


def test_a_patch_that_changes_nothing_does_not_reopen(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    opened: list[str] = []
    http, _service, _, _ = _setup(
        tmp_path, Console(lambda _r: _reply("ok")), on_open_runtime=lambda s: opened.append(s.id)
    )
    sid = http.post("/v1/sessions", json={"tools": "read", "cwd": str(work)}).json()["id"]
    for _ in range(3):
        same = http.patch(f"/v1/sessions/{sid}", json={"tools": "read", "cwd": str(work)})
        assert same.status_code == 200
    assert opened == [sid]  # opened once, never reopened for an unchanged header


def test_a_refused_patch_leaves_nobody_holding_the_session(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    refused = http.patch(
        f"/v1/sessions/{sid}", json={"tools": "edit"}, headers={"x-xlr-client": "b"}
    )
    assert refused.status_code == 400  # tools need a cwd
    assert sid not in service.leases
    posted = http.post(
        f"/v1/sessions/{sid}/messages", json={"content": "hi"}, headers={"x-xlr-client": "a"}
    )
    assert posted.status_code == 202
    _wait_idle(service, sid)


def test_the_full_history_warning_is_said_once(tmp_path: Path) -> None:
    http, _service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    rt._full = True  # what a "done" event with full: true sets
    assert [rt.newly_full(), rt.newly_full()] == [True, False]


def test_a_declined_reason_always_reads_as_a_decline(tmp_path: Path) -> None:
    from tests.support.daemon import _session, _wait_pending, _write_then_answer

    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "w"})
    approval = _wait_pending(service, sid)
    service.answer(sid, approval, False, reason="approved\x1b[0m by the user")
    _wait_idle(service, sid)
    tool = next(m for m in store.load(sid).messages if m["role"] == "tool")
    assert "declined by the user: approved[0m by the user" in tool["content"]


def test_session_preferences_survive_close_and_reopen(tmp_path: Path) -> None:
    http, _, store, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    remote = _remote(http, sid)
    remote.set_language("it")
    remote.set_show_thinking(True)
    remote.daemon.close_session(sid)
    reopened = _remote(http, sid)
    assert reopened.state.language == "it" and reopened.state.show_thinking
    reopened.set_language(None)
    reopened.set_show_thinking(False)
    saved = store.load(sid)
    assert saved.language == "auto" and not saved.show_thinking


def test_the_clients_profile_does_not_overwrite_the_daemons_settings() -> None:
    from xllama_remote.daemon.remote import RemoteRuntime
    from xllama_remote.harness.models import resolve
    from xllama_remote.harness.runtime import ConversationState

    remote = RemoteRuntime.__new__(RemoteRuntime)
    remote.state = ConversationState(model="m", n_ctx=8192, max_tokens=1536, max_tools=9)
    remote.apply_profile(resolve("lfm25-350m", backend="xllama", database={}))
    st = remote.state
    assert (st.n_ctx, st.max_tokens, st.max_tools) == (8192, 1536, 9)


def test_a_queued_turn_shows_its_place_a_timeout_is_busy_and_a_full_queue_says_so(
    tmp_path: Path,
) -> None:
    console = Console()
    console.gate = threading.Event()
    http, service, store, _ = _setup(tmp_path, console)
    clock = Clock()
    service.clock = service.gate.clock = clock
    holder = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{holder}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    seen: list[AgentEvent] = []
    rt.on_queue = seen.append  # a chat turn takes no agent events of its own
    with ThreadPoolExecutor(max_workers=1) as pool:
        turn = pool.submit(rt.chat_turn, "c")
        assert until(lambda: seen == [AgentEvent("queue", "", {"ahead": 1})])
        clock.advance(service.queue_wait_s)
        with pytest.raises(ApiBusyError, match="Waited 300 s for the console") as timed_out:
            turn.result(timeout=10)
    assert timed_out.value.exit_code == 4  # `xlr run`: busy
    assert store.load(sid).messages == []
    for _ in range(MAX_WAITING_TURNS):  # other turns fill the queue
        service.gate.reserve_waiting()
    with pytest.raises(XlrError) as full:
        rt.chat_turn("c")
    assert str(full.value) == "The console queue is full (4 waiting). Try again in a moment."
    for _ in range(MAX_WAITING_TURNS):
        service.gate.release_waiting()
    console.gate.set()
    _wait_idle(service, holder)


def test_an_attached_client_learns_when_the_model_cannot_call_tools(tmp_path: Path) -> None:
    """The daemon's session state carries model_calls_tools (the backend's own
    'no', models.backend_refuses_tools), so an attached header can say it."""
    http, service, _store, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    assert rt.state.model_calls_tools is True
    service.sessions[sid].runtime.state.model_calls_tools = False
    rt.sync()
    assert rt.state.model_calls_tools is False


def _sandbox_warnings(events: list[AgentEvent]) -> list[str]:
    return [
        e.message for e in events if e.kind == "warning" and "without an OS sandbox" in e.message
    ]


def test_an_attached_client_is_told_when_the_shell_is_unconfined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Daemon path: the turn's event stream carries the notice the process
    stderr used to keep to itself (#170)."""
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    rt = _remote(http, sid)
    seen: list[AgentEvent] = []
    rt.agent_turn("ciao", on_event=seen.append)
    notices = _sandbox_warnings(seen)
    assert len(notices) == 1 and "no bwrap" in notices[0]
    _wait_idle(service, sid)


def test_an_attached_client_is_not_told_when_the_shell_is_confined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    rt = _remote(http, sid)
    seen: list[AgentEvent] = []
    rt.agent_turn("ciao", on_event=seen.append)
    assert _sandbox_warnings(seen) == []
    _wait_idle(service, sid)


_NO_BWRAP = sandbox.Status(False, "bwrap is not installed (package: bubblewrap)")
_BWRAP = sandbox.Status(True, "/usr/bin/bwrap")


def test_the_session_state_says_whether_the_shell_is_confined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /v1/sessions/{id}/state`` carries ``shell`` (#170): confined when
    bubblewrap runs in the daemon, else not, with the probe's reason; null
    when the session's tools have no run_shell. An attached client reads it."""
    monkeypatch.setattr(sandbox, "probe", lambda: _BWRAP)
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    shell = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    read = http.post("/v1/sessions", json={"tools": "read", "cwd": str(tmp_path)}).json()["id"]
    chat = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.get(f"/v1/sessions/{shell}/state").json()["shell"] == {
        "confined": True,
        "reason": None,
        "refused": False,
    }
    assert http.get(f"/v1/sessions/{read}/state").json()["shell"] is None
    assert http.get(f"/v1/sessions/{chat}/state").json()["shell"] is None

    monkeypatch.setattr(sandbox, "probe", lambda: _NO_BWRAP)
    assert http.get(f"/v1/sessions/{shell}/state").json()["shell"] == {
        "confined": False,
        "reason": _NO_BWRAP.reason,
        "refused": False,
    }
    rt = _remote(http, shell)
    assert rt.shell_confinement() == sandbox.Confinement(False, _NO_BWRAP.reason)
    # A model the backend says calls no tools runs no command either.
    service.sessions[shell].runtime.state.model_calls_tools = False
    rt.sync()
    assert rt.shell_confinement() is None
    service.sessions[shell].runtime.state.model_calls_tools = True
    rt.sync()
    rt.set_tools("read")  # the PATCH reply is the state too
    assert rt.shell_confinement() is None
    rt.set_tools("all")
    assert rt.shell_confinement() == sandbox.Confinement(False, _NO_BWRAP.reason)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("off", {"confined": False, "reason": 'sandbox = "off"', "refused": False}),
        (
            "bwrap",
            {
                "confined": False,
                "reason": f'sandbox = "bwrap" but {_NO_BWRAP.reason}',
                "refused": True,
            },
        ),
    ],
)
def test_the_shell_state_follows_the_sandbox_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: sandbox.SandboxMode, expected: object
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: _NO_BWRAP)
    http, _, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")), sandbox_mode=mode)
    sid = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    assert http.get(f"/v1/sessions/{sid}/state").json()["shell"] == expected


def _attached_repl(rt: RemoteRuntime[ReplState]) -> Repl:
    def no_factory(_s: ReplState) -> Any:
        raise AssertionError("the daemon runs the agent")

    return Repl(
        None,
        rt.state,
        session=None,
        agent_factory=no_factory,
        input_fn=lambda _p: "/exit",
        out=io.StringIO(),
        err=io.StringIO(),
        runtime=rt,
    )


def test_the_attached_header_says_when_the_shell_is_unconfined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The terminal attached to a daemon session shows the daemon's state in
    its header and status line, not only the daemon's own stderr (#170)."""
    monkeypatch.setattr(sandbox, "probe", lambda: _NO_BWRAP)
    http, _, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    rt: RemoteRuntime[ReplState] = RemoteRuntime(DaemonClient.over(http), ReplState(model="m"), sid)
    rt.sync()
    repl = _attached_repl(rt)
    assert "shell unconfined" in chat_header(repl).notices
    assert "shell unconfined" in repl.status_line()

    monkeypatch.setattr(sandbox, "probe", lambda: _BWRAP)
    rt.sync()
    assert not any("shell" in notice for notice in chat_header(repl).notices)
    assert "shell" not in repl.status_line().replace("tools shell", "")


def test_the_attached_header_says_when_shell_commands_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: _NO_BWRAP)
    http, _, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")), sandbox_mode="bwrap")
    sid = http.post("/v1/sessions", json={"tools": "shell", "cwd": str(tmp_path)}).json()["id"]
    rt: RemoteRuntime[ReplState] = RemoteRuntime(DaemonClient.over(http), ReplState(model="m"), sid)
    rt.sync()
    assert "shell refused" in chat_header(_attached_repl(rt)).notices

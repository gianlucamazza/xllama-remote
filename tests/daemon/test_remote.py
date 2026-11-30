# SPDX-License-Identifier: MIT
"""RemoteRuntime and the session PATCH, against an in-process daemon (#43 review)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.daemon.test_sessions import Console, _reply, _setup, _slow_stream, _wait_idle  # noqa: E402
from xllama_remote.api.wire import StreamEvent  # noqa: E402
from xllama_remote.daemon.client import DaemonClient  # noqa: E402
from xllama_remote.daemon.remote import RemoteRuntime  # noqa: E402
from xllama_remote.harness.cancel import CancelToken, TurnCancelled  # noqa: E402
from xllama_remote.harness.permissions import ApprovalRequest  # noqa: E402
from xllama_remote.harness.runtime import ConversationState  # noqa: E402


def _remote(http: object, sid: str) -> RemoteRuntime[ConversationState]:
    daemon = DaemonClient.over(http)  # type: ignore[arg-type]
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
    from tests.daemon.test_approvals import _session, _write_then_answer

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
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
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
    http, service, _, _ = _setup(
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
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _reply("ok")))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    rt = _remote(http, sid)
    rt._full = True  # what a "done" event with full: true sets
    assert [rt.newly_full(), rt.newly_full()] == [True, False]


def test_a_declined_reason_always_reads_as_a_decline(tmp_path: Path) -> None:
    from tests.daemon.test_approvals import _session, _wait_pending, _write_then_answer

    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "w"})
    approval = _wait_pending(service, sid)
    service.answer(sid, approval, False, reason="approved\x1b[0m by the user")
    _wait_idle(service, sid)
    tool = [m for m in store.load(sid).messages if m["role"] == "tool"][0]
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

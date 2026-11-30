# SPDX-License-Identifier: MIT
"""Tool approvals routed to the client (#42), against a scripted console."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from tests.support.daemon import (
    Console,
    Reader,
    _events,
    _propose,
    _reply,
    _session,
    _setup,
    _wait_idle,
    _wait_pending,
    _write_then_answer,
)

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.support.sse import _chunk, _sse
from xllama_remote.daemon.service import Service
from xllama_remote.harness.hooks import HookSpec


@pytest.mark.parametrize("allow", [True, False])
def test_the_client_allows_or_declines_a_write(tmp_path: Path, allow: bool) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    reader = Reader(http, sid)
    approval = _wait_pending(service, sid)
    answered = http.post(f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": allow})
    assert answered.status_code == 204
    events = [e for _, e in reader.join()]
    asked = next(e for e in events if e["type"] == "approval")
    assert (asked["approval"], asked["tool"]) == (approval, "write_file")
    assert "x.txt" in asked["summary"] and asked["timeout_s"] == 300
    resolved = next(e for e in events if e["type"] == "approval_resolved")
    assert resolved["allow"] is allow
    assert (work / "x.txt").exists() is allow
    kinds = [e["type"] for e in events]
    assert ("tool_result" if allow else "denied") in kinds and kinds[-1] == "done"
    if not allow:
        tool = next(m for m in store.load(sid).messages if m["role"] == "tool")
        assert "declined by the user" in tool["content"]
    # The same approval cannot be answered twice; an unknown one is 404.
    again = http.post(f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": True})
    assert again.status_code == 409 and again.json()["error"]["code"] == "approval_resolved"
    unknown = http.post(f"/v1/sessions/{sid}/approvals/nope", json={"allow": True})
    assert unknown.status_code == 404
    bad = http.post(f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": "yes"})
    assert bad.status_code == 400


def test_with_no_client_reading_the_approval_is_denied_after_the_grace(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    service.reconnect_grace_s = 0.3
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    _wait_pending(service, sid)
    _wait_idle(service, sid)  # nobody subscribes
    assert not (work / "x.txt").exists()
    tool = next(m for m in store.load(sid).messages if m["role"] == "tool")
    assert "no client connected" in tool["content"]


def test_an_unanswered_approval_times_out(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, _store, _ = _setup(tmp_path, _write_then_answer())
    service.approval_timeout_s = 0.4
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    events = [e for _, e in _events(http, sid)]  # connected, but never answers
    resolved = next(e for e in events if e["type"] == "approval_resolved")
    assert resolved == {
        "type": "approval_resolved",
        "approval": resolved["approval"],
        "allow": False,
        "reason": "no answer within 0.4 s",
    }
    assert not (work / "x.txt").exists() and events[-1]["type"] == "done"
    _wait_idle(service, sid)


def test_a_reconnect_within_the_grace_sees_the_question_again(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, _, _ = _setup(tmp_path, _write_then_answer())
    service.reconnect_grace_s = 5
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    approval = _wait_pending(service, sid)
    log = service.log_of(sid)
    assert log is not None
    asked_id = next(e["id"] for e in log.events if e["type"] == "approval")
    # The phone lost Wi-Fi after reading the question; it comes back with
    # Last-Event-ID at that event and must still be shown the question.
    reader = Reader(http, sid, **{"last-event-id": asked_id})
    for _ in range(200):
        if log.readers:
            break
        time.sleep(0.01)
    http.post(f"/v1/sessions/{sid}/approvals/{approval}", json={"allow": True})
    events = reader.join()
    assert events[0][0] == asked_id  # re-sent first, with its own id
    assert events[0][1]["type"] == "approval" and events[0][1]["approval"] == approval
    assert (work / "x.txt").exists()


def test_cancel_ends_a_waiting_approval_at_once(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, store, _ = _setup(tmp_path, _write_then_answer())
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    reader = Reader(http, sid)
    _wait_pending(service, sid)
    start = time.monotonic()
    assert http.post(f"/v1/sessions/{sid}/cancel").status_code == 202
    kinds = [e["type"] for _, e in reader.join()]
    assert time.monotonic() - start < 3
    assert kinds[-1] == "cancelled" and "approval_resolved" in kinds
    assert not (work / "x.txt").exists() and store.load(sid).messages == []


def test_a_read_only_tool_needs_no_approval(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("42\n")
    replies = iter([_propose("read_file", {"path": "notes.txt"}), _reply("it says 42")])
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: next(replies)))
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "read notes.txt"})
    kinds = [e["type"] for _, e in _events(http, sid)]
    assert "approval" not in kinds and "tool_result" in kinds and kinds[-1] == "done"
    _wait_idle(service, sid)


def test_a_hook_runs_in_the_session_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # #67: not in the folder the daemon was started in.
    work, started = tmp_path / "work", tmp_path / "started"
    work.mkdir()
    started.mkdir()
    monkeypatch.chdir(started)  # where `xlr daemon start` ran
    (work / "notes.txt").write_text("42\n")
    py = sys.executable
    hook = HookSpec("pre_tool", f"{py} -c \"import os; open('seen', 'w').write(os.getcwd())\"")
    replies = iter([_propose("read_file", {"path": "notes.txt"}), _reply("it says 42")])
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: next(replies)), hooks=[hook])
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "read notes.txt"})
    assert [e["type"] for _, e in _events(http, sid)][-1] == "done"
    _wait_idle(service, sid)
    assert (work / "seen").read_text() == str(work.resolve())
    assert not (started / "seen").exists()


def _writes(*names: str) -> Console:
    calls = [
        {
            "index": i,
            "id": f"c{i}",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json.dumps({"path": n, "content": "x"}),
            },
        }
        for i, n in enumerate(names)
    ]
    first = _sse(_chunk({"tool_calls": calls}, finish="tool_calls"), "data: [DONE]\n\n")
    replies = iter([first, _reply("ok")])
    return Console(lambda _r: next(replies))


def test_an_allow_followed_by_a_cancel_never_runs_the_tool(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    for _ in range(10):
        http, service, store, _ = _setup(tmp_path, _write_then_answer())
        sid = _session(http, work)
        http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
        approval = _wait_pending(service, sid)
        service.answer(sid, approval, True)
        service.cancel(sid)  # right after the allow, before the write can happen
        _wait_idle(service, sid)
        assert not (work / "x.txt").exists()
        log = service.log_of(sid)
        assert log is not None and log.events[-1]["type"] == "cancelled"
        assert store.load(sid).messages == []


def test_the_grace_runs_from_when_the_last_reader_left(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, _, _ = _setup(tmp_path, _writes("a.txt", "b.txt", "c.txt"))
    service.reconnect_grace_s = 1.0
    sid = _session(http, work)
    start = time.monotonic()
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write three files"})
    _wait_idle(service, sid)  # nobody ever reads: one grace in all, not one per question
    assert time.monotonic() - start < 2.5  # one grace (1 s) and margin; per question it is 3 s
    log = service.log_of(sid)
    assert log is not None
    reasons = [e["reason"] for e in log.events if e["type"] == "approval_resolved"]
    assert reasons == ["no client connected to answer"] * 3
    assert not list(work.iterdir())


def test_after_a_timeout_the_rest_of_the_turn_is_denied_at_once(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    http, service, _, _ = _setup(tmp_path, _writes("a.txt", "b.txt"))
    service.approval_timeout_s = 0.3
    sid = _session(http, work)
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write two files"})
    events = [e for _, e in _events(http, sid)]  # a silent reader
    asked = [e for e in events if e["type"] == "approval"]
    reasons = [e["reason"] for e in events if e["type"] == "approval_resolved"]
    assert len(asked) == 1 and "expires_at" in asked[0]
    assert "no answer within 0.3 s" in reasons[0]
    denied = [e["message"] for e in events if e["type"] == "denied"]
    assert any("an earlier approval in this turn went unanswered" in m for m in denied)
    assert not list(work.iterdir())
    _wait_idle(service, sid)


def test_the_approval_settings_must_be_positive(tmp_path: Path) -> None:
    from xllama_remote.harness.sessions import SessionStore

    with pytest.raises(ValueError):
        Service(
            SessionStore(tmp_path),
            lambda s: (None, None),
            trusted=lambda p: True,
            reconnect_grace_s=0,
        )


def test_temporary_folder_grant_expires_during_approval(tmp_path: Path) -> None:
    from xllama_remote.daemon import folder_grant

    work = tmp_path / "project"
    work.mkdir()
    http, service, _, _ = _setup(tmp_path, _write_then_answer(), trusted=False)
    http.headers["x-xlr-client"] = "controller"
    sid = http.post("/v1/sessions", json={"tools": "none", "cwd": str(work)}).json()["id"]
    url = f"/v1/sessions/{sid}"
    with folder_grant.hold("controller", sid, work):
        assert not folder_grant.active("other", sid, work)
        assert not folder_grant.active("controller", sid + "2", work)
        assert not folder_grant.active("controller", sid, tmp_path)
        assert http.patch(url, json={"tools": "edit"}).status_code == 200
        assert http.post(url + "/messages", json={"content": "write x"}).status_code == 202
        pending = _wait_pending(service, sid)
    assert http.post(url + "/approvals/" + pending, json={"allow": True}).status_code == 204
    events = [e for _, e in _events(http, sid)]
    assert events[-1]["type"] == "error" and "trusted folder" in events[-1]["message"]
    assert not (work / "x.txt").exists()
    assert http.get(url + "/state").json()["error"]["code"] == "untrusted_cwd"

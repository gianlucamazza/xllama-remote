# SPDX-License-Identifier: MIT
"""Sessions (JSONL) and the client-side context budget."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from xllama_remote.api.errors import XlrError
from xllama_remote.harness.context import ELIDED, estimate_tokens, fit, reply_reserve, truncate_text
from xllama_remote.harness.sessions import SessionStore


def test_session_roundtrip_and_latest(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    a = store.create("lfm25-350m")
    a.append({"role": "user", "content": "first   question"})
    a.append({"role": "assistant", "content": "answer"})
    b = store.create()
    b.append({"role": "user", "content": "second"})
    os.utime(a.path, (1, 1))
    loaded = store.load(a.id)
    assert loaded.model == "lfm25-350m"
    assert [m["content"] for m in loaded.messages] == ["first   question", "answer"]
    assert loaded.title == "first question"
    latest = store.latest()
    assert latest is not None and latest.id == b.id
    assert [s.id for s in store.list()] == [b.id, a.id]
    store.delete(a.id)
    assert [s.id for s in store.list()] == [b.id]


def test_session_rewrite_and_torn_line(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    s = store.create()
    s.append({"role": "user", "content": "x"})
    with s.path.open("a") as fh:
        fh.write('{"type": "message", "mess')
    s = store.load(s.id)
    assert len(s.messages) == 1
    s.rewrite([{"role": "user", "content": "y"}])
    assert [m["content"] for m in store.load(s.id).messages] == ["y"]


@pytest.mark.parametrize("session_id", ["../etc", "bad\0id"])
def test_session_id_is_validated(tmp_path: Path, session_id: str) -> None:
    with pytest.raises(XlrError, match="Invalid session id"):
        SessionStore(tmp_path).load(session_id)


def test_truncate_keeps_head_and_tail() -> None:
    text = "A" * 1000 + "B" * 1000
    out = truncate_text(text, 300)
    assert out.startswith("A" * 200) and out.endswith("B" * 100)
    assert "chars truncated" in out


def _turn(i: int) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": f"question {i} " + "x" * 300},
        {"role": "assistant", "content": f"answer {i} " + "y" * 300},
    ]


def test_fit_drops_oldest_but_keeps_system_and_last_user() -> None:
    msgs: list[dict[str, object]] = [{"role": "system", "content": "sys"}]
    for i in range(20):
        msgs += _turn(i)
    msgs.append({"role": "user", "content": "final"})
    out = fit(msgs, n_ctx=2048, reserve=reply_reserve(512))
    assert out[0]["content"] == "sys"
    assert out[-1]["content"] == "final"
    assert estimate_tokens(out) <= 2048 - 513
    assert len(out) < len(msgs)


def test_fit_drops_tool_group_atomically_and_elides_old_results() -> None:
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ],
    }
    msgs: list[dict[str, object]] = [{"role": "user", "content": "old task " + "z" * 2000}, call]
    msgs.append({"role": "tool", "tool_call_id": "c1", "content": "r" * 5000})
    for i in range(4):
        msgs.append({"role": "tool", "tool_call_id": "c1", "content": f"more {i}"})
    msgs.append({"role": "user", "content": "now"})
    out = fit(msgs, n_ctx=600, reserve=251)
    # No orphaned tool message may lead the history.
    roles = [m["role"] for m in out]
    assert roles[0] != "tool"
    assert out[-1]["content"] == "now"
    loose = fit(msgs, n_ctx=100000, reserve=0)
    assert loose[2]["content"] != "r" * 5000  # truncated
    mid = fit(msgs, n_ctx=1400, reserve=251)
    assert any(m.get("content") == ELIDED for m in mid) or len(mid) < len(msgs)


def test_fit_keeps_the_current_turns_environment_block() -> None:
    from xllama_remote.harness import environment

    block = environment.message(None)
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        ],
    }
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "old " * 200},
        {"role": "assistant", "content": "old answer"},
        block,
        {"role": "user", "content": "task"},
        call,
        {"role": "tool", "tool_call_id": "1", "content": "r" * 1400},
    ]
    out = fit(messages, n_ctx=1000, reserve=500)
    assert block in out and out.index(block) == 1  # older turn dropped, block kept


@pytest.mark.parametrize("failure", [OSError("disk full"), KeyboardInterrupt()])
def test_session_commit_failure_keeps_previous_file_and_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    store = SessionStore(tmp_path)
    session = store.create("first-model")
    session.append({"role": "user", "content": "first"})
    previous = session.path.read_bytes()

    def fail_replace(*_args: object) -> None:
        raise failure

    monkeypatch.setattr(os, "replace", fail_replace)
    error = KeyboardInterrupt if isinstance(failure, KeyboardInterrupt) else XlrError
    with pytest.raises(error):
        session.rewrite([{"role": "assistant", "content": "second"}])
    assert session.path.read_bytes() == previous
    assert session.messages == [{"role": "user", "content": "first"}]
    assert session.model == "first-model"
    assert set(tmp_path.iterdir()) == {session.path, tmp_path / ".sessions.lock"}


def test_stale_session_cannot_overwrite_changes_or_recreate_deleted_file(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.create()
    stale = store.load(first.id)
    first.append({"role": "user", "content": "first"})
    with pytest.raises(XlrError, match="reopen"):
        stale.rewrite([])
    assert store.load(first.id).messages == first.messages

    store.delete(first.id)
    with pytest.raises(XlrError, match="reopen"):
        first.append({"role": "assistant", "content": "second"})
    assert not first.path.exists()


def test_other_process_writes_a_complete_batch_and_invalidates_open_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = store.create()
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from pathlib import Path
from xllama_remote.harness.sessions import SessionStore
session = SessionStore(Path(sys.argv[1])).load(sys.argv[2])
session.extend([
    {"role": "user", "content": "other process"},
    {"role": "assistant", "content": "complete batch"},
])
""",
            str(tmp_path),
            first.id,
        ],
        check=True,
        timeout=15,
    )
    with pytest.raises(XlrError, match="reopen"):
        first.check_current()
    assert [m["content"] for m in store.load(first.id).messages] == [
        "other process",
        "complete batch",
    ]


def test_appending_a_turn_keeps_the_file_prefix_and_delete_leaves_no_session_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path)
    session = store.create("old-model")
    prefix = session.path.read_bytes()

    def unexpected_replace(*_args: object) -> None:
        raise AssertionError("appending a turn should not replace the session file")

    monkeypatch.setattr(os, "replace", unexpected_replace)
    session.extend(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "reply"},
        ],
        model="effective-model",
    )
    assert session.path.read_bytes().startswith(prefix)
    assert len(session.path.read_bytes()[len(prefix) :].splitlines()) == 1
    assert store.load(session.id).model == "effective-model"

    store.delete(session.id)
    assert set(tmp_path.iterdir()) == {tmp_path / ".sessions.lock"}


def test_interrupted_append_ignores_a_whole_record_without_its_commit_newline(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    session.append({"role": "user", "content": "saved"})
    with session.path.open("ab") as file:
        file.write(b'{"type":"turn","messages":[{"role":"assistant","content":"uncommitted"}]}')

    reopened = store.load(session.id)
    assert [m["content"] for m in reopened.messages] == ["saved"]
    reopened.append({"role": "assistant", "content": "replacement"})
    assert [m["content"] for m in store.load(session.id).messages] == ["saved", "replacement"]


def test_failed_append_restores_the_previous_batch_and_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path)
    session = store.create("before")
    session.append({"role": "user", "content": "saved"})
    previous = session.path.read_bytes()
    fsync = os.fsync
    blocked = True

    def sync(fd: int) -> None:
        nonlocal blocked
        if blocked:
            blocked = False
            raise OSError("disk full")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    reply = {"role": "assistant", "content": "next"}
    with pytest.raises(XlrError, match="disk full"):
        session.extend([reply], model="after")
    assert session.path.read_bytes() == previous
    assert session.model == "before" and len(session.messages) == 1
    session.extend([reply], model="after")
    reopened = store.load(session.id)
    assert reopened.messages[-1] == reply and reopened.model == "after"


def test_legacy_message_without_final_newline_survives_append(tmp_path: Path) -> None:
    path = tmp_path / "legacy.jsonl"
    path.write_bytes(
        b'{"type":"session","id":"legacy","model":"old","created":1}\n'
        b'{"type":"message","message":{"role":"user","content":"legacy prompt"}}'
    )
    store = SessionStore(tmp_path)
    session = store.load("legacy")
    assert session.model == "old" and session.messages[0]["content"] == "legacy prompt"
    session.extend([{"role": "assistant", "content": "new reply"}], model="new")
    reopened = store.load("legacy")
    assert reopened.model == "new"
    assert [m["content"] for m in reopened.messages] == ["legacy prompt", "new reply"]


def test_estimate_counts_kept_reasoning() -> None:
    plain = [{"role": "assistant", "content": "ok"}]
    kept = [{"role": "assistant", "content": "ok", "reasoning_content": "x" * 300}]
    assert estimate_tokens(kept) - estimate_tokens(plain) == 100


def test_listing_does_not_wait_for_a_session_lock(tmp_path: Path) -> None:
    """A writer in another process (any session) must not block `sessions ls`/--pick."""
    import time

    store = SessionStore(tmp_path)
    busy = store.create("m")
    busy.extend([{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}])
    lock = tmp_path / ".sessions.lock"  # one lock for the whole store
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; from filelock import FileLock\n"
            f"with FileLock({str(lock)!r}):\n    print('held', flush=True); time.sleep(5)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        start = time.monotonic()
        items = store.list()
        assert time.monotonic() - start < 1.5  # the session lock times out after 2 s
    finally:
        holder.kill()
        holder.wait()
    assert [i.title for i in items] == ["first"] and items[0].messages == 2


def test_listing_skips_a_turn_still_being_written(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create("m")
    session.extend([{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}])
    with session.path.open("a", encoding="utf-8") as fh:
        fh.write('{"type": "turn", "messages": [{"role": "user", "content": "half')
    assert store.list()[0].messages == 2


def test_set_model_keeps_the_old_model_if_the_rewrite_fails(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create("a")
    other = store.load(session.id)
    other.extend([{"role": "user", "content": "x"}])  # someone else wrote it
    with pytest.raises(XlrError):
        session.set_model("b")
    assert session.model == "a"


def test_preferences_preserve_legacy_history_and_reject_stale_updates(tmp_path: Path) -> None:
    import json

    from xllama_remote.harness.sessions import SessionChanged

    (tmp_path / "legacy.jsonl").write_text(
        '{"type":"session","id":"legacy","created":1,"model":"m","future_field":42}\n'
        '{"type":"message","message":{"role":"user","content":"hello"}}\n'
    )
    store = SessionStore(tmp_path)
    session = store.load("legacy")
    stale = store.load("legacy")
    assert session.language is None and not session.show_thinking
    session.set_header(tools="none", language="auto", show_thinking=True)
    with pytest.raises(SessionChanged):
        stale.set_header(tools="edit", show_thinking=True)
    assert stale.tools is None and not stale.show_thinking
    header = json.loads(session.path.read_text().splitlines()[0])
    assert header["future_field"] == 42 and header["tools"] == "none"
    assert store.load("legacy").messages == [{"role": "user", "content": "hello"}]

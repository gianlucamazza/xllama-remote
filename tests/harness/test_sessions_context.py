# SPDX-License-Identifier: MIT
"""Sessions (JSONL) and the client-side context budget."""

from __future__ import annotations

import os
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
    assert len(store.load(s.id).messages) == 1
    s.rewrite([{"role": "user", "content": "y"}])
    assert [m["content"] for m in store.load(s.id).messages] == ["y"]


def test_session_id_is_validated(tmp_path: Path) -> None:
    with pytest.raises(XlrError):
        SessionStore(tmp_path).load("../etc")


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


def test_estimate_counts_kept_reasoning() -> None:
    plain = [{"role": "assistant", "content": "ok"}]
    kept = [{"role": "assistant", "content": "ok", "reasoning_content": "x" * 300}]
    assert estimate_tokens(kept) - estimate_tokens(plain) == 100

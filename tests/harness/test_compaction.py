# SPDX-License-Identifier: MIT
"""Summarising compaction and the REPL's /compact."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import compaction
from xllama_remote.harness.context import estimate_tokens, reply_reserve
from xllama_remote.ui.repl import Repl, ReplState

CHAT_URL = f"{BASE_URL}/chat/completions"
CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "read_file", "arguments": '{"path":"notes.txt"}'},
}
HISTORY: list[dict[str, Any]] = [
    {"role": "system", "content": "You are xlr."},
    {"role": "user", "content": "what is in notes.txt?"},
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "c1", "content": "1  banana, milk"},
    {"role": "assistant", "content": "Banana and milk."},
    {"role": "user", "content": "and bread?"},
    {"role": "assistant", "content": "No bread."},
]


def _reply(text: str, finish: str = "stop") -> httpx.Response:
    msg = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": finish}]})


def test_transcript_renders_tool_turns() -> None:
    text = compaction.transcript(HISTORY[1:5])
    assert text.splitlines() == [
        "User: what is in notes.txt?",
        'Assistant called read_file({"path":"notes.txt"})',
        "Tool result: 1  banana, milk",
        "Assistant: Banana and milk.",
    ]


def test_request_is_cut_from_the_oldest_side_to_fit() -> None:
    older = [{"role": "user", "content": f"turn {i} " + "x" * 300} for i in range(60)]
    messages = compaction.request(older, n_ctx=2048, max_tokens=300, language="it")
    assert estimate_tokens(messages) <= 2048 - reply_reserve(300)
    body = messages[1]["content"]
    assert "[earlier turns omitted]" in body and "turn 59" in body and "turn 0 " not in body
    assert body.endswith(compaction.PROMPT) and "Italian" in messages[0]["content"]


def test_one_long_line_is_cut_inside_instead_of_refused() -> None:
    older = [
        {"role": "user", "content": "summarize this"},
        {"role": "assistant", "content": "word " * 12_000 + "LAST"},  # 60k chars, no newline
    ]
    messages = compaction.request(older, n_ctx=4096, max_tokens=300, language=None)
    assert estimate_tokens(messages) <= 4096 - reply_reserve(300)
    body = messages[1]["content"]
    assert "[earlier turns omitted]" in body and "LAST" in body


@respx.mock
def test_compact_keeps_system_summary_and_latest_exchange() -> None:
    route = respx.post(CHAT_URL).mock(
        return_value=_reply("User asked about notes.txt: banana, milk.")
    )
    with XllamaClient(BASE_URL) as client:
        done = compaction.compact(client, HISTORY, model="m", n_ctx=2048)
    assert done.replaced == 4
    assert done.messages[0] == HISTORY[0]
    summary = compaction.SUMMARY_PREFIX + "User asked about notes.txt: banana, milk."
    assert done.messages[1] == {"role": "user", "content": summary + "\n\nand bread?"}
    assert done.messages[2:] == HISTORY[6:]
    roles = [m["role"] for m in done.messages]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False))  # alternating
    sent = json.loads(route.calls[0].request.content)
    assert "tools" not in sent and all(m["role"] in ("system", "user") for m in sent["messages"])


@respx.mock
def test_compact_refuses_without_older_turns_or_with_an_empty_summary() -> None:
    respx.post(CHAT_URL).mock(return_value=_reply("<think>long</think>", "length"))
    with XllamaClient(BASE_URL) as client:
        with pytest.raises(compaction.CompactionError, match="nothing to compact"):
            compaction.compact(client, HISTORY[:1] + HISTORY[5:], model="m", n_ctx=2048)
        with pytest.raises(compaction.CompactionError, match="no user message"):
            compaction.compact(client, [HISTORY[0], HISTORY[4]], model="m", n_ctx=2048)
        with pytest.raises(compaction.CompactionError, match="max_tokens"):
            compaction.compact(client, HISTORY, model="m", n_ctx=2048)
        before = len(respx.calls)
        with pytest.raises(compaction.CompactionError, match="no room"):
            compaction.compact(client, HISTORY, model="m", n_ctx=2048, max_tokens=2048)
        assert len(respx.calls) == before  # nothing sent


@respx.mock
def test_repl_compact_summarizes_and_notes_a_full_history() -> None:
    respx.post(CHAT_URL).mock(return_value=_reply("Banana and milk; no bread."))
    lines = iter(["/compact", "/compact trim", "/exit"])
    out, err = io.StringIO(), io.StringIO()
    state = ReplState(model="m", tools="none", history=list(HISTORY))
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            state,
            session=None,
            agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
            input_fn=lambda _p: next(lines),
            out=out,
            err=err,
        )
        repl.run()
        assert state.history[1]["content"].startswith(compaction.SUMMARY_PREFIX)
        assert "7 messages" in err.getvalue() and "→ 3 messages" in err.getvalue()

        state.n_ctx, state.history = 600, [{"role": "user", "content": "x" * 3000}]
        repl._note_if_full()
        repl._note_if_full()
    assert err.getvalue().count("no longer fits") == 1


def test_transcript_leaves_environment_blocks_out() -> None:
    from xllama_remote.harness import compaction, environment

    text = compaction.transcript([environment.message(None), {"role": "user", "content": "hi"}])
    assert text == "User: hi"


def test_repl_model_switch_with_a_bad_override_keeps_the_session() -> None:
    from xllama_remote.api.errors import ConfigError

    def profile_for(model: str | None) -> object:
        raise ConfigError(f'[models."{model}"] n_ctx must be a whole number >= 256, not 10.')

    lines = iter(["/model bad", "/exit"])
    out, err = io.StringIO(), io.StringIO()
    state = ReplState(model="good", tools="none")
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            state,
            session=None,
            agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
            input_fn=lambda _p: next(lines),
            out=out,
            err=err,
        )
        repl.profile_for = profile_for
        repl.run()  # reaches /exit instead of ending on the error
    assert state.model == "good" and "model unchanged" in err.getvalue()

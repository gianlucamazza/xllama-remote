# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Literal

import httpx
import pytest
from tests.api.test_client_contract import CHAT_URL, _chunk, _sse
from tests.conftest import BASE_URL

from xllama_remote.api.client import XllamaClient
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.harness.tools import get_tools
from xllama_remote.ui.repl import Repl, ReplState


def tool_delta(arguments: str) -> dict[str, object]:
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "write_file", "arguments": arguments},
            }
        ]
    }


@pytest.mark.parametrize("finish", ["missing_done", "length", "tool_calls"])
def test_agent_stream_waits_for_complete_tool_proposal(
    tmp_path: Path,
    finish: Literal["missing_done", "length", "tool_calls"],
    capsys: pytest.CaptureFixture[str],
) -> None:
    complete = finish == "tool_calls"
    proposed = json.dumps({"path": "created.txt", "content": "saved"})
    calls = 0
    approved: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        assert str(request.url) == CHAT_URL
        sent = json.loads(request.content)
        assert sent["stream"] is True
        calls += 1
        if calls == 1:
            frames = [
                _chunk({"content": "working"}),
                _chunk(tool_delta(proposed[:10])),
                _chunk({"tool_calls": [{"index": 0, "function": {"arguments": proposed[10:]}}]}),
                _chunk({}, finish="length" if finish == "length" else "tool_calls"),
            ]
            if finish != "missing_done":
                frames.append("data: [DONE]\n\n")
            return _sse(*frames)
        assert (tmp_path / "created.txt").read_text() == "saved"
        assert sent["messages"][-1]["tool_call_id"] == "call_1"
        return _sse(
            _chunk({"content": "<think>hidden</think>answer"}, finish="stop"),
            "data: [DONE]\n\n",
        )

    out, err = io.StringIO(), io.StringIO()
    lines = iter(["create a file", "/exit"])
    session = SessionStore(tmp_path / "sessions").create()
    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="m", tools="edit", cwd=tmp_path),
            session=session,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            stream_agent=True,
            agent_factory=lambda state: Agent(
                client,
                model=state.model,
                tools=get_tools("edit"),
                permissions=Permissions(
                    tmp_path, approve=lambda request: approved.append(request.tool) or True
                ),
                on_event=repl.agent_event,
            ),
        )
        repl.run()

    assert approved == (["write_file"] if complete else [])
    if complete:
        assert calls == 2 and out.getvalue() == "answer\n"
        assert session.messages[-1]["content"] == "answer"
        assert "hidden" not in err.getvalue()
    elif finish == "length":
        # Cut off mid-proposal: the partial call never runs, and the turn is a
        # truncated answer (saved as such), not an error.
        assert calls == 1 and out.getvalue() == "working\n"
        assert "cut off at max_tokens" in capsys.readouterr().err  # agent warnings
        assert not (tmp_path / "created.txt").exists()
        assert [m["role"] for m in session.messages] == ["user", "user", "assistant"]
        assert "tool_calls" not in session.messages[-1]
    else:
        assert calls == 1 and out.getvalue() == "working\n"
        assert "without data: [DONE]" in err.getvalue()
        assert not (tmp_path / "created.txt").exists()
        assert session.messages == []


def test_stream_rejection_falls_back_only_once_across_repl_turns(tmp_path: Path) -> None:
    sent: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        streaming = json.loads(request.content)["stream"]
        sent.append(streaming)
        if streaming:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_parameter",
                        "param": "stream_options",
                        "message": "stream_options is not supported",
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    out, err = io.StringIO(), io.StringIO()
    lines = iter(["first", "second", "/exit"])
    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="m"),
            session=None,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            stream_agent=True,
            agent_factory=lambda _: Agent(
                client,
                tools=[],
                permissions=Permissions(tmp_path),
                on_event=repl.agent_event,
            ),
        )
        repl.run()
    assert sent == [True, False, False]
    assert out.getvalue() == "ok\nok\n"


def test_a_streamed_answer_is_shown_once_when_saving_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.api.errors import XlrError
    from xllama_remote.harness.sessions import Session

    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse(_chunk({"content": "answer"}, finish="stop"), "data: [DONE]\n\n")

    def full_disk(*_args: object, **_kwargs: object) -> None:
        raise XlrError("disk full")

    out, err = io.StringIO(), io.StringIO()
    lines = iter(["hi", "/exit"])
    session = SessionStore(tmp_path / "sessions").create()
    monkeypatch.setattr(Session, "extend", full_disk)
    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="m"),
            session=session,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            stream_agent=True,
            agent_factory=lambda _: Agent(
                client, tools=[], permissions=Permissions(tmp_path), on_event=repl.agent_event
            ),
        )
        repl.run()
    assert out.getvalue() == "answer\n"
    assert "Turn not saved or added to the conversation: disk full" in err.getvalue()
    assert repl.state.history == []

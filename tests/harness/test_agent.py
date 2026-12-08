# SPDX-License-Identifier: MIT
"""Agent loop against a scripted console (respx)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import sandbox
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.agent_types import AgentEvent, StepTrace
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"


def _call(name: str, args: dict[str, Any] | str, call_id: str = "call_1") -> httpx.Response:
    arguments = args if isinstance(args, str) else json.dumps(args)
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _text(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ]
        },
    )


def _agent(tmp_path: Path, events: list[AgentEvent] | None = None, **kw: Any) -> Agent:
    client = XllamaClient(BASE_URL)
    return Agent(
        client,
        tools=get_tools(kw.pop("profile", "read")),
        permissions=Permissions(cwd=tmp_path, ask=kw.pop("ask", None)),
        model="lfm25-1.2b-instruct",
        on_event=(events.append if events is not None else None),
        **kw,
    )


@respx.mock
def test_tool_call_then_final_answer(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("the answer is 42\n")
    sent: list[dict[str, Any]] = []

    replies = iter([_call("read_file", {"path": "notes.txt"}, "call_7"), _text("It says 42.")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(CHAT_URL).mock(side_effect=handler)

    result = _agent(tmp_path).run("What is in notes.txt?")
    assert result.stopped == "done"
    assert result.final == "It says 42."
    assert result.steps == 2
    second = sent[1]["messages"]
    tool_msg = second[-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_7"
    assert "the answer is 42" in tool_msg["content"]
    assert second[0]["role"] == "system"
    assert sent[0]["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in sent[0]["tools"]] == [
        "list_dir",
        "read_file",
        "grep",
        "get_current_time",
    ]
    assert "temperature" not in sent[0]  # no profile: the backend's default


@respx.mock
def test_unknown_tool_and_bad_json_stop_after_repairs(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[
            _call("rm_everything", {}),
            _call("read_file", "{not json", "c2"),
            _call("read_file", {"bogus": 1}, "c3"),
        ]
    )
    events: list[AgentEvent] = []
    result = _agent(tmp_path, events).run("go")
    assert result.stopped == "error"
    tool_msgs = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert tool_msgs[0].startswith("error: unknown tool")
    assert tool_msgs[1] == "error: arguments are not valid JSON"
    # Every refused call is shown, not only the unknown tool.
    assert [e.message for e in events if e.kind == "warning"][:3] == [
        "unknown tool 'rm_everything'",
        "read_file: arguments are not valid JSON",
        "read_file: missing required argument 'path': do not guess a value; "
        "if the user did not give it, ask them for it",
    ]


@respx.mock
def test_doom_loop_detected(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(side_effect=[_call("list_dir", {}) for _ in range(5)])
    result = _agent(tmp_path).run("loop")
    assert result.stopped == "doom_loop"
    assert result.steps == 3


@respx.mock
def test_denied_write_is_reported_to_model(tmp_path: Path) -> None:
    events: list[AgentEvent] = []
    respx.post(CHAT_URL).mock(
        side_effect=[_call("write_file", {"path": "a.txt", "content": "x"}), _text("ok")]
    )
    result = _agent(tmp_path, events, profile="edit").run("write")
    assert not (tmp_path / "a.txt").exists()
    assert any(
        m.get("content", "").startswith("denied:") for m in result.messages if m["role"] == "tool"
    )
    assert any(e.kind == "denied" for e in events)


@respx.mock
def test_context_errors_shrink_tools_then_history(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    err_tools = httpx.Response(
        400,
        json={
            "error": {
                "message": "prompt too long",
                "code": "context_length_exceeded",
                "param": "tools",
            }
        },
    )
    err_msgs = httpx.Response(
        400,
        json={
            "error": {
                "message": "prompt too long",
                "code": "context_length_exceeded",
                "param": "messages",
            }
        },
    )
    replies = iter([err_tools, err_msgs, _text("done")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(CHAT_URL).mock(side_effect=handler)
    agent = _agent(tmp_path)
    old = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"old {i} " + "w" * 900}
        for i in range(6)
    ]
    result = agent.run("hi", history=old)
    assert result.stopped == "done" and result.steps == 1
    assert len(sent[0]["tools"]) == 4 and len(sent[1]["tools"]) == 3
    assert len(sent[2]["messages"]) < len(sent[1]["messages"])  # history really shrank
    assert len(old) == 6  # caller's history untouched
    assert [m["role"] for m in result.new_messages] == ["user", "user", "assistant"]


@respx.mock
def test_unshrinkable_overflow_raises_instead_of_resending(tmp_path: Path) -> None:
    import pytest

    from xllama_remote.api.errors import ContextLengthError

    err = {"message": "prompt too long", "code": "context_length_exceeded", "param": "messages"}
    route = respx.post(CHAT_URL).mock(return_value=httpx.Response(400, json={"error": err}))
    with pytest.raises(ContextLengthError):
        _agent(tmp_path).run("hi")
    assert route.call_count == 1


@respx.mock
def test_resumed_history_is_not_duplicated(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=_text("answer"))
    history = [{"role": "user", "content": "old q"}, {"role": "assistant", "content": "old a"}]
    result = _agent(tmp_path).run("new q", history=history)
    assert [m.get("content") for m in result.new_messages][1:] == ["new q", "answer"]
    assert result.new_messages[0]["content"].startswith("<environment_context>")
    assert result.messages[0]["role"] == "system"  # sent, not persisted


@respx.mock
def test_saved_system_messages_are_replaced_not_kept(tmp_path: Path) -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _text("answer")

    respx.post(CHAT_URL).mock(side_effect=handler)
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "stale"},  # saved mid-session by an older run
    ]
    result = _agent(tmp_path).run("q2", history=history)
    roles = [m["role"] for m in sent[0]["messages"]]
    assert roles[0] == "system" and roles.count("system") == 1
    assert all(m.get("content") != "stale" for m in sent[0]["messages"])
    assert all(m["role"] != "system" for m in result.new_messages)


@respx.mock
def test_doom_loop_is_consecutive_and_answers_pending_calls(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x")
    read = ("read_file", {"path": "f.txt"})
    ls = ("list_dir", {})
    seq = [read, ls, read, ls, read]
    respx.post(CHAT_URL).mock(
        side_effect=[_call(n, a, f"c{i}") for i, (n, a) in enumerate(seq)] + [_text("done")]
    )
    assert _agent(tmp_path).run("alternate").stopped == "done"

    two_calls = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"d{i}", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
            for i in range(3)
        ],
    }
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": two_calls, "finish_reason": "tool_calls"}]}
        )
    )
    result = _agent(tmp_path).run("loop")
    assert result.stopped == "doom_loop"
    answered = {m["tool_call_id"] for m in result.messages if m["role"] == "tool"}
    assert answered == {"d0", "d1", "d2"}


@respx.mock
def test_max_steps(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[_call("grep", {"pattern": f"p{i}"}, f"c{i}") for i in range(4)]
    )
    result = _agent(tmp_path, max_steps=4).run("search forever")
    assert result.stopped == "max_steps"


@respx.mock
def test_text_reply_is_final_no_hidden_retry(tmp_path: Path) -> None:
    """A text answer is the answer: claimed-but-not-done actions are an eval
    metric and a server contract (xllama#563), not a client-side retry."""
    route = respx.post(CHAT_URL).mock(return_value=_text("Ho controllato la cartella."))
    result = _agent(tmp_path).run("quali file ci sono?")
    assert result.stopped == "done" and route.call_count == 1


@respx.mock
def test_environment_block_is_stored_and_history_is_append_only(tmp_path: Path) -> None:
    """Each request starts with the previous one, so the server reuses its prefix."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _text("ok")

    respx.post(CHAT_URL).mock(side_effect=handler)
    agent = _agent(tmp_path)
    first = agent.run("che ore sono?")
    msgs = sent[0]["messages"]
    assert msgs[-2]["role"] == "user" and msgs[-2]["content"].startswith("<environment_context>")
    assert (
        "<current_date>" in msgs[-2]["content"] and str(tmp_path.resolve()) in msgs[-2]["content"]
    )
    assert first.messages[-3]["content"] == msgs[-2]["content"]  # stored with the turn
    agent.run("e che giorno è?", history=first.messages)
    assert sent[1]["messages"][: len(msgs)] == msgs
    assert sent[1]["messages"][len(msgs)]["role"] == "assistant"


@respx.mock
def test_every_step_of_a_run_sends_the_same_environment_block(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A block rebuilt per step changes each minute and breaks server prompt reuse."""
    from xllama_remote.harness import environment

    ticks = iter(range(100))
    monkeypatch.setattr(
        environment, "block", lambda cwd, **kw: f"<environment_context>{next(ticks)}"
    )
    sent: list[dict[str, Any]] = []
    replies = iter([_call("list_dir", {}), _text("done")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(CHAT_URL).mock(side_effect=handler)
    _agent(tmp_path).run("which files are here?")
    blocks = [
        m["content"]
        for body in sent
        for m in body["messages"]
        if str(m.get("content") or "").startswith("<environment_context>")
    ]
    assert len(blocks) == 2 and blocks[0] == blocks[1]
    assert sent[0]["tools"] == sent[1]["tools"]


@respx.mock
def test_trace_has_one_entry_per_request_with_its_own_usage(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("42\n")
    call = _call("read_file", {"path": "notes.txt"})
    call_body = json.loads(call.content)
    call_body["usage"] = {"prompt_tokens": 300, "completion_tokens": 20}
    empty = {
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 400, "completion_tokens": 90},
    }
    replies = iter([httpx.Response(200, json=call_body), httpx.Response(200, json=empty)])
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(replies))

    events: list[AgentEvent] = []
    result = _agent(tmp_path, events).run("What is in notes.txt?")

    assert [{k: v for k, v in s.as_dict().items() if k != "counted"} for s in result.trace] == [
        {
            "step": 1,
            "finish_reason": "tool_calls",
            "usage": {"prompt_tokens": 300, "completion_tokens": 20},
            "tool_calls": 1,
            "empty": False,
        },
        {
            "step": 2,
            "finish_reason": "length",
            "usage": {"prompt_tokens": 400, "completion_tokens": 90},
            "tool_calls": 0,
            "empty": True,
        },
    ]
    assert result.finish_reason == "length" and result.stopped == "truncated"
    assert result.usage["prompt_tokens"] == 700  # the sum stays as before
    assert any(e.kind == "warning" for e in events)


@respx.mock
def test_a_context_retry_is_not_a_step_of_the_trace(tmp_path: Path) -> None:
    full = httpx.Response(
        400,
        json={
            "error": {
                "message": "context full",
                "code": "context_length_exceeded",
                "param": "tools",
            }
        },
    )
    replies = iter([full, _text("ok")])
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(replies))
    result = _agent(tmp_path).run("hi")
    assert result.stopped == "done"
    assert [(s.step, s.finish_reason) for s in result.trace] == [(1, "stop")]


def test_a_serialized_step_reads_back_and_malformed_entries_are_none() -> None:
    step = StepTrace(2, "stop", {"prompt_tokens": 5}, 0, empty=True)
    assert StepTrace.from_dict(step.as_dict()) == step
    assert StepTrace.from_dict({"step": "2", "tool_calls": 0, "usage": {}}) is None
    assert StepTrace.from_dict("nope") is None
    odd = StepTrace.from_dict(
        {"step": 1, "tool_calls": 0, "usage": {"a": 1, "b": "x"}, "finish_reason": 3}
    )
    assert odd == StepTrace(1, None, {"a": 1}, 0, empty=False)
    assert StepTrace.from_dict({"step": True, "tool_calls": 0, "usage": {}}) is None
    flags = StepTrace.from_dict({"step": 1, "tool_calls": 0, "usage": {"n": True}, "empty": 1})
    assert flags == StepTrace(1, None, {}, 0, empty=False)


@respx.mock
def test_the_second_request_is_counted_from_the_servers_count(tmp_path: Path) -> None:
    from xllama_remote.harness.context import estimate_tokens

    (tmp_path / "notes.txt").write_text("42\n")
    sent: list[dict[str, Any]] = []
    call = json.loads(_call("read_file", {"path": "notes.txt"}).content)
    # With cached_tokens the server's prompt_tokens is the whole prompt.
    call["usage"] = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    replies = iter([httpx.Response(200, json=call), _text("It says 42.")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(CHAT_URL).mock(side_effect=handler)
    result = _agent(tmp_path).run("What is in notes.txt?")
    first, second = (s.counted for s in result.trace)
    assert first == estimate_tokens(sent[0]["messages"], sent[0]["tools"])
    # The server said 100 for the first request; only the reply and the tool
    # result added since are estimated.
    added = sent[1]["messages"][len(sent[0]["messages"]) :]
    assert second == 100 + estimate_tokens(added)
    assert second < estimate_tokens(sent[1]["messages"], sent[1]["tools"])


@respx.mock
def test_a_count_that_may_be_partial_does_not_calibrate(tmp_path: Path) -> None:
    """Without cached_tokens a server may report only what it evaluated (Ollama
    with its cache), so the estimate is used: an undercount could send a reply
    budget past n_ctx."""
    (tmp_path / "notes.txt").write_text("42\n")
    call = json.loads(_call("read_file", {"path": "notes.txt"}).content)
    call["usage"] = {"prompt_tokens": 3, "completion_tokens": 20}
    replies = iter([httpx.Response(200, json=call), _text("It says 42.")])
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(replies))
    result = _agent(tmp_path).run("What is in notes.txt?")
    assert result.trace[1].counted is not None and result.trace[1].counted > 100


@respx.mock
def test_an_estimate_never_refuses_a_request_the_server_may_accept(tmp_path: Path) -> None:
    """The estimate runs 1.2-2x high: a large first request goes to the server,
    which counts exactly; only a calibrated count refuses before sending."""
    route = respx.post(CHAT_URL).mock(return_value=_text("ok"))
    agent = _agent(tmp_path, n_ctx=2048)
    result = agent.run("x" * 4600)
    assert result.stopped == "done" and route.called
    assert json.loads(route.calls[0].request.content)["max_tokens"] == agent.max_tokens


@respx.mock
def test_a_calibrated_count_with_no_room_refuses_after_recovery(tmp_path: Path) -> None:
    from xllama_remote.api.errors import ContextBudgetError

    (tmp_path / "big.txt").write_text("y" * 4000)
    call = json.loads(_call("read_file", {"path": "big.txt"}).content)
    call["usage"] = {
        "prompt_tokens": 1900,  # the server's own count: little room is left
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    route = respx.post(CHAT_URL).mock(side_effect=[httpx.Response(200, json=call)])
    agent = _agent(tmp_path, n_ctx=2048)
    try:
        agent.run("read big.txt")
    except ContextBudgetError as exc:
        assert exc.n_ctx <= 2048 and exc.needed == 513
    else:
        raise AssertionError("expected ContextBudgetError")
    assert route.call_count == 1  # the second request was never sent


def test_budget_errors_point_at_the_tools_when_dropping_them_could_help() -> None:
    from xllama_remote.api.errors import ContextBudgetError
    from xllama_remote.harness import models

    try:
        models.request_budget(
            512, reasoning=False, n_ctx=2048, prompt_tokens=1900, exact=True, tools_tokens=900
        )
    except ContextBudgetError as exc:
        assert exc.param == "tools" and "fewer tools" in str(exc)
    try:
        models.request_budget(
            512, reasoning=False, n_ctx=2048, prompt_tokens=1900, exact=True, tools_tokens=10
        )
    except ContextBudgetError as exc:
        assert exc.param == "messages" and "/compact" in str(exc)


@respx.mock
def test_a_cut_off_tool_call_is_not_run(tmp_path: Path) -> None:
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "no'},
            }
        ],
    }
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "length"}]}
        )
    )
    result = _agent(tmp_path).run("read notes")
    assert result.stopped == "truncated" and route.call_count == 1
    assert "tool_calls" not in result.new_messages[-1]


@respx.mock
def test_an_empty_answer_says_so(tmp_path: Path) -> None:
    """A reply with neither text nor a call ends the turn, but never in silence:
    the REPL, the web client and `xlr run` all show the warning."""
    respx.post(CHAT_URL).mock(
        side_effect=[
            _call("list_dir", {"path": "."}),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 1},
                },
            ),
        ]
    )
    events: list[AgentEvent] = []
    result = _agent(tmp_path, events).run("che file ci sono?")
    assert (result.stopped, result.final) == ("done", "")
    warnings = [e.message for e in events if e.kind == "warning"]
    assert warnings == [
        "no answer: the model returned an empty reply (finish_reason stop, 1 completion token)"
    ]


@respx.mock
def test_an_answer_with_text_has_no_warning(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=_text("Ci sono due file."))
    events: list[AgentEvent] = []
    _agent(tmp_path, events).run("che file ci sono?")
    assert [e for e in events if e.kind == "warning"] == []


def _sandbox_warnings(events: list[AgentEvent]) -> list[str]:
    return [
        e.message for e in events if e.kind == "warning" and "without an OS sandbox" in e.message
    ]


@respx.mock
def test_unconfined_auto_sandbox_is_a_warning_on_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct path: the client event stream, not process stderr, carries the notice."""
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    respx.post(CHAT_URL).mock(return_value=_text("ok"))
    events: list[AgentEvent] = []
    _agent(tmp_path, events, profile="shell").run("ciao")
    notices = _sandbox_warnings(events)
    assert len(notices) == 1 and "no bwrap" in notices[0]


@respx.mock
def test_confined_auto_sandbox_is_silent_on_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    respx.post(CHAT_URL).mock(return_value=_text("ok"))
    events: list[AgentEvent] = []
    _agent(tmp_path, events, profile="shell").run("ciao")
    assert _sandbox_warnings(events) == []

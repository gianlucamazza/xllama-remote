# SPDX-License-Identifier: MIT
"""The turn protocol (ADR 0003, points 1-8) against a scripted console (respx)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import models
from xllama_remote.harness.agent import Agent, Protocol
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.context import plain_messages
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import Tool, ToolError, get_tools
from xllama_remote.harness.tools.control import NAMES, TOOLS

CHAT_URL = f"{BASE_URL}/chat/completions"


def _calls(*calls: tuple[str, dict[str, Any] | str], finish: str = "tool_calls") -> httpx.Response:
    tool_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": args if isinstance(args, str) else json.dumps(args),
            },
        }
        for i, (name, args) in enumerate(calls, 1)
    ]
    msg = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": finish}]})


def _text(text: str, finish: str = "stop") -> httpx.Response:
    msg = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": finish}]})


def _agent(
    tmp_path: Path,
    protocol: Protocol | None,
    events: list[AgentEvent] | None = None,
    **kw: Any,
) -> Agent:
    return Agent(
        XllamaClient(BASE_URL),
        tools=kw.pop("tools", None) or get_tools("read"),
        permissions=Permissions(cwd=tmp_path),
        model="m",
        protocol=protocol,
        on_event=events.append if events is not None else None,
        **kw,
    )


def _scripted(*replies: httpx.Response) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    queue = iter(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(queue)

    respx.post(CHAT_URL).mock(side_effect=handler)
    return sent


def _names(body: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in body.get("tools") or []]


@respx.mock
def test_required_ends_on_finish_stored_as_plain_text(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("42\n")
    sent = _scripted(
        _calls(("read_file", {"path": "notes.txt"})),
        _calls(("finish", {"answer": "  It says 42.  "})),
    )
    result = _agent(tmp_path, "required").run("What is in notes.txt?")

    assert (result.stopped, result.final, result.steps) == ("done", "It says 42.", 2)
    assert [b["tool_choice"] for b in sent] == ["required", "required"]
    assert _names(sent[0])[-2:] == ["finish", "ask_user"]  # beside the profile's tools
    last = result.new_messages[-1]
    assert last == {"role": "assistant", "content": "It says 42."}  # never the control call
    assert not any(
        c["function"]["name"] in NAMES
        for m in result.new_messages
        for c in m.get("tool_calls") or []
    )
    # Readers that know only text answers see the answer.
    assert plain_messages(result.new_messages)[-1]["content"] == "It says 42."


@respx.mock
def test_ask_user_ends_the_turn_as_asked(tmp_path: Path) -> None:
    _scripted(_calls(("ask_user", {"question": "Which file?"})))
    result = _agent(tmp_path, "required").run("Fix the bug")
    assert (result.stopped, result.final) == ("asked", "Which file?")
    assert result.new_messages[-1] == {"role": "assistant", "content": "Which file?"}


@respx.mock
def test_after_call_is_auto_until_the_task_acts(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("42\n")
    sent = _scripted(
        _calls(("read_file", {"path": "notes.txt"})),
        _calls(("finish", {"answer": "42"})),
    )
    result = _agent(tmp_path, "after-call").run("What is in notes.txt?")
    assert result.stopped == "done"
    assert [b["tool_choice"] for b in sent] == ["auto", "required"]


@respx.mock
def test_after_call_keeps_a_direct_text_answer(tmp_path: Path) -> None:
    sent = _scripted(_text("Hello!"))
    result = _agent(tmp_path, "after-call").run("Hi")
    assert (result.stopped, result.final) == ("done", "Hello!")
    assert sent[0]["tool_choice"] == "auto" and "finish" in _names(sent[0])


@respx.mock
def test_text_under_required_is_an_invalid_reply_never_an_answer(tmp_path: Path) -> None:
    events: list[AgentEvent] = []
    _scripted(_text('{"analysis": "plan", "commands": []}'))
    result = _agent(tmp_path, "required", events).run("Fix the bug")
    assert (result.stopped, result.final) == ("invalid_reply", "")
    warning = next(e.message for e in events if e.kind == "warning")
    assert warning.startswith("invalid reply") and '"analysis"' in warning
    assert result.new_messages[-1] == {"role": "user", "content": "Fix the bug"}  # not saved


@respx.mock
def test_length_under_required_is_truncated(tmp_path: Path) -> None:
    _scripted(_text("", finish="length"))
    assert _agent(tmp_path, "required").run("Fix the bug").stopped == "truncated"


@respx.mock
def test_a_finish_cut_off_at_length_does_not_end_the_task(tmp_path: Path) -> None:
    _scripted(_calls(("finish", '{"answer": "It sa'), finish="length"))
    result = _agent(tmp_path, "required").run("Fix the bug")
    assert result.stopped == "truncated"


@respx.mock
def test_finish_beside_another_call_is_a_malformed_call(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("42\n")
    sent = _scripted(
        _calls(("read_file", {"path": "notes.txt"}), ("finish", {"answer": "early"})),
        _calls(("finish", {"answer": "42"})),
    )
    result = _agent(tmp_path, "required").run("What is in notes.txt?")
    assert (result.stopped, result.final) == ("done", "42")
    tools = [m["content"] for m in sent[1]["messages"] if m["role"] == "tool"]
    assert "42" in tools[0]  # the other call ran
    assert tools[1] == "error: finish must be the only call in its reply"
    saved = result.new_messages
    calls = [c["function"]["name"] for m in saved for c in m.get("tool_calls") or []]
    assert calls == ["read_file"] and len([m for m in saved if m["role"] == "tool"]) == 1


@pytest.mark.parametrize(
    "arguments",
    ['{"answer": ""}', '{"answer": "   "}', "{}", '{"answer": "x", "extra": 1}', "{bad"],
)
@respx.mock
def test_finish_with_bad_arguments_is_a_malformed_call(tmp_path: Path, arguments: str) -> None:
    sent = _scripted(_calls(("finish", arguments)), _calls(("finish", {"answer": "ok"})))
    result = _agent(tmp_path, "required").run("Answer")
    assert (result.stopped, result.final) == ("done", "ok")  # repaired on the next step
    error = next(m for m in sent[1]["messages"] if m["role"] == "tool")["content"]
    assert error == "error: finish needs one non-empty 'answer' string argument"
    # Sent back within the run, never saved (point 4).
    assert [m["role"] for m in result.new_messages][-1:] == ["assistant"]
    assert not any(m.get("tool_calls") or m["role"] == "tool" for m in result.new_messages)
    assert result.messages[-len(result.new_messages) :] == result.new_messages


@respx.mock
def test_repeated_bad_control_calls_stop_as_error(tmp_path: Path) -> None:
    bad = ['{"answer": ""}', "{}", '{"answer": " "}']
    _scripted(*(_calls(("finish", args)) for args in bad))
    assert _agent(tmp_path, "required").run("Answer").stopped == "error"  # MAX_REPAIRS


@respx.mock
def test_context_recovery_never_drops_the_control_tools(tmp_path: Path) -> None:
    full = httpx.Response(
        400,
        json={
            "error": {
                "message": "too many tokens",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "param": "tools",
            }
        },
    )
    sent = _scripted(full, _calls(("finish", {"answer": "ok"})))
    result = _agent(tmp_path, "required").run("Answer")
    assert result.stopped == "done"
    assert _names(sent[1])[-2:] == ["finish", "ask_user"]
    assert len(_names(sent[1])) == len(_names(sent[0])) - 1


@respx.mock
def test_auto_offers_no_control_tools(tmp_path: Path) -> None:
    sent = _scripted(_text("Hi"))
    assert _agent(tmp_path, "auto").run("Hi").stopped == "done"
    assert not set(_names(sent[0])) & NAMES and sent[0]["tool_choice"] == "auto"


@respx.mock
def test_protocol_is_off_where_the_model_does_not_enforce_required(tmp_path: Path) -> None:
    profile = models.resolve(
        "m", backend="openai", overrides={"tool_choice_required": False}, database={}
    )
    sent = _scripted(_text("Hi"))
    agent = _agent(tmp_path, "required", profile=profile)
    assert agent.protocol == "auto"
    assert agent.run("Hi").stopped == "done"
    assert sent[0]["tool_choice"] == "auto" and not set(_names(sent[0])) & NAMES


@respx.mock
def test_plain_path_has_no_protocol(tmp_path: Path) -> None:
    sent = _scripted(_text("Hi"))
    agent = Agent(
        XllamaClient(BASE_URL), tools=[], permissions=Permissions(cwd=tmp_path), protocol="required"
    )
    assert agent.run("Hi").stopped == "done"
    assert "tools" not in sent[0] or not sent[0]["tools"]


def test_control_schemas_are_strict() -> None:
    for tool in TOOLS:
        params = tool.parameters
        (name,) = params["properties"]
        assert params["required"] == [name] and params["additionalProperties"] is False
        assert params["properties"][name] == {**params["properties"][name], "minLength": 1}


def test_control_arguments_must_not_be_empty() -> None:
    """Tool.validate enforces minLength for servers that ignore the schema."""
    for tool in TOOLS:
        (name,) = tool.parameters["properties"]
        with pytest.raises(ToolError, match=f"argument '{name}' must be at least 1 characters"):
            tool.validate({name: ""})
        assert tool.validate({name: "x"}) == {name: "x"}


def test_min_length_applies_to_strings_only() -> None:
    tool = Tool(
        name="t",
        description="",
        parameters={
            "type": "object",
            "properties": {"s": {"type": "string", "minLength": 3}, "n": {"minLength": 3}},
        },
        risk="read",
        run=lambda _a, _c: "",
    )
    with pytest.raises(ToolError, match="at least 3 characters"):
        tool.validate({"s": "ab"})
    assert tool.validate({"s": "abc", "n": 1}) == {"s": "abc", "n": 1}


# -- which models enforce "required" (point 3) -------------------------------


def test_xllama_per_model_capabilities_decide() -> None:
    on = models.resolve(
        "lfm25-8b-a1b", backend="xllama", entry={"capabilities": {"tools": True}}, overrides={}
    )
    off = models.resolve(
        "lfm25-8b-a1b", backend="xllama", entry={"capabilities": {"tools": False}}, overrides={}
    )
    assert on.tool_choice_required and on.sources["tool_choice_required"] == "backend"
    assert not off.tool_choice_required


def test_xllama_without_per_model_capabilities_is_off() -> None:
    old = models.resolve("lfm25-8b-a1b", backend="xllama", entry={"id": "x"}, overrides={})
    assert not old.tool_choice_required and old.sources["tool_choice_required"] == "xllama"


def test_openai_backends_default_to_required() -> None:
    prof = models.resolve("some-model", backend="openai", overrides={}, database={})
    assert prof.tool_choice_required and prof.sources["tool_choice_required"] == "default"


def test_override_must_be_a_bool() -> None:
    from xllama_remote.api.errors import ConfigError

    with pytest.raises(ConfigError, match="tool_choice_required must be true or false"):
        models.resolve("m", backend="openai", overrides={"tool_choice_required": "no"}, database={})


@respx.mock
def test_the_same_bad_control_call_stops_as_error_not_doom_loop(tmp_path: Path) -> None:
    _scripted(*(_calls(("finish", "{}")) for _ in range(3)))
    assert _agent(tmp_path, "required").run("Answer").stopped == "error"


def test_without_controls_keeps_text_and_other_calls() -> None:
    from xllama_remote.harness.agent import without_controls

    def call(i: str, name: str) -> dict[str, Any]:
        return {"id": i, "type": "function", "function": {"name": name, "arguments": "{}"}}

    messages = [
        {"role": "assistant", "content": "", "tool_calls": [call("a", "finish")]},
        {"role": "tool", "tool_call_id": "a", "content": "error"},
        {"role": "assistant", "content": "Looking", "tool_calls": [call("b", "ask_user")]},
        {"role": "tool", "tool_call_id": "b", "content": "error"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [call("c", "grep"), call("d", "finish")],
        },
        {"role": "tool", "tool_call_id": "c", "content": "hits"},
        {"role": "tool", "tool_call_id": "d", "content": "error"},
    ]
    assert without_controls(messages) == [
        {"role": "assistant", "content": "Looking"},
        {"role": "assistant", "content": None, "tool_calls": [call("c", "grep")]},
        {"role": "tool", "tool_call_id": "c", "content": "hits"},
    ]


def test_stop_groups_cover_the_new_endings() -> None:
    from xllama_remote.harness.agent_types import REPLIED, STOPS, SUCCEEDED

    assert {"asked", "invalid_reply"} <= set(REPLIED) <= set(STOPS)
    assert set(SUCCEEDED) == {"done", "asked"}


@respx.mock
def test_ollama_does_not_enforce_required() -> None:
    respx.post(f"{BASE_URL.removesuffix('/v1')}/api/show").mock(
        return_value=httpx.Response(200, json={"capabilities": ["tools"]})
    )
    with XllamaClient(BASE_URL) as client:
        prof = models.resolve(
            "qwen3",
            backend="openai",
            client=client,
            entry={"owned_by": "library"},
            overrides={},
            database={},
        )
    assert not prof.tool_choice_required and prof.sources["tool_choice_required"] == "backend"


def test_an_override_beats_the_backend() -> None:
    prof = models.resolve(
        "m",
        backend="xllama",
        entry={"capabilities": {"tools": True}},
        overrides={"tool_choice_required": False},
    )
    assert not prof.tool_choice_required and prof.sources["tool_choice_required"] == "override"


@respx.mock
def test_an_eval_refuses_a_protocol_the_model_cannot_run() -> None:
    from xllama_remote.harness import evals

    profile = models.resolve(
        "m", backend="openai", overrides={"tool_choice_required": False}, database={}
    )
    route = respx.post(CHAT_URL).mock(return_value=_text("Hi"))
    case = evals.Case("i", "irrelevance", "en", "say hi", (None,))
    with XllamaClient(BASE_URL) as client:
        report = evals.run(
            client,
            "m",
            cases=[case],
            variant="protocol-required",
            agent_options={"profile": profile},
        )
    (row,) = report.results
    assert row.error and "tool_choice_required" in row.error and route.call_count == 0

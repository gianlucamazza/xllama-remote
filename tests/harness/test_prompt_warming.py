# SPDX-License-Identifier: MIT
"""Prompt warm-up: the opening of the next turn sent ahead (SessionRuntime.warm)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.errors import ApiBusyError
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.tools import get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"
BUSY = {"error": {"message": "busy", "type": "xllama_error"}}
HISTORY = [
    {"role": "user", "content": "earlier question"},
    {"role": "assistant", "content": "earlier answer"},
]


def _text(text: str) -> httpx.Response:
    message = {"role": "assistant", "content": text}
    usage = {"prompt_tokens": 100, "completion_tokens": 5}
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}
    )


def _body(call: Any) -> dict[str, Any]:
    return dict(json.loads(call.request.content))


def _agent(client: XllamaClient, cwd: Path, **options: Any) -> Agent:
    return Agent(
        client,
        tools=get_tools("read"),
        permissions=Permissions(cwd=cwd, ask=None),
        model="m",
        **options,
    )


@respx.mock
def test_a_warm_up_asks_for_one_token_once_even_when_the_console_is_busy() -> None:
    route = respx.post(CHAT_URL).mock(return_value=httpx.Response(503, json=BUSY))
    client = XllamaClient(BASE_URL, retry=RetryPolicy(sleep=lambda _s: None))
    with pytest.raises(ApiBusyError):
        client.warm([{"role": "system", "content": "s"}], model="m", max_tokens=512)
    assert route.call_count == 1  # never retried: a busy console is serving someone else
    body = _body(route.calls[0])
    assert body["max_tokens"] == 1 and body["stream"] is False


def _finish() -> httpx.Response:
    call = {"id": "c1", "type": "function"}
    call["function"] = {"name": "finish", "arguments": json.dumps({"answer": "done"})}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(200, json={"choices": [{"message": message}]})


@pytest.mark.parametrize("protocol", ["auto", "required"])
@respx.mock
def test_the_warm_up_is_the_first_request_of_the_run_without_its_task(
    tmp_path: Path, protocol: str
) -> None:
    # Under "required" the first step offers the control tools and forces a call.
    first = _finish() if protocol == "required" else _text("done")
    route = respx.post(CHAT_URL).mock(side_effect=[_text("warm"), first])
    client = XllamaClient(BASE_URL)
    _agent(client, tmp_path, protocol=protocol).warm(HISTORY, language="it")
    _agent(client, tmp_path, protocol=protocol).run("the task", HISTORY, language="it")
    warm, turn = _body(route.calls[0]), _body(route.calls[1])
    assert warm["messages"] == turn["messages"][:-1]  # every byte up to the task
    assert turn["messages"][-1] == {"role": "user", "content": "the task"}
    assert warm["tools"] == turn["tools"] and warm.get("tool_choice") == turn.get("tool_choice")
    assert (turn.get("tool_choice") == "required") == (protocol == "required")
    assert warm["model"] == turn["model"] == "m"
    assert warm["max_tokens"] == 1 and turn["max_tokens"] > 1


def _runtime(tmp_path: Path, *, enabled: bool = True, kind: str = "xllama") -> SessionRuntime[Any]:
    client = XllamaClient(BASE_URL, retry=RetryPolicy(sleep=lambda _s: None))
    state = ConversationState(model="m", tools="read", cwd=tmp_path)
    rt: SessionRuntime[Any] = SessionRuntime(
        client, state, session=None, agent_factory=lambda s: _agent(client, tmp_path)
    )
    rt.warm_enabled, rt.backend_kind = enabled, kind
    return rt


@pytest.mark.parametrize(("enabled", "kind"), [(False, "xllama"), (True, "openai")])
@respx.mock
def test_no_warm_up_unless_enabled_and_on_xllama(tmp_path: Path, enabled: bool, kind: str) -> None:
    route = respx.post(CHAT_URL).mock(return_value=_text("x"))
    rt = _runtime(tmp_path, enabled=enabled, kind=kind)
    rt.warm()
    rt._await_warm(None)
    assert route.call_count == 0  # never a paid backend, never a one-shot run


@respx.mock
def test_a_turn_waits_for_its_warm_up_and_the_warm_up_counts_for_nothing(tmp_path: Path) -> None:
    order: list[str] = []
    release = threading.Event()

    def console(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["max_tokens"] == 1:
            release.wait(5)
            time.sleep(0.05)
            order.append("warm")
            return _text("w")
        order.append("turn")
        return _text("answer")

    respx.post(CHAT_URL).mock(side_effect=console)
    rt = _runtime(tmp_path)
    rt.warm()
    threading.Timer(0.2, release.set).start()
    result = rt.agent_turn("hi")
    assert order == ["warm", "turn"]  # the turn never competed for the slot
    assert result.final == "answer"
    assert rt.last_usage == ("m", result.usage)  # the turn's, not the warm-up's
    assert [m["content"] for m in rt.state.history][-1] == "answer"


@respx.mock
def test_a_failed_warm_up_is_dropped_and_the_turn_still_runs(tmp_path: Path) -> None:
    route = respx.post(CHAT_URL).mock(side_effect=[httpx.Response(503, json=BUSY), _text("answer")])
    rt = _runtime(tmp_path)
    rt.warm()
    rt._await_warm(None)
    assert rt.last_usage is None and rt.context_reported is None
    assert rt.agent_turn("hi").final == "answer"
    assert route.call_count == 2


@respx.mock
def test_a_plain_chat_warm_up_is_the_chat_turn_without_its_message(tmp_path: Path) -> None:
    route = respx.post(CHAT_URL).mock(return_value=_text("x"))
    rt = _runtime(tmp_path)
    rt.state.tools = "none"
    rt.state.history = list(HISTORY)
    rt.warm()
    rt._await_warm(None)
    route.side_effect = [
        httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"hey"},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )
    ]
    rt.chat_turn("new message")
    warm, turn = _body(route.calls[0]), _body(route.calls[1])
    assert warm["messages"] == turn["messages"][:-1]
    assert turn["messages"][-1] == {"role": "user", "content": "new message"}
    assert "tools" not in warm


@respx.mock
def test_a_warm_up_asked_for_during_another_runs_after_it_with_the_new_state(
    tmp_path: Path,
) -> None:
    release = threading.Event()
    models: list[str] = []

    def console(request: httpx.Request) -> httpx.Response:
        models.append(json.loads(request.content)["model"])
        release.wait(5)
        return _text("w")

    respx.post(CHAT_URL).mock(side_effect=console)
    client = XllamaClient(BASE_URL)
    state = ConversationState(model="first", tools="read", cwd=tmp_path)

    def factory(s: ConversationState) -> Agent:
        agent = _agent(client, tmp_path)
        agent.model = s.model
        return agent

    rt: SessionRuntime[Any] = SessionRuntime(client, state, session=None, agent_factory=factory)
    rt.warm_enabled, rt.backend_kind = True, "xllama"
    rt.warm()
    deadline = time.monotonic() + 5
    while not models and time.monotonic() < deadline:
        time.sleep(0.01)
    state.model = "second"  # e.g. /model while the first warm-up runs
    rt.warm()
    rt.warm()  # asked twice meanwhile: one more run, not two
    release.set()
    rt._await_warm(None)
    assert models == ["first", "second"]

# SPDX-License-Identifier: MIT
"""The "history no longer fits" warning comes with the cut that leaves turns out.

With tools, the system message and the schemas take part of the budget; a
history-only estimate said it a turn late (lfm25-1.2b-instruct, n_ctx 2048)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.context import estimate_tokens, reply_reserve
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.tools import get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"


def _text(text: str) -> httpx.Response:
    message = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})


def _runtime(tmp_path: Path, n_ctx: int) -> SessionRuntime[Any]:
    client = XllamaClient(BASE_URL, retry=RetryPolicy(sleep=lambda _s: None))
    state = ConversationState(model="m", tools="all", cwd=tmp_path, n_ctx=n_ctx)

    def agent(_state: ConversationState) -> Agent:
        perms = Permissions(cwd=tmp_path, ask=None)
        return Agent(client, tools=get_tools("all", web=True), permissions=perms, model="m")

    return SessionRuntime(client, state, session=None, agent_factory=agent)


@respx.mock
def test_the_warning_comes_with_the_first_turn_left_out(tmp_path: Path) -> None:
    route = respx.post(CHAT_URL).mock(return_value=_text("y" * 300))
    rt = _runtime(tmp_path, n_ctx=2048)
    st = rt.state
    budget = st.n_ctx - reply_reserve(st.max_tokens)
    said: list[bool] = []
    for turn in range(6):
        rt.agent_turn(f"cerca sul web le ultime notizie {turn} " + "x" * 300)
        said.append(rt.newly_full())
        if st.fit_state.dropped:
            break
    assert said == [False] * (len(said) - 1) + [True], said
    assert len(json.loads(route.calls[-1].request.content)["tools"]) == 6
    # History alone still fits: the old rule would have said nothing yet.
    assert estimate_tokens(st.history) <= budget
    rt.agent_turn("cerca sul web ancora " + "x" * 300)
    assert not rt.newly_full()  # once


def test_plain_chat_still_warns_on_the_history_estimate(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, n_ctx=600)
    rt.state.tools = "none"
    rt.state.history = [{"role": "user", "content": "x" * 3000}]
    assert [rt.newly_full(), rt.newly_full()] == [True, False]

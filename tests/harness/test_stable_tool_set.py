# SPDX-License-Identifier: MIT
"""The last turn's tool set is offered again while it covers the request.

The schemas open the prompt: a set that changed with each request made the
console re-read the whole prompt on every turn (tool_retrieval.select)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.harness import tool_retrieval
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.tools import get_tools
from xllama_remote.harness.turn import offered_tools

CHAT_URL = f"{BASE_URL}/chat/completions"
POOL = get_tools("all", web=True)
WEB = ("list_dir", "read_file", "grep", "write_file", "web_search", "web_fetch")


def _names(tools: list[Any]) -> tuple[str, ...]:
    return tuple(t.name for t in tools)


def test_a_follow_up_that_matches_nothing_keeps_the_last_set() -> None:
    assert _names(tool_retrieval.select(POOL, "grazie", 6)) == ("list_dir", "read_file")
    assert _names(tool_retrieval.select(POOL, "grazie", 6, keep=WEB)) == WEB


def test_a_request_covered_by_the_last_set_keeps_it() -> None:
    fresh = _names(tool_retrieval.select(POOL, "ok, leggi il README", 6))
    assert fresh != WEB  # on its own it would fill the free slots differently
    assert _names(tool_retrieval.select(POOL, "ok, leggi il README", 6, keep=WEB)) == WEB


def test_a_request_needing_a_missing_tool_selects_afresh() -> None:
    picked = _names(tool_retrieval.select(POOL, "esegui git status", 6, keep=WEB))
    assert "run_shell" in picked
    assert picked == _names(tool_retrieval.select(POOL, "esegui git status", 6))


def test_an_on_demand_tool_is_not_kept_for_a_request_it_does_not_match() -> None:
    timed = ("list_dir", "read_file", "web_search", "get_current_time")
    assert _names(tool_retrieval.select(POOL, "che ore sono?", 6, keep=timed)) == timed
    picked = _names(tool_retrieval.select(POOL, "grazie", 6, keep=timed))
    assert picked == ("list_dir", "read_file", "web_search")  # only the clock leaves


def test_a_clock_that_leaves_does_not_take_the_other_tools_with_it() -> None:
    # The whole set was dropped with it: "cosa abbiamo chiesto?" was offered
    # list_dir and read_file alone, in a conversation about the news.
    history: list[dict[str, Any]] = []
    sets: list[tuple[str, ...]] = []
    for line in (
        "dimmi le news di oggi su ucraina",
        "che giorno è domani?",
        "cosa significa?",
        "cosa abbiamo chiesto?",
        "grazie",
    ):
        previous = sets[-1] if sets else ()
        offered = offered_tools(POOL, line, max_tools=6, history=history, previous=previous)
        sets.append(_names(offered))
        history += [{"role": "user", "content": line}, {"role": "assistant", "content": "x"}]
    assert sets[0] == sets[1] == sets[2]
    assert {"get_current_time", "web_search"} <= set(sets[0])
    without_clock = tuple(name for name in sets[0] if name != "get_current_time")
    assert sets[3] == sets[4] == without_clock


def test_a_set_of_nothing_but_the_clock_is_not_kept() -> None:
    picked = _names(tool_retrieval.select(POOL, "grazie", 6, keep=("get_current_time",)))
    assert picked == ("list_dir", "read_file")


def test_a_set_that_no_longer_fits_the_profile_or_the_limit_is_not_kept() -> None:
    read = get_tools("read")
    fresh = _names(tool_retrieval.select(read, "grazie", 6))
    assert _names(tool_retrieval.select(read, "grazie", 6, keep=WEB)) == fresh
    assert len(tool_retrieval.select(POOL, "grazie", 4, keep=WEB)) <= 4


def test_a_web_conversation_changes_its_set_only_when_it_needs_a_tool() -> None:
    # Without the last set it changed on 4 of these 5 turns.
    lines = [
        "cerca le ultime notizie su anthropic",
        "apri il primo link",
        "riassumilo",
        "e su openai?",
        "grazie",
    ]
    history: list[dict[str, Any]] = []
    sets: list[tuple[str, ...]] = []
    for line in lines:
        previous = sets[-1] if sets else ()
        offered = offered_tools(POOL, line, max_tools=6, history=history, previous=previous)
        sets.append(_names(offered))
        history += [{"role": "user", "content": line}, {"role": "assistant", "content": "x"}]
    assert "web_fetch" not in sets[0]
    assert sets[1:] == [sets[1]] * 4, sets  # one change: "apri il primo link" needs web_fetch
    assert "web_fetch" in sets[1]


def _text(text: str) -> httpx.Response:
    message = {"role": "assistant", "content": text}
    usage = {"prompt_tokens": 100, "completion_tokens": 5}
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}
    )


def _runtime(tmp_path: Path) -> SessionRuntime[Any]:
    client = XllamaClient(BASE_URL, retry=RetryPolicy(sleep=lambda _s: None))
    state = ConversationState(model="m", tools="all", cwd=tmp_path, max_tools=6)

    def agent(_state: ConversationState) -> Agent:
        perms = Permissions(cwd=tmp_path, ask=None)
        return Agent(client, tools=list(POOL), permissions=perms, model="m")

    rt: SessionRuntime[Any] = SessionRuntime(client, state, session=None, agent_factory=agent)
    rt.warm_enabled, rt.backend_kind = True, "xllama"
    return rt


def _offered(call: Any) -> tuple[str, ...]:
    body = json.loads(call.request.content)
    return tuple(t["function"]["name"] for t in body.get("tools", ()))


@respx.mock
def test_the_runtime_keeps_the_set_and_warms_the_next_turn_with_it(tmp_path: Path) -> None:
    route = respx.post(CHAT_URL).mock(return_value=_text("ok"))
    rt = _runtime(tmp_path)
    rt.agent_turn("cerca le ultime notizie su anthropic")
    first = rt.state.offered
    assert "web_search" in first
    rt.warm()
    rt._await_warm(None)
    rt.agent_turn("grazie")
    turn1, warm, turn2 = (_offered(c) for c in route.calls)
    assert turn1 == warm == turn2 == first  # one prefix for the warm-up and both turns
    rt.clear()
    assert rt.state.offered == ()

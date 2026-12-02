# SPDX-License-Identifier: MIT
"""Reasoning fields, explicit language, BM25 retrieval, environment block."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import environment, language, models, tool_retrieval
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import Tool, get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"
USER = [{"role": "user", "content": "hi"}]


@respx.mock
@pytest.mark.parametrize("key", ["reasoning_content", "reasoning", "thinking"])
def test_reasoning_field_json(key: str) -> None:
    msg = {"role": "assistant", "content": "Ciao!", key: "the user greets"}
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": msg}]})
    )
    with XllamaClient(BASE_URL) as client:
        done = client.complete(USER)
    assert (done.content, done.reasoning) == ("Ciao!", "the user greets")


@respx.mock
def test_reasoning_deltas_in_sse_are_not_answer_text() -> None:
    frames = [
        {"choices": [{"delta": {"reasoning_content": "thinking…"}}]},
        {"choices": [{"delta": {"content": "Ciao"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )
    )
    with XllamaClient(BASE_URL) as client:
        events = list(client.stream(USER))
    assert "".join(e.text for e in events) == "Ciao"
    assert "".join(e.reasoning for e in events) == "thinking…"


@respx.mock
def test_keep_reasoning_follows_the_profile(tmp_path: Path) -> None:
    msg = {"role": "assistant", "content": "done", "reasoning_content": "why"}
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": msg}]})
    )
    for keep in (True, False):
        prof = models.resolve(
            "m", backend="openai", overrides={"keep_reasoning": keep}, database={}
        )
        with XllamaClient(BASE_URL) as client:
            agent = Agent(client, tools=[], permissions=Permissions(cwd=tmp_path), profile=prof)
            stored = agent.run("x").new_messages[-1]
        assert ("reasoning_content" in stored) is keep


def test_language_setting() -> None:
    assert language.normalize("IT") == "it" and language.normalize("it-IT") == "it"
    assert language.normalize("Italian") == "it" and language.normalize("") is None
    assert language.instruction("it") == " Reply in Italian." and language.instruction(None) == ""


def test_language_from_config(tmp_path: Path) -> None:
    from xllama_remote.api.config import resolve, save_profile

    path = tmp_path / "c.toml"
    save_profile("x", "http://h.invalid:1", make_default=True, config_path=path)
    path.write_text(path.read_text() + 'language = "it"\n')
    assert resolve(config_path=path, environ={}).language == "it"
    assert resolve(config_path=path, environ={"XLR_LANG": "es"}).language == "es"


def _tool(name: str, description: str) -> Tool:
    return Tool(name, description, {"type": "object", "properties": {}}, "read", lambda a, c: "")


def test_bm25_keeps_core_and_ranks_the_rest() -> None:
    extra = [
        _tool("weather_now", "Current weather for a city."),
        _tool("send_email", "Send an email to someone."),
        _tool("calendar_add", "Add an event to the calendar."),
    ]
    tools = [*get_tools("read"), *extra]
    picked = [t.name for t in tool_retrieval.select(tools, "what's the weather in Rome?", 3)]
    assert picked == ["list_dir", "read_file", "weather_now"]
    assert len(tool_retrieval.select(get_tools("read"), "list files", 6)) == 3


def test_short_follow_up_retrieves_by_the_previous_request() -> None:
    from xllama_remote.harness.turn import offered_tools, retrieval_query

    history = [
        {"role": "user", "content": "what's the weather in Rome?"},
        {"role": "assistant", "content": "I can't check."},
        {"role": "user", "content": environment.TAG + "\n</environment_context>"},
    ]
    # The previous request always comes first; environment blocks are skipped.
    assert retrieval_query("try again", history) == "what's the weather in Rome?\ntry again"
    assert retrieval_query("and in Milan next week", history).endswith("\nand in Milan next week")
    assert retrieval_query("riprova", []) == "riprova"
    assert retrieval_query("riprova", None) == "riprova"
    tools = [*get_tools("read"), _tool("weather_now", "Current weather for a city.")]
    picked = [t.name for t in offered_tools(tools, "riprova", max_tools=3, history=history)]
    assert picked == ["list_dir", "read_file", "weather_now"]


def test_bm25_indexes_parameter_names_and_descriptions() -> None:
    fetch = Tool(
        "fetch",
        "Fetches content.",
        {"type": "object", "properties": {"url": {"type": "string", "description": "page URL"}}},
        "read",
        lambda a, c: "",
    )
    tools = [*get_tools("read"), _tool("send_email", "Send an email."), fetch]
    assert "url" in tool_retrieval.document(fetch)
    picked = [t.name for t in tool_retrieval.select(tools, "open this url", 3)]
    assert picked[-1] == "fetch"


def test_bm25_ties_keep_profile_order() -> None:
    tools = [*get_tools("read"), _tool("zeta", "Weather."), _tool("alpha", "Weather.")]
    picked = [t.name for t in tool_retrieval.select(tools, "weather", 3)]
    assert picked == ["list_dir", "read_file", "zeta"]


def test_a_request_that_matches_nothing_gets_the_core_tools_only() -> None:
    """Not the first tools of the profile: "ciao" on ``-t all`` with 6 slots
    offered write_file and run_shell for being early in the list."""
    tools = [*get_tools("all", web=True), _tool("zeta", "Unrelated.")]
    for prompt in ("nothing matches", "ciao", "ok", "grazie", "riprova"):
        picked = [t.name for t in tool_retrieval.select(tools, prompt, 6)]
        assert picked == ["list_dir", "read_file"], (prompt, picked)
    # A set that fits is offered whole, matched or not (minus on-demand tools).
    small = get_tools("read")
    assert [t.name for t in tool_retrieval.select(small, "ciao", 6)] == [
        "list_dir",
        "read_file",
        "grep",
    ]


@pytest.mark.parametrize(
    "prompt",
    [
        "what is the capital of France?",
        "list the directory",
        "search the files for the word deploy",
        "read the file",
        "and what is inside docs?",
    ],
)
def test_function_words_do_not_match_a_tool(prompt: str) -> None:
    """ "the" is in get_current_time's description: it matched any English request."""
    picked = [t.name for t in tool_retrieval.select(get_tools("all", web=True), prompt, 9)]
    assert "get_current_time" not in picked, picked


def test_a_url_in_the_request_retrieves_url_tools() -> None:
    """retrieval-9 (suite v1): "the" and the URL's pieces ranked Slack, the
    browser and the calendar above fetch, which was not offered."""
    from xllama_remote.harness.evals.extra_tools import EXTRA

    pool = [*get_tools("read"), *EXTRA]
    for prompt in (
        "download the page https://example.com",
        "leggi la pagina https://example.com",
        "ouvre la page https://example.com dans le navigateur",
    ):
        picked = [t.name for t in tool_retrieval.select(pool, prompt, 6)]
        assert {"fetch", "browser_navigate"} <= set(picked), (prompt, picked)
        assert "slack_post_message" not in picked and "list_events" not in picked, picked


@pytest.mark.parametrize(
    "prompt",
    ["ciao, come stai?", "ciao", "ok", "buongiorno", "hello, how are you?", "grazie", "thanks"],
)
def test_on_demand_tool_is_left_out_of_requests_it_does_not_match(prompt: str) -> None:
    """get_current_time repeats the environment block: greetings called it (suite v1)."""
    for profile in ("read", "edit", "shell", "web", "all"):
        tools = get_tools(profile, web=True)
        picked = [t.name for t in tool_retrieval.select(tools, prompt, len(tools))]
        assert "get_current_time" not in picked and picked, (profile, picked)


@pytest.mark.parametrize(
    "prompt",
    [
        "che ore sono?",
        "what time is it?",
        "che giorno è oggi?",
        "what's today's date?",
        "wie spät ist es gerade?",
        "qué hora es?",
        "what time zone am I in?",
    ],
)
def test_on_demand_tool_is_offered_to_requests_about_the_time(prompt: str) -> None:
    for profile in ("read", "all"):
        tools = get_tools(profile, web=True)
        picked = [t.name for t in tool_retrieval.select(tools, prompt, len(tools))]
        assert "get_current_time" in picked, (profile, picked)


def test_on_demand_follows_the_previous_request() -> None:
    from xllama_remote.harness.turn import offered_tools

    history = [{"role": "user", "content": "che ore sono?"}, {"role": "assistant", "content": "…"}]
    picked = [
        t.name for t in offered_tools(get_tools("read"), "e a Tokyo?", max_tools=6, history=history)
    ]
    assert picked == ["list_dir", "read_file", "grep", "get_current_time"]
    picked = [t.name for t in offered_tools(get_tools("read"), "ciao", max_tools=6)]
    assert picked == ["list_dir", "read_file", "grep"]


def test_on_demand_is_a_tool_flag_not_a_name() -> None:
    clock = Tool(
        "clock", "Tell the time.", {"type": "object"}, "read", lambda a, c: "", on_demand=True
    )
    tools = [*get_tools("read"), clock]
    assert clock not in tool_retrieval.select(tools, "hello", 9)
    assert clock in tool_retrieval.select(tools, "tell me the time", 9)


def test_environment_block() -> None:
    now = datetime(2026, 11, 25, 14, 29, tzinfo=timezone(timedelta(hours=1)))
    text = environment.block(Path("/tmp/x"), now=now)
    assert "<current_date>2026-11-25T14:29+01:00</current_date>" in text
    assert f"<cwd>{Path('/tmp/x')}</cwd>" in text and "<os>" in text  # the OS's own spelling


def test_language_coverage_from_profile() -> None:
    prof = models.resolve("lfm25-350m", backend="xllama", overrides={})
    assert prof.covers("it") is False and prof.covers("fr") is True


def test_language_styles_mirror_and_system_locale() -> None:
    assert language.instruction("it", "short") == " Reply in Italian."
    full = language.instruction("it", "full")
    assert full.startswith(" Always reply in Italian, even if the user writes")
    assert "file paths" in full
    assert language.instruction(None, mirror=True) == language.MIRROR
    assert language.instruction(None, mirror=False) == ""
    assert language.from_locale({"LC_ALL": "", "LANG": "it_IT.UTF-8"}) == "it"
    assert language.from_locale({"LC_MESSAGES": "C.UTF-8"}) is None
    assert language.from_locale({"LANG": "en_US.UTF-8"}) is None
    assert language.normalize("auto") is None


@respx.mock
def test_reasoning_model_gets_its_budget_and_an_empty_cutoff_is_truncated(
    tmp_path: Path,
) -> None:
    from xllama_remote.harness.agent_types import AgentEvent
    from xllama_remote.harness.context import estimate_tokens

    msg = {"role": "assistant", "content": None, "reasoning_content": "Let me recall the hymn"}
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "length"}]}
        )
    )
    prof = models.resolve(
        "m", backend="openai", overrides={"reasoning": True, "n_ctx": 2048}, database={}
    )
    events: list[AgentEvent] = []
    with XllamaClient(BASE_URL) as client:
        agent = Agent(
            client,
            tools=[],
            permissions=Permissions(cwd=tmp_path),
            profile=prof,
            on_event=events.append,
        )
        result = agent.run("dimmi l'inno di Mameli")
    sent = json.loads(route.calls[0].request.content)
    prompt = estimate_tokens(sent["messages"])
    room = 2048 - prompt - models.BUDGET_MARGIN
    assert sent["max_tokens"] == min(models.REASONING_REPLY_TOKENS, room) > 512
    assert result.final == "" and result.new_messages[-1]["content"] == ""  # never null
    assert result.stopped == "truncated"
    kinds = {e.kind: e.message for e in events}
    assert kinds["reasoning"] == "Let me recall the hymn"  # shown with /thinking on
    assert "spent all" in kinds["warning"] and str(sent["max_tokens"]) in kinds["warning"]


def test_selected_tools_keep_profile_order_for_a_stable_prefix() -> None:
    tools = [
        *get_tools("read"),
        _tool("alpha", "Weather."),
        _tool("beta", "Weather weather forecast for a city."),
    ]
    ranked = [t.name for t in tool_retrieval.rank(tools, "weather forecast")]
    assert ranked.index("beta") < ranked.index("alpha")  # beta scores higher...
    picked = [t.name for t in tool_retrieval.select(tools, "weather forecast", 4)]
    assert picked == ["list_dir", "read_file", "alpha", "beta"]  # ...but order is the profile's


@pytest.mark.parametrize(
    ("prompt", "tool"),
    [
        ("cerca online ultime news su anthropic stocks", "web_search"),
        ("search the web for the latest anthropic stock news", "web_search"),
        ("busca en internet las últimas noticias", "web_search"),
        ("apri https://docs.python.org/3/ e riassumila", "web_fetch"),
        ("esegui git status", "run_shell"),
        ("wie spät ist es?", "get_current_time"),
    ],
)
def test_retrieval_understands_the_users_language(prompt: str, tool: str) -> None:
    """All built-in tools on a 6-tool model: the words people type, in their language."""
    picked = [t.name for t in tool_retrieval.select(get_tools("all", web=True), prompt, 6)]
    assert tool in picked, picked


def test_retrieval_words_are_never_sent_to_the_model() -> None:
    tool = {t.name: t for t in get_tools("all", web=True)}["web_search"]
    assert "notizie" in tool.doc and "notizie" not in str(tool.schema())

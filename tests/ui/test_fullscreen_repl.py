# SPDX-License-Identifier: MIT
"""The fullscreen transcript receives provisional deltas and a single settled reply."""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
import pytest
from tests.api.test_client_contract import _chunk, _sse
from tests.conftest import BASE_URL

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.permissions import Permissions
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.transcript import WriteRole


class Screen:
    def __init__(self) -> None:
        self.transcript = ""
        self.previews: list[str] = []
        self.phases: list[str] = []

        self.roles: list[str] = []
        self.recorded: list[str] = []
        self.outputs: list[tuple[str, str]] = []
        self.next_session: str | None = None

    def write(self, text: str, *, role: WriteRole = "system") -> None:
        self.transcript += text
        self.roles.append(role)

    def record(self, text: str, *, role: WriteRole = "system") -> None:
        self.transcript += text
        self.roles.append(role)
        self.recorded.append(text)

    def keep_output(self, call: str, text: str) -> None:
        self.outputs.append((call, text))

    def write_user(self, text: str) -> None:
        self.transcript += text + "\n"
        self.roles.append("user")

    def write_answer(self, text: str, *, complete: bool = True) -> None:
        self.previews.append("")
        self.transcript += text + "\n"
        self.roles.append("assistant" if complete else "partial")

    def clear_transcript(self) -> None:
        self.transcript = ""
        self.roles.clear()
        self.previews.clear()

    def preview(self, text: str) -> None:
        self.previews.append(text)

    def phase(self, text: str) -> None:
        self.phases.append(text)

    def choose_session(self, sessions, current, delete):  # type: ignore[no-untyped-def]
        self.session_choice = (sessions, current, delete)
        return self.next_session

    def choose_model(
        self,
        rows: Sequence[ModelChoice],
        current: str | None,
        profile_for: Callable[[str], ModelProfile] | None,
    ) -> str | None:
        return next(row.id for row in rows if row.on_backend and row.id != current)


@pytest.mark.parametrize("tools", ["none", "read"])
@pytest.mark.parametrize("thinking", [True, False])
def test_deltas_reach_fullscreen_before_one_final_copy(
    tmp_path: Path, tools: str, thinking: bool
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse(
            _chunk({"content": "<thi"}),
            _chunk({"content": "nk>private thought</think>first"}),
            _chunk({"content": " second\x1b[31m"}, finish="stop"),
            "data: [DONE]\n\n",
        )

    out, err = io.StringIO(), io.StringIO()
    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="m", tools=tools),
            agent_factory=lambda _: Agent(client, tools=[], permissions=Permissions(tmp_path)),
            out=out,
            err=err,
            session=None,
            stream_agent=True,
        )
        screen = Screen()
        repl.attach_screen(screen)
        repl.startup()
        if thinking:
            repl.process_line("/thinking on")
        assert repl.process_line("hi")
        assert not repl.process_line("/exit")
    assert "first" in screen.previews and "first second[31m" in screen.previews
    assert screen.previews[-1] == ""
    assert screen.roles.count("assistant") == 1
    assert screen.roles.count("user") == 1
    assert ("thinking" in screen.roles) == thinking
    assert screen.transcript.count("first second[31m") == 1
    assert screen.transcript.count("private thought") == int(thinking)
    assert "\x1b" not in screen.transcript and "\x1b" not in "".join(screen.previews)
    assert screen.phases and screen.phases[-1] == ""
    assert not (out.getvalue() or err.getvalue())


@pytest.mark.parametrize(
    "usage,share",
    [
        ({"prompt_tokens": 200, "cached_tokens": 150}, "75%"),
        ({"prompt_tokens": 200, "cached_tokens": 0}, "0%"),
        ({"prompt_tokens": 0, "cached_tokens": 0}, None),
        ({"prompt_tokens": 200}, None),
    ],
)
def test_fullscreen_reply_shows_duration_and_status_reports_reuse(
    usage: dict[str, int], share: str | None
) -> None:
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            ReplState(model="m"),
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
            agent_factory=lambda _: pytest.fail("unexpected inference"),
        )
        screen = Screen()
        repl.attach_screen(screen)
        repl.last_seconds = 2.34
        repl.last_usage = ("m", usage)
        repl._footer(usage)
        assert screen.transcript == "2.3 s\n"
        repl.process_line("/status")
        if share is None:
            assert "cache reuse" not in screen.transcript
        else:
            assert f"cache reuse {share}" in screen.transcript


def test_fullscreen_model_selection_commands_and_events_use_screen(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            ReplState(model="current"),
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
            agent_factory=lambda _: pytest.fail("command started inference"),
        )
        repl.list_models = lambda: [ModelInfo("current"), ModelInfo("new")]
        screen = Screen()
        repl.attach_screen(screen)
        repl.process_line("/model")
        repl.process_line("/status")
        repl.agent_event(AgentEvent("tool_result", "one\r\ntwo\nthree\nfour\nfive", {}))
        repl.process_line("/unknown")
    assert repl.state.model == "new" and "Model: new" in screen.transcript
    assert "one" in screen.transcript and "1 more lines" in screen.transcript
    assert "five" not in screen.transcript and "\r" not in screen.transcript
    assert "user" not in screen.roles
    assert "tool" in screen.roles and "error" in screen.roles
    assert "unknown command" in screen.transcript
    assert not capsys.readouterr().err


@pytest.mark.parametrize("tools", ["none", "read"])
def test_daemon_repl_previews_deltas_then_commits_the_reply(tmp_path: Path, tools: str) -> None:
    from tests.daemon.test_sessions import Console, _setup

    from xllama_remote.daemon.client import DaemonClient
    from xllama_remote.daemon.remote import RemoteRuntime

    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse(
            _chunk({"reasoning_content": "hidden"}),
            _chunk({"content": "first"}),
            _chunk({"content": " second"}, finish="stop"),
            "data: [DONE]\n\n",
        )

    http, _, store, _ = _setup(tmp_path, Console(handler))
    sid = http.post("/v1/sessions", json={"tools": tools, "cwd": str(tmp_path)}).json()["id"]
    state = ReplState(model="m", tools=tools)
    runtime = RemoteRuntime(DaemonClient.over(http), state, sid)
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            state,
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
            agent_factory=lambda _: pytest.fail("ran the daemon's agent locally"),
            runtime=runtime,
            stream_agent=True,
        )
        screen = Screen()
        repl.attach_screen(screen)
        assert repl.process_line("hello")
    assert "first" in screen.previews and screen.previews[-1] == ""
    assert screen.roles.count("assistant") == 1
    assert screen.transcript.count("first second") == 1
    assert "hidden" not in screen.transcript
    assert store.load(sid).messages[-1]["content"] == "first second"


@pytest.mark.parametrize("tools", ["none", "read"])
def test_incomplete_stream_retains_partial_answer_and_leaves_history_untouched(
    tmp_path: Path, tools: str
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse(_chunk({"content": "start"}))

    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="m", tools=tools),
            agent_factory=lambda _: Agent(client, tools=[], permissions=Permissions(tmp_path)),
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
            stream_agent=True,
        )
        screen = Screen()
        repl.attach_screen(screen)
        assert repl.process_line("hi")
    assert screen.previews[-1] == ""
    assert "partial" in screen.roles and "assistant" not in screen.roles
    assert screen.transcript.count("start") == 1 and "without data: [DONE]" in screen.transcript
    assert repl.state.history == []


def test_quiet_turn_shows_which_model_is_pending_and_cancel_is_a_normal_interruption() -> None:
    from xllama_remote.harness.cancel import CancelToken

    screen = Screen()
    cancel = CancelToken()

    def handler(_request: httpx.Request) -> httpx.Response:
        cancel.cancel()
        return _sse(_chunk({"content": "unsaved"}, finish="stop"), "data: [DONE]\n\n")

    with XllamaClient(BASE_URL, transport=httpx.MockTransport(handler)) as client:
        repl = Repl(
            client,
            ReplState(model="my-model", tools="none"),
            agent_factory=lambda _: pytest.fail("tools off"),
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
        )
        repl.cancel = cancel
        repl.startup_notes.append("attached to local daemon")
        repl.attach_screen(screen)
        repl.startup()
        repl.process_line("hi")
    assert "attached to local daemon" in screen.transcript and "/help" not in screen.transcript
    assert "Waiting for my-model…" in screen.phases
    assert "interrupted" in screen.transcript and "error" not in screen.roles
    assert repl.state.history == []

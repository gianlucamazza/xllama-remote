# SPDX-License-Identifier: MIT
"""/sessions and /new inside the chat: pick, open, delete, start anew."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tests.conftest import BASE_URL, cli_output
from tests.ui.test_fullscreen_repl import Screen
from typer.testing import CliRunner

from xllama_remote.api.client import XllamaClient
from xllama_remote.cli import app
from xllama_remote.cli import repl_launch as run_mod
from xllama_remote.harness.sessions import SessionInfo, SessionStore
from xllama_remote.ui.picker import run_picker
from xllama_remote.ui.repl import Relaunch, Repl, ReplState
from xllama_remote.ui.session_picker import session_picker_layout

NOW = time.time()
SESSIONS = [
    SessionInfo("20261130-aaaa", "m", "first chat", NOW - 50, NOW - 50, 4),
    SessionInfo("20261130-bbbb", "m", "second chat", NOW - 10, NOW - 10, 2),
    SessionInfo("20261129-cccc", "m", "old chat", NOW - 900, NOW - 900, 8),
]


class _Current:
    id = "20261130-bbbb"


def _repl(screen: Screen | None = None) -> tuple[Repl, list[str]]:
    deleted: list[str] = []
    repl = Repl(
        XllamaClient(BASE_URL),
        ReplState(model="m", tools="read"),
        out=io.StringIO(),
        err=io.StringIO(),
        session=None,
        agent_factory=lambda _: pytest.fail("unexpected inference"),
    )
    repl.runtime.session = _Current()  # type: ignore[attr-defined]
    repl.list_sessions = lambda: list(SESSIONS)
    repl.delete_session = deleted.append
    if screen is not None:
        repl.attach_screen(screen)
    return repl, deleted


def test_sessions_id_or_prefix_relaunches_and_errors_are_named() -> None:
    repl, _ = _repl()
    assert repl.process_line("/sessions 20261130-a") is False
    assert repl.relaunch == Relaunch("20261130-aaaa")
    repl.relaunch = None
    assert repl.process_line("/sessions 20261130") is True  # two match
    assert repl.process_line("/sessions zzz") is True
    assert repl.process_line("/sessions 20261130-bbbb") is True  # this chat
    err = repl.err.getvalue()  # type: ignore[attr-defined]
    assert "2 sessions matching 20261130" in err and "no session matching zzz" in err
    assert "That is this chat's session." in repl.out.getvalue()  # type: ignore[attr-defined]
    assert repl.relaunch is None


def test_plain_list_marks_this_chat_and_new_keeps_tools_and_folder(tmp_path: Path) -> None:
    repl, _ = _repl()
    repl.process_line("/sessions")
    lines = repl.out.getvalue().splitlines()  # type: ignore[attr-defined]
    assert lines[0].startswith("20261130-bbbb") and lines[0].endswith("[this chat]")
    assert lines[-1] == "Open one with /sessions ID."
    repl.state.cwd = tmp_path
    assert repl.process_line("/new") is False
    assert repl.relaunch == Relaunch(None, model="m", tools="read", cwd=tmp_path)


def test_fullscreen_picker_choice_and_delete_callback() -> None:
    screen = Screen()
    repl, deleted = _repl(screen)
    screen.next_session = "20261129-cccc"
    assert repl.process_line("/sessions") is False
    assert repl.relaunch == Relaunch("20261129-cccc")
    sessions, current, delete = screen.session_choice
    assert current == "20261130-bbbb" and len(sessions) == 3
    assert delete(SESSIONS[0]) is None and deleted == ["20261130-aaaa"]


def test_picker_deletes_on_a_second_del_and_never_this_chat() -> None:
    deleted: list[str] = []

    def delete(item: SessionInfo) -> str | None:
        deleted.append(item.id)
        return None

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        # Starts on this chat (bbbb): Del twice is refused; ↓ to aaaa, Del twice deletes;
        # then Enter opens what is selected.
        inp.send_text("\x1b[3~\x1b[3~" + "\x1b[B" + "\x1b[3~\x1b[3~" + "\r")
        chosen = run_picker(
            lambda finish: session_picker_layout(
                SESSIONS, finish, current="20261130-bbbb", delete=delete
            ),
            color=False,
        )
    assert deleted == ["20261130-aaaa"]
    assert chosen is not None and chosen.id == "20261129-cccc"


def test_launch_repl_opens_the_next_session_until_none(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    answers = [Relaunch("20261130-aaaa"), Relaunch(None, model="m", tools="read"), None]

    def once(_st: Any, **kw: Any) -> Relaunch | None:
        calls.append(kw)
        return answers[len(calls) - 1]

    monkeypatch.setattr(run_mod, "_launch_once", once)
    run_mod.launch_repl(None, tools="all", accept_edits=True, cont=True)  # type: ignore[arg-type]
    assert [(c["cont"], c["cid"], c["tools"], c["accept_edits"]) for c in calls] == [
        (True, None, "all", True),
        (False, "20261130-aaaa", None, False),
        (False, None, "read", False),
    ]


@respx.mock
def test_sessions_command_reopens_another_saved_session(
    runner: CliRunner, configured_env: str
) -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    respx.get(f"{BASE_URL.removesuffix('/v1')}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "lfm25-350m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    store = SessionStore()
    other = store.create("lfm25-350m", tools="none")
    other.append({"role": "user", "content": "the other chat"})
    result = runner.invoke(
        app, ["-t", "none", "--no-daemon"], input=f"/sessions {other.id}\n/exit\n"
    )
    assert result.exit_code == 0, cli_output(result)
    assert f"({other.id})" in cli_output(result)  # resumed “…” (id)

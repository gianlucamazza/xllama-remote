# SPDX-License-Identifier: MIT
"""A complete transcript: resumed tool activity, whole tool outputs behind
Ctrl+O, and highlighted code blocks."""

from __future__ import annotations

import io
import json
import threading
import time

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from tests.conftest import BASE_URL
from tests.ui.test_fullscreen_repl import Screen

from xllama_remote.api.client import XllamaClient
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.sessions import display_timeline
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.transcript import _Markdown

HISTORY = [
    {"role": "system", "content": "rules"},
    {"role": "user", "content": "<environment_context>cwd</environment_context>"},
    {"role": "user", "content": "what is here?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "list_dir", "arguments": json.dumps({"path": "."})}},
            {"function": {"name": "broken", "arguments": "{not json"}},
        ],
    },
    {"role": "tool", "content": "a.txt\nb.txt\nc.txt\nd.txt\ne.txt\nf.txt"},
    {"role": "assistant", "content": "Six files."},
    {"role": "user", "content": "and then?"},
]


def test_timeline_keeps_tool_activity_in_order() -> None:
    kinds = [(kind, text) for kind, text, _ in display_timeline(HISTORY)]
    assert kinds == [
        ("user", "what is here?"),
        ("tool_call", "list_dir"),
        ("tool_call", "broken"),
        ("tool_result", "a.txt\nb.txt\nc.txt\nd.txt\ne.txt\nf.txt"),
        ("assistant", "Six files."),
        ("user", "and then?"),
        ("no_reply", ""),
    ]
    calls = [data for kind, _, data in display_timeline(HISTORY) if kind == "tool_call"]
    assert calls == [{"tool": "list_dir", "args": {"path": "."}}, {"tool": "broken", "args": {}}]


def test_resumed_fullscreen_shows_tools_and_keeps_whole_outputs() -> None:
    screen = Screen()
    with XllamaClient(BASE_URL) as client:
        state = ReplState(model="m")
        state.history = list(HISTORY)  # type: ignore[assignment]
        repl = Repl(
            client,
            state,
            out=io.StringIO(),
            err=io.StringIO(),
            session=None,
            agent_factory=lambda _: pytest.fail("unexpected inference"),
        )
        repl.attach_screen(screen)
        repl._replay(screen)
        repl.agent_event(AgentEvent("tool_call", "read_file", {"tool": "read_file", "args": {}}))
        repl.agent_event(AgentEvent("tool_result", "whole\ntext", {}))
    assert "● list_dir path=." in screen.transcript and "… 2 more lines" in screen.transcript
    assert "Six files." in screen.transcript and "[no saved reply]" in screen.transcript
    assert "environment_context" not in screen.transcript
    assert screen.outputs == [
        ("● list_dir path=.", "a.txt\nb.txt\nc.txt\nd.txt\ne.txt\nf.txt"),
        ("● read_file", "whole\ntext"),
    ]


def test_ctrl_o_opens_the_whole_output_and_esc_returns() -> None:
    seen: list[str] = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        assert "Ctrl+O" not in "".join(f[1] for f in chat._status(120))
        chat.keep_output("● read_file path=a", "line 1\nline 2")
        chat.keep_output("● list_dir", "x")
        assert "Ctrl+O tool output" in "".join(f[1] for f in chat._status(120))

        def drive() -> None:
            time.sleep(0.2)
            inp.send_text("\x0f")  # Ctrl+O
            time.sleep(0.2)
            seen.append("viewer" if chat._app.layout is not chat._layout else "chat")
            inp.send_text("\x1b[D")  # ← to the older output
            time.sleep(0.4)
            inp.send_text("\x1b")
            time.sleep(0.4)
            seen.append("viewer" if chat._app.layout is not chat._layout else "chat")
            inp.send_text("\x04")

        threading.Thread(target=drive, daemon=True).start()
        chat.run(lambda _line: None, lambda: None)
    assert seen == ["viewer", "chat"]


def test_code_blocks_are_highlighted_and_prose_stays_uncoloured() -> None:
    doc = _Markdown("Some **bold** prose.\n\n```python\ndef f():\n    return 1\n```\n")
    rows = doc.rows(Console(width=60))
    styles = {style for row in rows for style, *_ in row}
    assert any(style.startswith("fg:ansi") for style in styles)
    prose = rows[0]
    assert all("fg:" not in style for style, *_ in prose)
    assert "".join(text for _, text, *_ in rows[2]) == "│ def f():"
    plain = _Markdown("```\nno language\n```\n").rows(Console(width=60))
    assert all("fg:" not in style for row in plain for style, *_ in row)

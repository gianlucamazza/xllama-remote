# SPDX-License-Identifier: MIT
"""A complete transcript: resumed tool activity, whole tool outputs behind
Ctrl+O, and highlighted code blocks."""

from __future__ import annotations

import io
import json
import threading

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.application.current import set_app
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import DummyOutput
from tests.conftest import BASE_URL
from tests.support.screen import Screen
from tests.support.wait import until

from xllama_remote.api.client import XllamaClient
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.sessions import display_timeline
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.transcript import _layout_console, _Markdown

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
        state.history = list(HISTORY)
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

        def heading() -> str:
            """The viewer's title line ('' when the viewer is not open)."""
            for window in chat._app.layout.walk():
                content = getattr(window, "content", None)
                if isinstance(content, FormattedTextControl) and callable(content.text):
                    text = content.text()
                    if isinstance(text, str) and text.startswith("Tool output"):
                        return text
            return ""

        failed: list[BaseException] = []

        def press(key: Keys) -> None:
            # The key itself, on the chat's own loop: what is tested is the
            # viewer's bindings, not how a terminal spells the key (Windows'
            # pipe input lost the escape sequence of an arrow).
            def feed() -> None:
                with set_app(chat._app):  # this thread's context has no app
                    chat._app.key_processor.feed(KeyPress(key))
                    chat._app.key_processor.process_keys()

            loop = chat._app.loop
            assert loop is not None
            loop.call_soon_threadsafe(feed)

        def drive() -> None:
            try:
                # Drawn once: the keys go to what is on screen.
                assert until(lambda: chat._app.render_counter > 0), "not drawn"
                press(Keys.ControlO)  # Ctrl+O: the newest output
                assert until(lambda: "2/2" in heading()), "open: " + heading()
                seen.append(heading().split("   ")[1])
                press(Keys.Left)  # ← to the older output
                assert until(lambda: "1/2" in heading()), (
                    "older: "
                    + heading()
                    + repr(
                        (
                            chat._app.key_processor.key_buffer,
                            [
                                (b.keys, getattr(b.handler, "__qualname__", b.handler))
                                for b in chat._app.key_processor._get_matches([KeyPress(Keys.Left)])
                            ],
                            chat._app.layout.current_window,
                        )
                    )
                )
                seen.append(heading().split("   ")[1])
                press(Keys.Escape)
                assert until(lambda: chat._app.layout is chat._layout), "closed: " + heading()
                seen.append("viewer" if chat._app.layout is not chat._layout else "chat")
            except BaseException as exc:  # reported below, after the chat has ended
                failed.append(exc)
            finally:
                # End the chat whatever happened here, so a failure is reported
                # instead of a test that never returns.
                if (loop := chat._app.loop) is not None:
                    loop.call_soon_threadsafe(chat._app.exit)

        threading.Thread(target=drive, daemon=True).start()
        chat.run(lambda _line: None, lambda: None)
    assert not failed, failed
    assert seen == ["2/2", "1/2", "chat"]


def test_code_blocks_are_highlighted_and_prose_stays_uncoloured() -> None:
    doc = _Markdown("Some **bold** prose.\n\n```python\ndef f():\n    return 1\n```\n")
    rows = doc.rows(_layout_console(60))
    styles = {style for row in rows for style, *_ in row}
    assert any(style.startswith("fg:ansi") for style in styles)
    prose = rows[0]
    assert all("fg:" not in style for style, *_ in prose)
    assert "".join(text for _, text, *_ in rows[2]) == "│ def f():"
    plain = _Markdown("```\nno language\n```\n").rows(_layout_console(60))
    assert all("fg:" not in style for row in plain for style, *_ in row)

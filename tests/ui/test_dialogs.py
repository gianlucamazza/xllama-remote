# SPDX-License-Identifier: MIT
from __future__ import annotations

import asyncio
import threading

from prompt_toolkit.application import Application, create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import resolve
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.ui.dialogs import confirmation_layout
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.model_picker import model_picker_layout


class Narrow(DummyOutput):
    def get_size(self) -> Size:
        return Size(rows=8, columns=32)


def page_text(app: Application) -> str:
    screen = app.renderer.last_rendered_screen
    assert screen is not None
    size = app.output.get_size()
    return "\n".join(
        "".join(screen.data_buffer[y][x].char for x in range(size.columns))
        for y in range(size.rows)
    )


def test_approval_keeps_decisions_visible_while_reading_a_long_command() -> None:
    pages: list[str] = []
    request = ApprovalRequest("run_shell", "/repo/[work]", "echo long-argument\n" * 9 + "LAST-LINE")
    with create_pipe_input() as inp, create_app_session(input=inp, output=Narrow()):

        def on_render(app: Application[bool]) -> None:
            if app.is_done:
                return
            page = page_text(app)
            pages.append(page)
            inp.send_text("\r" if "LAST-LINE" in page or len(pages) > 10 else "\x1b[6~")

        layout = confirmation_layout(request, lambda value: app.exit(result=value), lambda: None)
        app: Application[bool] = Application(
            layout=layout, full_screen=True, after_render=on_render
        )
        assert app.run() is False
    assert "Tool approval" in pages[0] and "/repo/[work]" in pages[0]
    assert "LAST-LINE" in pages[-1]
    assert all("Enter deny (default)" in page and "Alt+Y allow" in page for page in pages)


def test_model_details_remain_readable_when_id_and_profile_do_not_fit() -> None:
    name = "vendor/" + "long-model-" * 9 + "VERSION"
    row = ModelChoice(name, "Display name", False, True, True)
    pages: list[str] = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=Narrow()):

        def on_render(app: Application[str | None]) -> None:
            if app.is_done:
                return
            page = page_text(app)
            pages.append(page)
            inp.send_text("\r" if "reasoning" in page or len(pages) > 20 else "\x1b[6~")

        layout = model_picker_layout(
            [row],
            name,
            lambda _: "Context 4096 tokens · reasoning",
            lambda value: app.exit(result=value),
        )
        app: Application[str | None] = Application(
            layout=layout, full_screen=True, after_render=on_render
        )
        assert app.run() == name
    assert "Choose model" in pages[0] and "Enter keep" in pages[0]
    shown = "\n".join(pages)
    assert all(field in shown for field in ("VERSION", "Display name", "[this chat]", "reasoning"))


def test_escape_from_model_picker_restores_editor_before_next_slash_command() -> None:
    row = ModelChoice("model", None, False, True, True)
    submissions: list[str] = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        # The VT parser first distinguishes Escape from a partial arrow-key sequence.
        chat._app.ttimeoutlen = 0.02

        def pick() -> None:
            chat.choose_model(
                [row], row.id, lambda model: resolve(model, backend="openai", database={})
            )
            chat.finish()

        worker = threading.Thread(target=pick)
        opened = False

        def on_render(_app: Application[None]) -> None:
            nonlocal opened
            if chat._app.layout is not chat._layout and not opened:
                opened = True
                inp.send_text("\x1b")
                loop = asyncio.get_running_loop()
                loop.call_later(0.12, inp.send_text, "/clear\r")
                loop.call_later(2, chat.stop)

        def submit(command: str) -> None:
            submissions.append(command)
            if command == "/model":
                worker.start()
            else:
                chat.stop()

        chat._app.after_render += on_render
        inp.send_text("/model\r")
        chat.run(submit, lambda: None)
        worker.join(2)
    assert submissions == ["/model", "/clear"]


def test_command_results_page_and_dismiss_independently_of_chat() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=Narrow()):
        chat = FullscreenChat(lambda: "model", tuple)
        chat._app.ttimeoutlen = chat._app.timeoutlen = 0.02
        chat.write_user("previous message")
        chat.write_answer("previous reply")
        pages: list[str] = []
        inputs = iter(["/h\r", "\x1b[6~", "draft\x1b", "\r", "/invalid\r", "next\r"])
        submissions: list[str] = []

        def submit(line: str) -> None:
            submissions.append(line)
            if line == "/h":
                chat.write("first result\nsecond result\nthird result\n")
            elif line == "/invalid":
                chat.write("unknown command\n", role="error")
            else:
                chat.write_user(line)
            chat.finish()

        def on_render(app: Application[None]) -> None:
            if app.is_done:
                return
            view = page_text(app)
            expected = [
                "previous reply",
                "first result",
                "third result",
                "xlr › draft",
                "You\n",
                "unknown command",
                "next",
            ]
            # Wait for the standalone Escape to be distinguished from Alt+Enter.
            step = len(pages)
            if step == 3 and "Esc closes result" in view:
                return
            if expected[step] not in "\n".join(row.rstrip() for row in view.splitlines()):
                return
            pages.append(view)
            keys = next(inputs, None)
            if keys is None:
                chat.stop()
            else:
                inp.send_text(keys)

        chat._app.after_render += on_render
        chat._app.pre_run_callables.append(
            lambda: asyncio.get_running_loop().call_later(3, chat.stop)
        )
        chat.run(submit, lambda: None)
        page = chat._transcript.create_content(80, 100)
        history = "\n".join(
            "".join(cell[1] for cell in page.get_line(i)) for i in range(page.line_count)
        )

    assert len(pages) == 7
    assert submissions == ["/h", "draft", "/invalid", "next"]
    assert "first result" not in pages[3] and "unknown command" not in pages[-1]
    assert all(line in history for line in ("previous message", "previous reply", "draft", "next"))
    assert all(
        line not in history for line in ("/h", "first result", "/invalid", "unknown command")
    )


def test_tools_picker_highlights_effective_profile_and_requires_explicit_selection() -> None:
    from xllama_remote.harness.tools.registry import PROFILES
    from xllama_remote.ui.picker import run_picker
    from xllama_remote.ui.tool_picker import tools_layout

    for keys, expected in [("\r", "all"), ("edit\r", "edit"), ("ask\r", "ask"), ("\x1b", None)]:
        with create_pipe_input() as inp, create_app_session(input=inp, output=Narrow()):
            inp.send_text(keys)
            chosen = run_picker(
                lambda close: tools_layout("auto", True, PROFILES, close), color=False
            )
        assert chosen == expected

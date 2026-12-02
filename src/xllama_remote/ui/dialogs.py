# SPDX-License-Identifier: MIT
"""Keyboard-driven review surfaces shared by the fullscreen and standalone editors."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from prompt_toolkit.application import get_app
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEvent
from prompt_toolkit.utils import get_cwidth
from rich.console import Console
from rich.text import Text

from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.ui.transcript import Transcript


def action_bar(actions: Callable[[], Sequence[str]], *, focusable: bool = False) -> Window:
    """Keep key and action together, wrapping whole hints on narrower screens."""

    def lines() -> list[str]:
        width = get_app().output.get_size().columns
        rows: list[str] = []
        for action in actions():
            if rows and get_cwidth(rows[-1] + "   " + action) <= width:
                rows[-1] += "   " + action
            else:
                rows.append(action)
        return rows

    return Window(
        FormattedTextControl(lambda: "\n".join(lines()), focusable=focusable, show_cursor=False),
        height=lambda: len(lines()),
        style="bold",
        wrap_lines=True,
    )


class ReviewPane(UIControl):
    """Wrapped, pageable details. A new selection starts at its first line."""

    def __init__(self, text: Callable[[], str], *, wrap_words: bool = False) -> None:
        self._text = text
        self._wrap_words = wrap_words
        self._last: tuple[str, int] | None = None
        self._body = Transcript()

    def create_content(self, width: int, height: int) -> UIContent:
        text = self._text()
        width = max(1, width)
        key = (text, width if self._wrap_words else 0)
        if key != self._last:
            self._body = Transcript()
            if self._wrap_words:
                # Layout only: never a legacy Windows console (see transcript).
                lines = Text(text).wrap(Console(width=width, legacy_windows=False), width)
                text = "\n".join(line.plain for line in lines)
            self._body.write(text, role="plain")
            self._body.top = 0
            self._last = key
        return self._body.create_content(width, height)

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        self._body.mouse_handler(mouse_event)

    def scroll(self, rows: int) -> None:
        self._body.scroll(rows)

    def to_top(self) -> None:
        self._body.to_start()

    def to_end(self) -> None:
        self._body.top = None

    def bind_paging(self, keys: KeyBindings) -> None:
        @keys.add("pageup")
        def previous(_event: KeyPressEvent) -> None:
            self._body.scroll(-self._body.page_size)

        @keys.add("pagedown")
        def following(_event: KeyPressEvent) -> None:
            self._body.scroll(self._body.page_size)


def confirmation_layout(
    request: ApprovalRequest | str,
    close: Callable[[bool], None],
    interrupt: Callable[[], None],
    allow_workspace: Callable[[], None] | None = None,
) -> Layout:
    if isinstance(request, ApprovalRequest):
        title = "Tool approval"
        section = "Command" if request.tool == "run_shell" else "Details"
        text = f"Tool    {request.tool}\nTarget  {request.target}\n\n{section}\n{request.summary}"
        if allow_workspace is not None:
            text = f"Workspace  {request.write_workspace}\n" + text
    else:
        title = "Confirm permission"
        text = request

    body = ReviewPane(lambda: text)
    keys = KeyBindings()
    body.bind_paging(keys)

    @keys.add("escape", "y")
    @keys.add("escape", "Y")
    def allow(_event: KeyPressEvent) -> None:
        close(True)

    @keys.add("n")
    @keys.add("N")
    @keys.add("escape")
    @keys.add("enter")
    @keys.add("c-d")
    def deny(_event: KeyPressEvent) -> None:
        close(False)

    @keys.add("c-c")
    @keys.add("<sigint>")
    def cancel(_event: KeyPressEvent) -> None:
        interrupt()
        close(False)

    hints = ["Enter deny (default)", "Alt+Y allow"]
    if allow_workspace is not None:

        @keys.add("escape", "s")
        @keys.add("escape", "S")
        def allow_edits(_event: KeyPressEvent) -> None:
            allow_workspace()

        hints[1:] = ["Alt+Y allow once", "Alt+S allow session edits"]
    hints.append("PgUp/PgDn scroll")
    actions = action_bar(lambda: hints, focusable=True)
    panel = HSplit(
        [
            Window(FormattedTextControl(title), height=1, style="reverse bold"),
            Window(body),
            actions,
        ],
        key_bindings=keys,
        modal=True,
    )
    return Layout(panel, focused_element=actions)


def output_viewer_layout(outputs: Sequence[tuple[str, str]], close: Callable[[], None]) -> Layout:
    """Ctrl+O: a tool's whole output, which the transcript cuts to a few lines.

    Starts on the newest; ←/→ step through the others. ``outputs`` holds
    (call line, output) pairs."""
    index = len(outputs) - 1
    pane = ReviewPane(lambda: outputs[index][1] or "(no output)")
    keys = KeyBindings()
    pane.bind_paging(keys)

    def heading() -> str:
        call = " ".join(outputs[index][0].split())
        return f"Tool output   {index + 1}/{len(outputs)}   {call}"

    def hints() -> list[str]:
        moves = ["←→ other outputs"] if len(outputs) > 1 else []
        return [*moves, "↑↓ PgUp/PgDn scroll", "Home/End", "Esc close"]

    @keys.add("left", eager=True)
    def older(_event: KeyPressEvent) -> None:
        nonlocal index
        index = max(0, index - 1)

    @keys.add("right", eager=True)
    def newer(_event: KeyPressEvent) -> None:
        nonlocal index
        index = min(len(outputs) - 1, index + 1)

    @keys.add("up", eager=True)
    def line_up(_event: KeyPressEvent) -> None:
        pane.scroll(-1)

    @keys.add("down", eager=True)
    def line_down(_event: KeyPressEvent) -> None:
        pane.scroll(1)

    @keys.add("home", eager=True)
    def top(_event: KeyPressEvent) -> None:
        pane.to_top()

    @keys.add("end", eager=True)
    def bottom(_event: KeyPressEvent) -> None:
        pane.to_end()

    @keys.add("escape", eager=True)
    @keys.add("q", eager=True)
    @keys.add("c-o", eager=True)
    @keys.add("c-c", eager=True)
    def done(_event: KeyPressEvent) -> None:
        close()

    body = Window(pane, wrap_lines=False)
    layout = HSplit(
        [
            Window(FormattedTextControl(heading), height=1, style="bold reverse", wrap_lines=False),
            body,
            action_bar(hints),
        ],
        key_bindings=keys,
        modal=True,
    )
    return Layout(layout, focused_element=body)

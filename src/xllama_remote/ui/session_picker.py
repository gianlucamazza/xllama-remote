# SPDX-License-Identifier: MIT
"""Search saved sessions before opening the REPL."""

from __future__ import annotations

import time
from collections.abc import Sequence

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.output import ColorDepth

from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui.output import literal

RESULT_LIMIT = 20


def pick_session(sessions: Sequence[SessionInfo], *, color: bool = True) -> str | None:
    if not sessions:
        return None
    recent = sorted(sessions, key=lambda item: item.updated, reverse=True)
    selected = 0

    def reset_selection(_buffer: Buffer) -> None:
        nonlocal selected
        selected = 0

    query = Buffer(multiline=False, on_text_changed=reset_selection)
    editor = BufferControl(buffer=query)
    keys = KeyBindings()

    def matches() -> list[SessionInfo]:
        term = query.text.strip().casefold()
        return [
            item for item in recent if term in item.title.casefold() or term in item.id.casefold()
        ][:RESULT_LIMIT]

    def results() -> FormattedText:
        items = matches()
        if not items:
            return FormattedText([("", "No matching sessions")])
        rows = min(RESULT_LIMIT, max(1, get_app().output.get_size().rows - 4))
        start = max(0, selected - rows + 1)
        lines = []
        for index, item in enumerate(items[start : start + rows], start=start):
            marker = "> " if selected == index else "  "
            label = f"{marker}{item.title}  ·  {item.id}"
            lines.append(("bold" if selected == index else "", literal(label) + "\n"))
        return FormattedText(lines)

    def details() -> str:
        items = matches()
        if not items:
            return ""
        item = items[selected]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item.updated))
        return literal(f"ID: {item.id} · {when}\nModel: {item.model or 'default'}")

    @keys.add("up", eager=True)
    def previous(_event: KeyPressEvent) -> None:
        nonlocal selected
        selected = max(0, selected - 1)

    @keys.add("down", eager=True)
    def next_item(_event: KeyPressEvent) -> None:
        nonlocal selected
        selected = max(0, min(selected + 1, len(matches()) - 1))

    @keys.add("enter", eager=True)
    def choose(event: KeyPressEvent) -> None:
        items = matches()
        if items:
            event.app.exit(result=items[selected].id)

    @keys.add("escape")
    @keys.add("c-c", eager=True)
    @keys.add("c-d", eager=True)
    def cancel(event: KeyPressEvent) -> None:
        event.app.exit(result=None)

    layout = HSplit(
        [
            Window(
                FormattedTextControl(
                    "Filter by title or ID · ↑↓ select · Enter opens · Esc cancels"
                ),
                height=1,
                wrap_lines=False,
            ),
            Window(editor, height=1, wrap_lines=False),
            Window(
                FormattedTextControl(results),
                height=Dimension(max=RESULT_LIMIT),
                dont_extend_height=True,
                wrap_lines=False,
            ),
            Window(FormattedTextControl(details), height=2, wrap_lines=False),
        ]
    )
    app: Application[str | None] = Application(
        layout=Layout(layout, focused_element=editor),
        key_bindings=keys,
        erase_when_done=True,
        color_depth=None if color else ColorDepth.DEPTH_1_BIT,
    )
    try:
        return app.run()
    except (EOFError, KeyboardInterrupt):
        return None

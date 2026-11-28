# SPDX-License-Identifier: MIT
"""A searchable list in the terminal: filter, ↑↓, Enter, Esc.

Used for sessions (``sessions resume --pick``) and models (bare ``/model``).
It runs as its own short prompt_toolkit application, so callers use it
before the REPL starts or between two prompts, never while one is open.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.output import ColorDepth

from xllama_remote.ui.output import literal

T = TypeVar("T")
VISIBLE_ROWS = 20


def pick(
    items: Sequence[T],
    *,
    label: Callable[[T], str],
    details: Callable[[T], str],
    search: Callable[[T], str],
    header: str | Callable[[T | None], str],
    initial: T | None = None,
    empty: str = "No matches",
    selectable: Callable[[T], bool] = lambda _item: True,
    color: bool = True,
) -> T | None:
    """Return the chosen item, or None on Esc/Ctrl-C/Ctrl-D or an empty list.

    Unavailable rows can be inspected, and Enter leaves the picker open."""
    if not items:
        return None
    initial_index = next((i for i, item in enumerate(items) if item == initial), 0)
    selected = initial_index
    found = items

    def filter_items(buffer: Buffer) -> None:
        nonlocal found, selected
        term = buffer.text.strip().casefold()
        found = [item for item in items if term in search(item).casefold()] if term else items
        selected = 0 if term else initial_index

    query = Buffer(multiline=False, on_text_changed=filter_items)
    editor = BufferControl(buffer=query, input_processors=[BeforeInput("Filter: ")])
    keys = KeyBindings()

    def heading() -> str:
        instructions = header(found[selected] if found else None) if callable(header) else header
        position = selected + 1 if found else 0
        return f"{position}/{len(found)}  {instructions}"

    def results() -> FormattedText:
        if not found:
            return FormattedText([("", empty)])
        rows = min(VISIBLE_ROWS, max(1, get_app().output.get_size().rows - 4))
        start = max(0, selected - rows + 1)
        lines = []
        for index, item in enumerate(found[start : start + rows], start=start):
            marker = "> " if selected == index else "  "
            style = "bold" if selected == index else ""
            lines.append((style, literal(marker + label(item)) + "\n"))
        return FormattedText(lines)

    def detail() -> str:
        return literal(details(found[selected])) if found else ""

    @keys.add("up", eager=True)
    def previous(_event: KeyPressEvent) -> None:
        nonlocal selected
        selected = max(0, selected - 1)

    @keys.add("down", eager=True)
    def next_item(_event: KeyPressEvent) -> None:
        nonlocal selected
        selected = max(0, min(selected + 1, len(found) - 1))

    def finish(event: KeyPressEvent, result: T | None) -> None:
        # A second key (Ctrl+C twice, Esc then Ctrl+C) can arrive before the
        # application has closed; exiting twice raises in prompt_toolkit.
        if not event.app.is_done:
            event.app.exit(result=result)

    @keys.add("enter", eager=True)
    def choose(event: KeyPressEvent) -> None:
        if found and selectable(found[selected]):
            finish(event, found[selected])

    @keys.add("escape")
    @keys.add("c-c", eager=True)
    @keys.add("c-d", eager=True)
    def cancel(event: KeyPressEvent) -> None:
        finish(event, None)

    layout = HSplit(
        [
            Window(FormattedTextControl(heading), height=1, wrap_lines=False),
            Window(editor, height=1, wrap_lines=False),
            Window(
                FormattedTextControl(results),
                height=Dimension(max=VISIBLE_ROWS),
                dont_extend_height=True,
                wrap_lines=False,
            ),
            Window(FormattedTextControl(detail), height=2, wrap_lines=False),
        ]
    )
    app: Application[T | None] = Application(
        layout=Layout(layout, focused_element=editor),
        key_bindings=keys,
        erase_when_done=True,
        color_depth=None if color else ColorDepth.DEPTH_1_BIT,
    )
    try:
        return app.run()
    except (EOFError, KeyboardInterrupt):
        return None

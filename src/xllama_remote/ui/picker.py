# SPDX-License-Identifier: MIT
"""A searchable list in the terminal: filter, ↑↓, Enter, Esc.

Used for sessions (``sessions resume --pick``) and models (bare ``/model``).
The same layout can be mounted inside the chat or run as a standalone application.

Mounted in the fullscreen chat (``fill``), the list takes the screen's free
rows and the key hints stay on its last row, as the chat's own layout does.
Standalone, it opens below the prompt at most ``VISIBLE_ROWS`` tall and is
erased when done, so the terminal's scrollback stays in view (fzf's
``--height``). Either way the window scrolls to the selection from its real
height, and the mouse, which the fullscreen chat captures, moves and picks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import (
    ConditionalContainer,
    HSplit,
    Layout,
    ScrollOffsets,
    VSplit,
    Window,
)
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.output import ColorDepth

from xllama_remote.ui.dialogs import ReviewPane, action_bar
from xllama_remote.ui.output import literal

T = TypeVar("T")
VISIBLE_ROWS = 20  # standalone: the list's most rows
DETAIL_ROWS = 8  # the details pane grows to this many rows, then pages
SCROLL_CONTEXT = 2  # rows kept visible above and below the selection


class _Rows(FormattedTextControl):
    """The list: the wheel moves the selection, a click selects a row and a
    click on the selected row picks it."""

    def __init__(
        self,
        text: Callable[[], FormattedText],
        selected: Callable[[], int],
        move: Callable[[int], None],
        click: Callable[[int], None],
    ) -> None:
        super().__init__(
            text,
            get_cursor_position=lambda: Point(x=0, y=selected()),
            show_cursor=False,
        )
        self._move = move
        self._click = click

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        kind = mouse_event.event_type
        if kind == MouseEventType.SCROLL_UP:
            self._move(-1)
        elif kind == MouseEventType.SCROLL_DOWN:
            self._move(1)
        elif kind == MouseEventType.MOUSE_UP:
            self._click(mouse_event.position.y)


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
    """Run a searchable list as a standalone picker."""
    if not items:
        return None

    def build(finish: Callable[[T | None], None]) -> Layout:
        return picker_layout(
            items,
            label=label,
            details=details,
            search=search,
            header=header,
            initial=initial,
            empty=empty,
            selectable=selectable,
            finish=finish,
        )

    return run_picker(build, color=color)


def run_picker(
    build: Callable[[Callable[[T | None], None]], Layout],
    *,
    color: bool,
) -> T | None:
    app: Application[T | None]

    def finish(result: T | None) -> None:
        if not app.is_done:
            app.exit(result=result)

    app = Application(
        layout=build(finish),
        erase_when_done=True,
        color_depth=None if color else ColorDepth.DEPTH_1_BIT,
    )
    try:
        return app.run()
    except (EOFError, KeyboardInterrupt):
        return None


def picker_layout(
    items: Sequence[T],
    *,
    label: Callable[[T], str],
    details: Callable[[T], str],
    search: Callable[[T], str],
    header: str | Callable[[T | None], str],
    finish: Callable[[T | None], None],
    title: str = "Select",
    initial: T | None = None,
    empty: str = "No matches",
    selectable: Callable[[T], bool] = lambda _item: True,
    delete: Callable[[T], str | None] | None = None,
    fill: bool = False,
) -> Layout:
    """Build the list and its key bindings for the host application's layout.

    With ``delete``, Del asks, a second Del on the same row deletes it: the
    callback returns None when done, else why it was refused. With ``fill``
    (a fullscreen host), the list takes every row the rest leaves free."""
    items = list(items)
    initial_index = next((i for i, item in enumerate(items) if item == initial), 0)
    selected = initial_index
    found = items
    pending: T | None = None  # the row a first Del asked about
    notice = ""

    def filter_items(buffer: Buffer) -> None:
        nonlocal found, selected, pending, notice
        term = buffer.text.strip().casefold()
        found = [item for item in items if term in search(item).casefold()] if term else items
        selected = 0 if term else initial_index
        pending, notice = None, ""

    query = Buffer(multiline=False, on_text_changed=filter_items)
    editor = BufferControl(
        buffer=query, input_processors=[BeforeInput("Filter  ", style="fg:ansicyan bold")]
    )
    keys = KeyBindings()

    def heading() -> str:
        position = selected + 1 if found else 0
        return f"{title}   {position}/{len(found)}"

    def hints() -> list[str]:
        if pending is not None:
            return [f"Del again deletes “{literal(label(pending))}”", "any other key keeps it"]
        instructions = header(found[selected] if found else None) if callable(header) else header
        extra = ["PgUp/PgDn details"] if found else []
        if delete is not None and found:
            extra.append("Del deletes")
        return ([notice] if notice else []) + instructions.split(" · ") + extra

    def results() -> FormattedText:
        if not found:
            return FormattedText([("", empty)])
        lines: list[tuple[str, str]] = []
        for index, item in enumerate(found):
            active = selected == index
            if lines:
                lines.append(("", "\n"))
            name = " ".join(literal(label(item)).splitlines())
            lines.append(("bold reverse" if active else "", ("› " if active else "  ") + name))
        return FormattedText(lines)

    def detail() -> str:
        return details(found[selected]) if found else ""

    review = ReviewPane(detail, wrap_words=True)
    review.bind_paging(keys)

    def move(delta: int) -> None:
        nonlocal selected, pending, notice
        selected = max(0, min(selected + delta, len(found) - 1))
        pending, notice = None, ""

    def click(row: int) -> None:
        if not 0 <= row < len(found):
            return
        if row == selected:
            pick_selected()
        else:
            move(row - selected)

    def pick_selected() -> None:
        if found and selectable(found[selected]):
            finish(found[selected])

    @keys.add("up", eager=True)
    def previous(_event: KeyPressEvent) -> None:
        move(-1)

    @keys.add("down", eager=True)
    def next_item(_event: KeyPressEvent) -> None:
        move(1)

    if delete is not None:

        @keys.add("delete", eager=True)
        def remove(_event: KeyPressEvent) -> None:
            nonlocal found, selected, pending, notice, initial_index
            if not found:
                return
            item = found[selected]
            if pending is not item:
                pending, notice = item, ""
                return
            pending = None
            refused = delete(item)
            if refused is not None:
                notice = refused
                return
            items.remove(item)
            found = [row for row in found if row is not item]
            initial_index = min(initial_index, max(0, len(items) - 1))
            selected = max(0, min(selected, len(found) - 1))
            notice = "deleted"

    @keys.add("enter", eager=True)
    def choose(event: KeyPressEvent) -> None:
        pick_selected()

    @keys.add("escape", eager=True)
    @keys.add("c-c", eager=True)
    @keys.add("c-d", eager=True)
    def cancel(event: KeyPressEvent) -> None:
        finish(None)

    layout = HSplit(
        [
            Window(FormattedTextControl(heading), height=1, style="bold reverse"),
            Window(editor, height=1, wrap_lines=False),
            Window(
                _Rows(results, lambda: selected, move, click),
                height=Dimension(min=1, weight=1) if fill else Dimension(min=1, max=VISIBLE_ROWS),
                dont_extend_height=not fill,
                wrap_lines=False,
                scroll_offsets=ScrollOffsets(top=SCROLL_CONTEXT, bottom=SCROLL_CONTEXT),
            ),
            ConditionalContainer(
                VSplit(
                    [Window(char="│", width=1, style="fg:ansicyan"), Window(review)],
                    padding=1,
                    height=Dimension(min=1, preferred=4, max=DETAIL_ROWS),
                ),
                filter=Condition(lambda: bool(found)),
            ),
            action_bar(hints),
        ],
        key_bindings=keys,
        modal=True,
    )
    return Layout(layout, focused_element=editor)

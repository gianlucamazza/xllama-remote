# SPDX-License-Identifier: MIT
"""A searchable list in the terminal: filter, ↑↓, Enter, Esc.

The filter takes several words, all of which a row must contain; a word
starting with ``!`` excludes the rows that contain it (fzf's search syntax).
A list can add categories (``facets``), cycled with Tab and Shift+Tab under
the filter, each with its count, and section headings (``section``) that the
selection skips.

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
ALL = "All"  # the category every list with facets starts on
VISIBLE_ROWS = 20  # standalone: the list's most rows
DETAIL_ROWS = 8  # the details pane grows to this many rows, then pages
SCROLL_CONTEXT = 2  # rows kept visible above and below the selection


def matches(text: str, query: str) -> bool:
    """Whether ``text`` contains every word of ``query``, ignoring case, and
    none of its ``!`` words (a bare ``!`` is ignored)."""
    haystack = text.casefold()
    for word in query.casefold().split():
        if word.startswith("!"):
            if len(word) > 1 and word[1:] in haystack:
                return False
        elif word not in haystack:
            return False
    return True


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
    facets: Sequence[tuple[str, Callable[[T], bool]]] = (),
    section: Callable[[T], str] | None = None,
    fill: bool = False,
) -> Layout:
    """Build the list and its key bindings for the host application's layout.

    With ``delete``, Del asks, a second Del on the same row deletes it: the
    callback returns None when done, else why it was refused. ``facets`` are
    named categories after an implicit "All"; one no row belongs to is not
    shown. ``section`` names each row's heading ('' for none), shown where it
    changes; rows should come grouped by it. With ``fill`` (a fullscreen
    host), the list takes every row the rest leaves free."""
    items = list(items)
    initial_item = initial if initial in items else (items[0] if items else None)
    categories: list[tuple[str, Callable[[T], bool]]] = [(ALL, lambda _item: True)]
    categories += [(name, test) for name, test in facets if any(test(i) for i in items)]
    facet = 0
    found = items
    selected = items.index(initial_item) if initial_item is not None else 0
    pending: T | None = None  # the row a first Del asked about
    notice = ""

    def text_matches() -> list[T]:
        return [item for item in items if matches(search(item), query.text)]

    def refilter() -> None:
        """Apply the filter words and the category. With no words, the
        selection goes back to the initial row when it is listed; otherwise
        to the first (the best match), as fzf does."""
        nonlocal found, selected, pending, notice
        test = categories[facet][1]
        found = [item for item in text_matches() if test(item)]
        typed = bool(query.text.strip())
        selected = found.index(initial_item) if not typed and initial_item in found else 0
        pending, notice = None, ""

    def filter_items(_buffer: Buffer) -> None:
        refilter()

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
        if len(categories) > 1:
            extra.append("Tab category")
        if delete is not None and found:
            extra.append("Del deletes")
        return ([notice] if notice else []) + instructions.split(" · ") + extra

    def facet_parts() -> tuple[list[tuple[str, str]], int]:
        """The category row and the column just past the active category,
        where its (hidden) cursor sits: on a narrow terminal the window
        scrolls sideways to it, so the active category stays in view."""
        matching = text_matches()
        parts: list[tuple[str, str]] = []
        width = active_end = 0
        for index, (name, test) in enumerate(categories):
            if parts:
                parts.append(("", "  "))
                width += 2
            count = sum(1 for item in matching if test(item))
            style = "bold reverse" if index == facet else "fg:ansibrightblack" if not count else ""
            text = f" {name} {count} "
            parts.append((style, text))
            width += len(text)
            if index == facet:
                active_end = width
        return parts, active_end

    def facet_bar() -> FormattedText:
        return FormattedText(facet_parts()[0])

    def facet_cursor() -> Point:
        return Point(x=max(0, facet_parts()[1] - 1), y=0)

    def cycle(step: int) -> None:
        nonlocal facet
        facet = (facet + step) % len(categories)
        refilter()

    def rows() -> list[tuple[int | None, str]]:
        """The list's lines: (index into ``found``, text), or (None, heading)."""
        out: list[tuple[int | None, str]] = []
        heading_now = ""
        for index, item in enumerate(found):
            name = section(item) if section is not None else ""
            if name and name != heading_now:
                count = sum(1 for other in found if section is not None and section(other) == name)
                out.append((None, f"{name} · {count}"))
            heading_now = name
            out.append((index, " ".join(literal(label(item)).splitlines())))
        return out

    def cursor_line() -> int:
        return next((y for y, (index, _) in enumerate(rows()) if index == selected), 0)

    def results() -> FormattedText:
        if not found:
            return FormattedText([("", empty)])
        lines: list[tuple[str, str]] = []
        for index, text in rows():
            if lines:
                lines.append(("", "\n"))
            if index is None:
                lines.append(("fg:ansicyan bold", text))
                continue
            active = selected == index
            lines.append(("bold reverse" if active else "", ("› " if active else "  ") + text))
        return FormattedText(lines)

    def detail() -> str:
        return details(found[selected]) if found else ""

    review = ReviewPane(detail, wrap_words=True)
    review.bind_paging(keys)

    def move(delta: int) -> None:
        nonlocal selected, pending, notice
        selected = max(0, min(selected + delta, len(found) - 1))
        pending, notice = None, ""

    def click(line: int) -> None:
        listed = rows()
        if not 0 <= line < len(listed):
            return
        index = listed[line][0]
        if index is None:  # a heading
            return
        if index == selected:
            pick_selected()
        else:
            move(index - selected)

    def pick_selected() -> None:
        if found and selectable(found[selected]):
            finish(found[selected])

    @keys.add("up", eager=True)
    def previous(_event: KeyPressEvent) -> None:
        move(-1)

    @keys.add("down", eager=True)
    def next_item(_event: KeyPressEvent) -> None:
        move(1)

    if len(categories) > 1:

        @keys.add("tab", eager=True)
        def next_facet(_event: KeyPressEvent) -> None:
            cycle(1)

        @keys.add("s-tab", eager=True)
        def previous_facet(_event: KeyPressEvent) -> None:
            cycle(-1)

    if delete is not None:

        @keys.add("delete", eager=True)
        def remove(_event: KeyPressEvent) -> None:
            nonlocal found, selected, pending, notice, initial_item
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
            if initial_item is item:
                initial_item = items[0] if items else None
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
            ConditionalContainer(
                Window(
                    FormattedTextControl(
                        facet_bar, get_cursor_position=facet_cursor, show_cursor=False
                    ),
                    height=1,
                    wrap_lines=False,
                ),
                filter=Condition(lambda: len(categories) > 1),
            ),
            Window(
                _Rows(results, cursor_line, move, click),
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

# SPDX-License-Identifier: MIT
"""The picker's height in each host, its scrolling and its mouse handling."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
from prompt_toolkit.application import Application, create_app_session
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.formatted_text import to_plain_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput

from xllama_remote.ui.picker import VISIBLE_ROWS, _Rows, matches, picker_layout


class Terminal(DummyOutput):
    def __init__(self, rows: int, columns: int = 80) -> None:
        self.rows = rows
        self.columns = columns

    def get_size(self) -> Size:
        return Size(rows=self.rows, columns=self.columns)


ITEMS = [f"item-{i}" for i in range(60)]


def _layout(finish, *, fill: bool) -> Layout:
    return picker_layout(
        ITEMS,
        label=str,
        details=lambda item: f"about {item}",
        search=str,
        header="Enter select · Esc cancel",
        finish=finish,
        fill=fill,
    )


def _list_window(layout: Layout) -> Window:
    return next(w for w in layout.find_all_windows() if isinstance(w.content, _Rows))


def _show(rows: int, keys: str, *, fill: bool) -> tuple[Window, object]:
    """Run the picker on a terminal ``rows`` tall; ``keys`` then Esc after the
    first render. Returns the list window as last rendered and the result."""
    with create_pipe_input() as inp, create_app_session(input=inp, output=Terminal(rows)):
        app: Application[object]
        layout = _layout(lambda result: app.exit(result=result), fill=fill)
        app = Application(layout=layout, full_screen=fill)
        sent = False

        def after_render(_app: object) -> None:
            nonlocal sent
            if not sent:
                sent = True
                inp.send_text(keys + "\x1b")

        app.after_render += after_render
        result = app.run()
    return _list_window(layout), result


def test_fullscreen_list_takes_the_free_rows_and_hints_stay_last() -> None:
    window, _ = _show(50, "", fill=True)
    info = window.render_info
    assert info is not None and info.window_height > VISIBLE_ROWS
    # heading, filter, list, details (4 preferred), hint row: nothing left over
    assert info.window_height >= 50 - 1 - 1 - 8 - 1


def test_standalone_list_stays_compact_on_a_tall_terminal() -> None:
    window, _ = _show(50, "", fill=False)
    assert window.render_info is not None and window.render_info.window_height <= VISIBLE_ROWS


def test_selection_stays_visible_when_the_list_is_short() -> None:
    window, _ = _show(9, "\x1b[B" * 12, fill=False)
    info = window.render_info
    assert info is not None and info.window_height < 12
    assert info.first_visible_line() <= 12 <= info.last_visible_line()


def _click(control: _Rows, kind: MouseEventType, y: int = 0) -> None:
    control.mouse_handler(MouseEvent(Point(x=0, y=y), kind, MouseButton.LEFT, frozenset()))


def test_wheel_moves_and_a_click_selects_then_picks() -> None:
    chosen: list[object] = []
    layout = _layout(chosen.append, fill=True)
    control = _list_window(layout).content
    assert isinstance(control, _Rows)

    def selected() -> int:
        cursor = control.get_cursor_position()
        assert cursor is not None
        return cursor.y

    _click(control, MouseEventType.SCROLL_DOWN)
    _click(control, MouseEventType.SCROLL_DOWN)
    assert selected() == 2
    _click(control, MouseEventType.SCROLL_UP)
    assert selected() == 1
    _click(control, MouseEventType.MOUSE_UP, y=5)  # selects, does not pick
    assert selected() == 5 and chosen == []
    _click(control, MouseEventType.MOUSE_UP, y=5)  # the selected row: picks it
    assert chosen == ["item-5"]
    _click(control, MouseEventType.MOUSE_UP, y=99)  # below the last row: nothing
    assert selected() == 5 and chosen == ["item-5"]


def test_filter_words_all_match_and_bang_excludes() -> None:
    assert matches("lfm25-8b-a1b  tools · reasoning", "TOOLS reason")
    assert not matches("lfm25-8b-a1b  tools", "tools reasoning")
    assert not matches("qwen25-coder-1.5b  tools", "tools !coder")
    assert matches("qwen25-coder-1.5b  tools", "tools !")  # a bare ! excludes nothing
    assert matches("anything", "   ")


WORDS = ["apple pie", "apple tart", "banana bread", "cherry pie"]
FRUIT: list[tuple[str, Callable[[str], bool]]] = [
    ("Apples", lambda w: w.startswith("apple")),
    ("Pies", lambda w: w.endswith("pie")),
    ("Kiwis", lambda w: w.startswith("kiwi")),
]


def _first_word(word: str) -> str:
    return "Apples" if word.startswith("apple") else "Others"


def _picker(
    finish: Callable[[object], None],
    facets: Sequence[tuple[str, Callable[[str], bool]]] = (),
    section: Callable[[str], str] | None = None,
) -> Layout:
    return picker_layout(
        WORDS,
        label=str,
        details=str,
        search=str,
        header="Enter select · Esc cancel",
        finish=finish,
        facets=facets,
        section=section,
    )


def _run(
    keys: str,
    facets: Sequence[tuple[str, Callable[[str], bool]]] = (),
    section: Callable[[str], str] | None = None,
) -> tuple[object, str]:
    """Run a picker over WORDS on ``keys`` (Enter picks, Esc gives None):
    the result and the screen's text when it ended."""
    with create_pipe_input() as inp, create_app_session(input=inp, output=Terminal(20)):
        app: Application[object]
        layout = _picker(lambda result: app.exit(result=result), facets, section)
        app = Application(layout=layout)
        sent = False
        screen = ""

        def after_render(_app: object) -> None:
            nonlocal sent, screen
            screen = _text(layout)
            if not sent:
                sent = True
                inp.send_text(keys)

        app.after_render += after_render
        result = app.run()
    return result, screen


def _text(layout: Layout) -> str:
    """The text of every window shown, as the layout last rendered it."""
    lines = []
    for window in layout.find_all_windows():
        content = window.content
        if window.render_info is not None and isinstance(content, FormattedTextControl):
            lines.append(to_plain_text(content.text() if callable(content.text) else content.text))
    return "\n".join(lines)


def test_words_narrow_the_list_and_the_first_match_is_selected() -> None:
    assert _run("pie\r")[0] == "apple pie"
    assert _run("pie !apple\r")[0] == "cherry pie"
    assert _run("apple\x1b[B\r")[0] == "apple tart"


def test_tab_cycles_categories_with_counts_and_hides_empty_ones() -> None:
    result, screen = _run("\x1b", FRUIT)
    assert result is None
    assert "All 4" in screen and "Apples 2" in screen and "Pies 2" in screen
    assert "Kiwis" not in screen  # no row is a kiwi
    assert "Tab category" in screen
    assert _run("\t\x1b[B\r", FRUIT)[0] == "apple tart"  # Apples
    assert _run("\t\t\x1b[B\r", FRUIT)[0] == "cherry pie"  # Pies
    assert _run("\t\t\t\r", FRUIT)[0] == "apple pie"  # back to All
    assert _run("\x1b[Z\x1b[B\r", FRUIT)[0] == "cherry pie"  # Shift+Tab: Pies


def test_a_category_and_the_words_combine_and_counts_follow_the_words() -> None:
    result, screen = _run("tart\t\r", FRUIT)
    assert result == "apple tart"
    assert "All 1" in screen and "Apples 1" in screen and "Pies 0" in screen
    assert _run("\tbread\r\x1b", FRUIT)[0] is None  # no apple is bread: Enter picks nothing


def test_no_category_row_without_facets() -> None:
    _, screen = _run("\x1b")
    assert "All 4" not in screen and "Tab category" not in screen


def test_section_headings_are_shown_and_never_selected() -> None:
    result, screen = _run("\x1b[B\x1b[B\r", section=_first_word)
    assert result == "banana bread"  # the arrows step over "Others · 2"
    assert "Apples · 2" in screen and "Others · 2" in screen
    chosen: list[object] = []
    layout = _picker(chosen.append, section=_first_word)
    control = _list_window(layout).content
    assert isinstance(control, _Rows)
    # Lines: Apples · 2, apple pie, apple tart, Others · 2, banana bread, cherry pie
    _click(control, MouseEventType.MOUSE_UP, y=3)  # a heading: nothing
    _click(control, MouseEventType.MOUSE_UP, y=1)  # the selected row: picks it
    assert chosen == ["apple pie"]
    _click(control, MouseEventType.MOUSE_UP, y=4)
    cursor = control.get_cursor_position()
    assert cursor is not None and cursor.y == 4


MANY: list[tuple[str, Callable[[str], bool]]] = [
    (f"Category{i}", lambda w, i=i: w != WORDS[i % len(WORDS)]) for i in range(6)
]


def _facet_window(layout: Layout) -> Window:
    return next(
        w
        for w in layout.find_all_windows()
        if isinstance(w.content, FormattedTextControl)
        and callable(w.content.text)
        and "Category0" in to_plain_text(w.content.text())
    )


@pytest.mark.parametrize(("columns", "scrolled"), [(200, False), (40, True)])
def test_the_active_category_stays_in_view_on_a_narrow_terminal(
    columns: int, scrolled: bool
) -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=Terminal(20, columns)):
        app: Application[object]
        layout = _picker(lambda result: app.exit(result=result), MANY)
        app = Application(layout=layout)
        sent = False

        def after_render(_app: object) -> None:
            nonlocal sent
            if not sent:
                sent = True
                inp.send_text("\t" * 6 + "\x1b")  # the last category

        app.after_render += after_render
        app.run()
    window = _facet_window(layout)
    assert (window.horizontal_scroll > 0) is scrolled

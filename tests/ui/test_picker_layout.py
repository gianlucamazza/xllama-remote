# SPDX-License-Identifier: MIT
"""The picker's height in each host, its scrolling and its mouse handling."""

from __future__ import annotations

from prompt_toolkit.application import Application, create_app_session
from prompt_toolkit.data_structures import Point, Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.output import DummyOutput

from xllama_remote.ui.picker import VISIBLE_ROWS, _Rows, picker_layout


class Terminal(DummyOutput):
    def __init__(self, rows: int) -> None:
        self.rows = rows

    def get_size(self) -> Size:
        return Size(rows=self.rows, columns=80)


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

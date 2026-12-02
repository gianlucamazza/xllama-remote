# SPDX-License-Identifier: MIT
"""Scrollable chat messages, laid out in terminal cells on the UI thread."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Literal

from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.utils import get_cwidth
from rich.color import Color, ColorType
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import CodeBlock, Markdown
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text

from xllama_remote.ui.output import literal

WriteRole = Literal[
    "plain", "command", "system", "warning", "tool", "error", "thinking", "metadata"
]
_Role = Literal["user", "assistant", "partial", "stream"] | WriteRole
_LABELS = {
    "user": "You",
    "assistant": "Assistant",
    "stream": "Assistant · streaming",
    "partial": "Assistant · partial reply",
    "system": "System",
    "tool": "Tool",
    "warning": "Warning",
    "error": "Error",
    "thinking": "Thinking",
}


def _layout_console(width: int) -> Console:
    """A Rich console that only lays text out for prompt_toolkit, ``width``
    cells wide. Never a legacy Windows console: Rich takes a column off those
    (conhost wraps at the last one), and this one never writes to a console,
    so the chat was laid out a column narrower than its window on Windows."""
    return Console(width=width, legacy_windows=False)


def _wrap(line: str, width: int) -> Iterator[str]:
    """Wrap by terminal cells, preserving indentation and explicit empty lines."""
    cells = start = 0
    line = line.expandtabs(4)
    for i, char in enumerate(line):
        size = get_cwidth(char)
        if cells and cells + size > width:
            yield line[start:i]
            start = i
            cells = 0
        cells += size
    yield line[start:]


# Code is the one place colour crosses from Rich: marked by this meta key, and
# in the terminal's own ANSI palette (ansi_dark), so it suits light and dark
# themes alike. NO_COLOR runs the chat at one bit of colour: none shows.
_CODE = Style(meta={"xlr_code": True})


def _fg(color: Color | None) -> str:
    """A Rich colour as a prompt_toolkit foreground ('' for the default)."""
    if color is None or color.is_default:
        return ""
    if color.type == ColorType.STANDARD and color.number is not None:
        name = color.name.replace("bright_", "bright").replace("_", "")
        return f"fg:ansi{name}"
    red, green, blue = color.get_truecolor()
    return f"fg:#{red:02x}{green:02x}{blue:02x}"


class _CodeBlock(CodeBlock):
    """Give code a visible gutter in both color and monochrome terminals, and
    highlight it by its fence's language."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        gutter = "│ " if options.max_width > 2 else ""
        width = max(1, options.max_width - len(gutter))
        code = self.text.plain.removesuffix("\n")
        highlighted = Syntax(code, self.lexer_name or "text", theme="ansi_dark").highlight(code)
        if highlighted.plain.endswith("\n"):
            highlighted.right_crop(1)
        highlighted.stylize(_CODE)
        for line in highlighted.split("\n", allow_blank=True):
            cuts, offset = [], 0
            for piece in _wrap(line.plain, width):
                offset += len(piece)
                cuts.append(offset)
            for row in line.divide(cuts[:-1]) if cuts else [line]:
                yield Text(gutter, no_wrap=True) + row


class _Markdown(Markdown):
    elements: ClassVar = {**Markdown.elements, "fence": _CodeBlock, "code_block": _CodeBlock}

    def __init__(self, text: str) -> None:
        super().__init__(text, hyperlinks=False)
        # Rich reserves columns for each nested quote/list, and ellipsizes table cells.
        # Extremely narrow layouts fall back to the source so every word is reachable.
        self.minimum_width = 4 * max((token.level for token in self.parsed), default=0)
        self.has_table = any(token.type == "table_open" for token in self.parsed)
        # Raw HTML in a reply is often an example. Display block HTML as code
        # and inline tags literally, including incomplete or unmatched tags.
        pending = list(self.parsed)
        while pending:
            token = pending.pop()
            if token.type == "html_block":
                token.type = "fence"
            elif token.type == "html_inline":
                token.type = "text"
            pending.extend(token.children or [])

    def rows(self, console: Console) -> list[StyleAndTextTuples]:
        if console.width < self.minimum_width:
            return []
        rows: list[StyleAndTextTuples] = []
        for segments in console.render_lines(self, pad=False):
            fragments: StyleAndTextTuples = []
            for segment in segments:
                if segment.control:
                    continue
                if self.has_table and "…" in segment.text:
                    return []
                # Only typographic attributes cross into the terminal renderer.
                # Markdown entities can decode to controls after input sanitization.
                attrs = segment.style
                style = " ".join(
                    attr
                    for attr in ("bold", "italic", "underline", "strike")
                    if attrs is not None and getattr(attrs, attr)
                )
                if attrs is not None and attrs.meta.get("xlr_code"):
                    style = f"{style} {_fg(attrs.color)}".strip()
                fragments.append((style, literal(segment.text)))
            rows.append(fragments)
        return rows if any(text.strip() for row in rows for _, text, *_ in row) else []


# Rows laid out above the viewport ahead of a scroll. A resize or a resumed
# session lays out from the newest entry up to this, not the whole history:
# Markdown layout costs milliseconds per answer (scripts/bench_transcript.py).
LAYOUT_AHEAD = 200


def _label_rows(role: _Role, previous: _Role | None, console: Console) -> list[StyleAndTextTuples]:
    """The speaker line (after a blank row) when the speaker changes."""
    if role not in _LABELS or (role == previous and role not in {"user", "assistant", "partial"}):
        return []
    rows: list[StyleAndTextTuples] = [[]] if previous is not None else []
    style = role if role != "stream" else "assistant"
    rows.extend(
        [(f"class:{style}", line.plain)]
        for line in Text(_LABELS[role]).wrap(console, console.width)
    )
    return rows


@dataclass
class _Entry:
    role: _Role
    text: str
    document: _Markdown | None = None  # Parsed on first display and reused on resize.

    def rows(self, console: Console, previous: _Role | None) -> list[StyleAndTextTuples]:
        width = console.width
        rows = _label_rows(self.role, previous, console)
        if self.role == "assistant" and width >= 12 and self.text.strip():
            if self.document is None:
                self.document = _Markdown(self.text)
            rendered = self.document.rows(console)
            if rendered:
                return rows + rendered
        if self.role in {"system", "command", "warning", "error", "thinking", "metadata"}:
            style = "class:metadata" if self.role == "metadata" else ""
            rows.extend(
                [(style, row.plain)] for row in Text(self.text.expandtabs(4)).wrap(console, width)
            )
        else:
            rows.extend([("", row)] for line in self.text.split("\n") for row in _wrap(line, width))
        return rows


class Transcript(UIControl):
    """Append-only entries and a replaceable plain-text streaming preview."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[_Entry] = []
        self._tail_role: WriteRole = "plain"
        self._tail = self._preview = ""
        self._rows: list[StyleAndTextTuples] = []
        self._generation = self._rendered_generation = 0
        self._rendered = 0
        self._previous: _Role | None = None
        self._console = _layout_console(1)
        self._pending_key: tuple[WriteRole, str, str] | None = None
        self._pending_rows: list[StyleAndTextTuples] = []
        self.top: int | None = None  # None follows the newest output.
        self._last_top = self._bottom = 0
        self.page_size = 1
        self._found: int | None = None  # the row of the current Ctrl+F match
        # Rows cover entries[_start:_rendered] of _laid, the list they came from.
        self._start = 0
        self._laid: list[_Entry] = self._entries
        # The streaming preview's finished lines, laid out once: (key, text, rows).
        self._stream: tuple[tuple[_Role | None, int], str, list[StyleAndTextTuples]] | None = None

    def _flush_tail(self) -> None:
        if self._tail:
            self._entries.append(_Entry(self._tail_role, self._tail))
            self._tail = ""

    def write(self, text: str, *, role: WriteRole = "system") -> None:
        with self._lock:
            if role != self._tail_role:
                self._flush_tail()
                self._tail_role = role
            pieces = literal(text).split("\n")
            pieces[0] = self._tail + pieces[0]
            self._tail = pieces.pop()
            self._entries.extend(_Entry(role, line) for line in pieces)

    def write_user(self, text: str) -> None:
        with self._lock:
            self._flush_tail()
            self._entries.append(_Entry("user", literal(text)))

    def write_answer(self, text: str, *, complete: bool = True) -> None:
        with self._lock:
            self._flush_tail()
            self._preview = ""
            self._entries.append(_Entry("assistant" if complete else "partial", literal(text)))

    def preview(self, text: str) -> None:
        with self._lock:
            self._preview = literal(text)

    def clear(self) -> None:
        with self._lock:
            # A new list: a layout still reading the old one is never cut short.
            self._entries = []
            self._tail = self._preview = ""
            self._generation += 1

    def row_count(self, width: int) -> int:
        """Lay out pending changes and measure the result without moving the viewport.

        After a resize or a clear only the newest rows are laid out (``LAYOUT_AHEAD``
        above the end); ``_extend_up`` adds older ones when a scroll needs them."""
        width = max(1, width)
        # Snapshot under the lock. Markdown layout never blocks a worker's writes.
        with self._lock:
            cleared = self._rendered_generation != self._generation
            reflow = cleared or self._console.width != width
            entries = self._entries
            count = len(entries)
            pending = self._tail_role, self._tail, self._preview
            self._rendered_generation = self._generation
        if cleared:
            self.top = None
        if reflow:
            self._found = None  # rows move: the next search step finds it again
            self._console = _layout_console(width)
            self._rows = []
            self._laid = entries
            self._start = self._rendered = count
            self._previous = entries[count - 1].role if count else None
            self._pending_key = None
            self._stream = None
            # Following the newest output (the usual case, and a resumed
            # session) needs only the last rows. A reader scrolled back keeps
            # the old behaviour: everything, so their row index still means
            # the same place.
            kept = self.top
            self._extend_up(LAYOUT_AHEAD if kept is None else sys.maxsize)
            self.top = kept
        added = count - self._rendered
        for entry in entries[self._rendered : count]:
            self._rows.extend(entry.rows(self._console, self._previous))
            self._previous = entry.role
        self._rendered = count
        if added or reflow or self._pending_key != pending:
            self._pending_rows = []
            role, tail, preview = pending
            if tail:
                self._pending_rows.extend(_Entry(role, tail).rows(self._console, self._previous))
            if preview:
                self._pending_rows.extend(
                    self._stream_rows(preview, role if tail else self._previous)
                )
            self._pending_key = pending
        return len(self._rows) + len(self._pending_rows)

    def _stream_rows(self, preview: str, previous: _Role | None) -> list[StyleAndTextTuples]:
        """The streaming preview's rows. Finished lines are laid out once and
        kept while the preview only grows, so a long reply costs one line per
        frame, not the whole reply (the preview is plain text)."""
        width = self._console.width
        cut = preview.rfind("\n") + 1
        head = preview[:cut]
        key = (previous, width)
        if self._stream is None or self._stream[0] != key or not head.startswith(self._stream[1]):
            self._stream = (key, "", _label_rows("stream", previous, self._console))
        _key, done, rows = self._stream
        if len(head) > len(done):
            for line in head[len(done) : -1].split("\n"):
                rows.extend([("", row)] for row in _wrap(line, width))
            self._stream = (key, head, rows)
        return rows + [[("", row)] for row in _wrap(preview[cut:], width)]

    def _extend_up(self, wanted: int) -> int:
        """Lay out older entries above the rows until ``wanted`` more rows (or
        the first entry); keep the viewport, a find mark and bounds in place."""
        chunks: list[list[StyleAndTextTuples]] = []
        added = 0
        index = self._start
        while index > 0 and added < wanted:
            index -= 1
            previous = self._laid[index - 1].role if index else None
            chunk = self._laid[index].rows(self._console, previous)
            chunks.append(chunk)
            added += len(chunk)
        if not chunks:
            return 0
        self._rows[0:0] = [row for chunk in reversed(chunks) for row in chunk]
        self._start = index
        if self.top is not None:
            self.top += added
        if self._found is not None:
            self._found += added
        self._last_top += added
        self._bottom += added
        return added

    def to_start(self) -> None:
        """Home: lay out everything and show the first row."""
        self._extend_up(sys.maxsize)
        self.top = 0

    def create_content(self, width: int, height: int) -> UIContent:
        self.page_size = max(1, height - 1)
        total = self.row_count(width)
        if self._start and (total < 2 * height or (self.top is not None and self.top < height)):
            total += self._extend_up(max(LAYOUT_AHEAD, 2 * height))
        self._bottom = max(0, total - height)
        self._last_top = self._bottom if self.top is None else min(self.top, self._bottom)
        end = self._last_top + height
        rows = self._rows[self._last_top : end]
        rows += self._pending_rows[
            max(0, self._last_top - len(self._rows)) : max(0, end - len(self._rows))
        ]
        if self._found is not None and self._last_top <= self._found < end:
            at = self._found - self._last_top
            rows = list(rows)
            marked: StyleAndTextTuples = []
            for fragment in rows[at]:
                marked.append((f"{fragment[0]} class:find-match", fragment[1]))
            rows[at] = marked
        return UIContent(get_line=rows.__getitem__, line_count=len(rows), show_cursor=False)

    def find(self, term: str, step: int) -> tuple[int, int]:
        """Ctrl+F on the rows laid out at the current width: ``step`` 0 goes to
        the newest match, -1 to the one before the current match, 1 after it.
        Scrolls it into view and returns (its position from 1, matches); (0, 0)
        when nothing matches."""
        wanted = term.casefold()
        self._extend_up(sys.maxsize)  # a search covers the whole conversation
        rows = self._rows + self._pending_rows
        hits = (
            [i for i, row in enumerate(rows) if wanted in "".join(f[1] for f in row).casefold()]
            if wanted
            else []
        )
        if not hits:
            self._found = None
            return 0, 0
        if step == 0 or self._found is None:
            index = len(hits) - 1
        else:
            before = [i for i, row in enumerate(hits) if row < self._found]
            after = [i for i, row in enumerate(hits) if row > self._found]
            if step < 0:
                index = before[-1] if before else 0
            else:
                index = after[0] if after else len(hits) - 1
        self._found = hits[index]
        self.top = max(0, self._found - self.page_size // 2)
        return index + 1, len(hits)

    def end_find(self) -> None:
        self._found = None

    @property
    def overflows(self) -> bool:
        return self._bottom > 0 or self._start > 0

    def scroll(self, amount: int) -> None:
        # From where the view is now: ``top`` may have changed (Home, a find)
        # since the last paint set ``_last_top``, when keys arrive together.
        current = self._bottom if self.top is None else min(self.top, self._bottom)
        if current + amount < 0 and self._start:
            current += self._extend_up(max(LAYOUT_AHEAD, -(current + amount)))
        target = max(0, current + amount)
        self.top = None if target >= self._bottom else target

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self.scroll(-3)
        elif mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(3)

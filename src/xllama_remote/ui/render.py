# SPDX-License-Identifier: MIT
"""Rendering of streamed replies and agent events for humans and scripts."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, TextIO

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from xllama_remote.api.client import RequestProgress
from xllama_remote.api.errors import StreamTruncatedError
from xllama_remote.api.wire import StreamEvent
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.ui import output

OutputFormat = Literal["text", "json", "stream-json"]
FORMATS: tuple[OutputFormat, ...] = ("text", "json", "stream-json")

STYLE = {
    "tool_call": ("cyan", "●"),
    "tool_result": ("dim", "  ⎿"),
    "denied": ("red", "  ✗"),
    "retry": ("yellow", "  ↻"),
    "warning": ("yellow", "!"),
    "info": ("dim", "·"),
    "queue": ("dim", "·"),
}
RESULT_LINES = 4  # a result's first lines; the model sees all of it


# This OS's path separators (Windows: ``\\`` and ``/``), as a regex class.
_SEP = "[" + re.escape(os.sep + (os.altsep or "")) + "]"
# What may not come just before a path for it to be one (a word, another path).
_BEFORE = r"(?<![\w.~" + re.escape(os.sep + (os.altsep or "")) + "-])"


def short_paths(text: str, cwd: Path | None) -> str:
    """Paths under the working folder as relative ones, the home folder as ``~``."""
    if cwd is not None and (folder := cwd.resolve()) != Path(folder.anchor):
        # Only whole path components: /tmp/a must not eat the start of /tmp/ab.
        start = _BEFORE + re.escape(str(folder))
        text = re.sub(start + _SEP, "", text)
        text = re.sub(start + r"(?![^\s\"'),:;\]])", ".", text)
    home = Path.home()
    if home == Path(home.anchor):
        return text
    return re.sub(re.escape(str(home)) + _SEP, lambda m: "~" + m.group()[-1], text)


def _call_line(event: AgentEvent, cwd: Path | None) -> str:
    """``read_file path=notes.txt offset=3`` from the call's arguments."""
    args = event.data.get("args")
    name = event.data.get("tool") or event.message.split(" ", 1)[0]
    if not isinstance(args, dict) or not args:
        return str(name) if isinstance(args, dict) else event.message
    parts = []
    for key, value in args.items():
        # Shorten paths before cutting long values, or the cut hides the prefix.
        shown = short_paths(
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), cwd
        )
        if isinstance(value, str) and (not value or any(c.isspace() for c in value)):
            shown = json.dumps(value, ensure_ascii=False)
        if len(shown) > 80:
            shown = shown[:77] + "…"
        parts.append(f"{key}={shown}")
    return f"{name} " + " ".join(parts)


def queue_label(ahead: int) -> str:
    """The status of a daemon turn waiting for the console."""
    return f"waiting for the console · {ahead} ahead"


def format_event(event: AgentEvent, cwd: Path | None) -> tuple[str, str] | None:
    """Compact a tool or system event for display in either terminal renderer."""
    found = STYLE.get(event.kind)
    if found is None:
        return None
    if event.kind == "queue" and not event.data.get("ahead"):
        return None  # admitted: nothing to add to a printed line
    style, prefix = found
    if event.kind == "tool_call":
        text = _call_line(event, cwd)
    elif event.kind == "queue":
        text = queue_label(int(event.data["ahead"]))
    else:
        text = event.message
    text = short_paths(text, cwd)
    if event.kind == "tool_result":
        lines = text.splitlines() or [""]
        more = len(lines) - RESULT_LINES
        lines = lines[:RESULT_LINES] + ([f"… {more} more lines"] if more > 0 else [])
        text = "\n     ".join(lines)
    return style, f"{prefix} {text}"


def print_event(
    event: AgentEvent,
    *,
    literal: bool = False,
    cwd: Path | None = None,
    console: Console | None = None,
) -> None:
    """Print a styled human view of an agent event on stderr."""
    formatted = format_event(event, cwd)
    if formatted is None:
        return
    style, text = formatted
    text = output.literal(text) if literal else text
    # soft_wrap: the terminal wraps long lines; Rich would cut them with newlines.
    (console or output.err()).print(
        text, style=style, markup=False, highlight=False, soft_wrap=True
    )


def jsonl_event(event: AgentEvent) -> None:
    """``--output-format stream-json`` view of an agent event."""
    output.emit_jsonl({"type": event.kind, "message": event.message, **event.data})


def event_printer(
    fmt: OutputFormat,
    quiet: bool = False,
    *,
    cwd: Path | None = None,
    warnings: list[str] | None = None,
) -> Callable[[AgentEvent], None] | None:
    """How agent events reach the user. With ``warnings``, the run's warnings
    are also collected there for the result object's ``warnings`` key (``json``
    prints nothing else; ``stream-json`` has streamed them as events too)."""

    def collect(event: AgentEvent) -> None:
        if warnings is not None and event.kind == "warning":
            warnings.append(event.message)

    if fmt == "stream-json":

        def stream(event: AgentEvent) -> None:
            jsonl_event(event)
            collect(event)

        return stream
    if fmt == "json":
        return collect if warnings is not None else None
    if quiet:
        return None
    return lambda event: print_event(event, cwd=cwd)


def stream_text(
    events: Iterable[StreamEvent],
    *,
    out: TextIO | None = None,
    on_text: Callable[[str], None] | None = None,
) -> StreamEvent:
    """Write token pieces as they arrive; return the merged final event.

    On truncation or Ctrl-C the partial text has already been written and is
    attached to the exception (``StreamTruncatedError.partial``) or returned
    with ``finish_reason="interrupted"``.
    """
    stream = out or sys.stdout
    pieces: list[str] = []
    last = StreamEvent()
    splitter = ThinkSplitter()

    def emit(parts: list[tuple[bool, str]]) -> None:
        for thinking, text in parts:
            if thinking:
                continue  # reasoning is not part of the answer
            pieces.append(text)
            if on_text:
                on_text(text)
            else:
                stream.write(text)
                stream.flush()

    try:
        for event in events:
            if event.text:
                emit(splitter.feed(event.text))
            last = event
        emit(splitter.flush())
    except StreamTruncatedError:
        if not on_text:
            stream.write("\n")
        raise
    except KeyboardInterrupt:
        if not on_text:
            stream.write("\n")
        return StreamEvent(text="".join(pieces), finish_reason="interrupted", model=last.model)
    if not on_text:
        stream.write("\n")
        stream.flush()
    return StreamEvent(
        text="".join(pieces).strip(),
        finish_reason=last.finish_reason,
        model=last.model,
        usage=last.usage,
    )


def markdown(text: str) -> None:
    """Render a finished reply as Markdown on a terminal, plain otherwise."""
    if output.is_tty():
        output.out().print(Markdown(text))
    else:
        sys.stdout.write(text + "\n")


def repl_markdown(console: Console, text: str) -> None:
    console.print(Markdown(output.literal(text), hyperlinks=False))


def progress_label(event: RequestProgress) -> str:
    if event.phase == "retry":
        label = "Rate limit" if event.status_code == 429 else "Busy"
        return f"{label} {event.delay:.2g}s"
    return {
        "sending": "Requesting…",
        "waiting": "Waiting…",
        "receiving": "Generating…",
    }[event.phase]


class ReplProgress:
    """Display a single transient status line during a blocking request."""

    def __init__(self, console: Console) -> None:
        self.live = Live(
            console=console,
            transient=True,
            auto_refresh=False,
            redirect_stdout=False,
            redirect_stderr=False,
        )

    def update(self, event: RequestProgress) -> None:
        text = progress_label(event)
        frame = Text(text, no_wrap=True, overflow="ellipsis")
        frame.truncate(max(1, min(16, self.live.console.width - 1)), overflow="ellipsis")
        self.live.start()
        self.live.update(frame, refresh=True)

    def close(self) -> None:
        if self.live.is_started:
            self.live.update(Text())
            self.live.stop()


class ReplReply:
    """Keep a bounded preview on screen and commit the full answer to scrollback."""

    def __init__(self, out: TextIO, console: Console | None, *, provisional: bool = False) -> None:
        self.out = out
        self.provisional = provisional
        self.console = console
        self.pieces: list[str] = []
        self.preview = ""
        self.next_refresh = 0.0
        self.live = (
            Live(
                console=console,
                transient=True,
                auto_refresh=False,
                redirect_stdout=False,
                redirect_stderr=False,
                vertical_overflow="crop",
            )
            if console is not None
            else None
        )

    def write(self, text: str) -> None:
        self.pieces.append(text)
        shown = output.literal(text)
        if self.live is None:
            if not self.provisional:
                self.out.write(shown)
                self.out.flush()
            return

        self.preview = (self.preview + shown)[-4096:]
        now = time.monotonic()
        if not self.live.is_started or now >= self.next_refresh:
            # Keep the transient preview short so an ordinary terminal resize
            # can reflow the transcript without wrapping the preview itself.
            width = max(1, min(16, self.live.console.width - 1))
            snippet = " ".join(self.preview.split())
            lines = Text(snippet).wrap(self.live.console, width)
            frame = Text(lines[-1].plain if lines else "", no_wrap=True, overflow="crop")
            self.live.start()
            self.live.update(frame, refresh=True)
            self.next_refresh = now + 0.1

    def pause(self) -> None:
        if self.live is not None and self.live.is_started:
            self.live.update(Text())
            self.live.stop()

    def finish(self, *, complete: bool) -> str:
        self.pause()
        text = "".join(self.pieces)
        if self.console is not None and complete and text.strip():
            repl_markdown(self.console, text)
        elif (self.console is not None or self.provisional) and text:
            self.out.write(output.literal(text) + "\n")
        elif text or complete:
            self.out.write("\n")
        self.out.flush()
        return text.strip()


class ReplStream:
    """Render a request's visible text and optional reasoning in separate streams."""

    def __init__(
        self,
        out: TextIO,
        err: TextIO,
        console: Console | None,
        *,
        show_thinking: bool,
        provisional: bool = False,
    ) -> None:
        self.err = err
        self.reply = ReplReply(out, console, provisional=provisional)
        self.splitter = ThinkSplitter()
        self.show_thinking = show_thinking
        self.noted = False
        self.thinking_midline = False
        # On a terminal the "thinking…" mark is erased when the answer starts.
        self.transient = output.can_redraw(err)
        self.dim = self.transient and output.use_color(err)
        self.mark_shown = False

    def feed(self, event: StreamEvent) -> None:
        if event.reasoning:
            self._show([(True, event.reasoning)])
        if event.text:
            self._show(self.splitter.feed(event.text))

    def pause(self) -> None:
        self._end_thinking_line()
        self.reply.pause()

    def finish(self, *, complete: bool) -> str:
        try:
            self._show(self.splitter.flush())
        finally:
            self._end_thinking_line()
            text = self.reply.finish(complete=complete)
        return text

    def _end_thinking_line(self) -> None:
        if self.mark_shown:
            self.err.write("\r\x1b[2K")  # erase the transient "thinking…" mark
            self.err.flush()
            self.mark_shown = False
        if self.thinking_midline:
            self.err.write("\n")
            self.err.flush()
            self.thinking_midline = False

    def _show(self, parts: list[tuple[bool, str]]) -> None:
        for thinking, text in parts:
            if not thinking:
                self._end_thinking_line()
                self.reply.write(text)
            elif self.show_thinking:
                self.reply.pause()
                shown = output.literal(text)
                if shown:
                    self.err.write(shown)
                    self.err.flush()
                    self.thinking_midline = not shown.endswith("\n")
            elif not self.noted:
                self.reply.pause()
                if self.transient:
                    self.err.write("  \x1b[2mthinking…\x1b[0m" if self.dim else "  thinking…")
                    self.mark_shown = True
                else:
                    self.err.write("(thinking…)\n")  # logs and pipes keep a plain line
                self.err.flush()
                self.noted = True


def result_object(**fields: Any) -> dict[str, Any]:
    """The single ``--output-format json`` object (same keys for chat and agent).

    ``trace`` has one entry per request (``StepTrace.as_dict``); ``warnings``
    the run's warnings, which ``json`` does not print as they happen."""
    keys = (
        "final",
        "stopped",
        "steps",
        "model",
        "finish_reason",
        "usage",
        "trace",
        "warnings",
        "session",
        "messages",
    )
    return {k: fields.get(k) for k in keys}

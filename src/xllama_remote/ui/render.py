# SPDX-License-Identifier: MIT
"""Rendering of streamed replies and agent events for humans and scripts."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterable
from typing import Any, Literal, TextIO

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from xllama_remote.api.client import RequestProgress, StreamEvent
from xllama_remote.api.errors import StreamTruncatedError
from xllama_remote.harness.agent import AgentEvent
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.ui import output

OutputFormat = Literal["text", "json", "stream-json"]

STYLE = {
    "tool_call": ("cyan", "→"),
    "tool_result": ("dim", " "),
    "denied": ("red", "✗"),
    "retry": ("yellow", "↻"),
    "warning": ("yellow", "!"),
    "info": ("dim", "·"),
}


def print_event(event: AgentEvent, *, literal: bool = False) -> None:
    """Human view of an agent event, on stderr (stdout stays the answer)."""
    found = STYLE.get(event.kind)
    if found is None:
        return
    style, prefix = found
    text = output.literal(event.message) if literal else event.message
    if event.kind == "tool_result":
        lines = text.splitlines()
        more = f"\n… ({len(lines) - 6} more lines)" if len(lines) > 6 else ""
        text = "\n".join(lines[:6]) + more
    output.err().print(f"{prefix} {text}", style=style, markup=False, highlight=False)


def jsonl_event(event: AgentEvent) -> None:
    """``--output-format stream-json`` view of an agent event."""
    output.emit_jsonl({"type": event.kind, "message": event.message, **event.data})


def event_printer(fmt: OutputFormat, quiet: bool = False) -> Callable[[AgentEvent], None] | None:
    if fmt == "stream-json":
        return jsonl_event
    if fmt == "json" or quiet:
        return None
    return print_event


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
        if event.phase == "retry":
            label = "Rate limit" if event.status_code == 429 else "Busy"
            text = f"{label} {event.delay:.2g}s"
        else:
            text = {
                "sending": "Requesting…",
                "waiting": "Waiting…",
                "receiving": "Generating…",
            }[event.phase]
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
                self.err.write("(thinking…)\n")
                self.err.flush()
                self.noted = True


def result_object(**fields: Any) -> dict[str, Any]:
    """The single ``--output-format json`` object (same keys for chat and agent)."""
    keys = ("final", "stopped", "steps", "model", "finish_reason", "usage", "session", "messages")
    return {k: fields.get(k) for k in keys}

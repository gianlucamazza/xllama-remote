# SPDX-License-Identifier: MIT
"""Rendering of streamed replies and agent events for humans and scripts."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from typing import Any, Literal, TextIO

from rich.markdown import Markdown

from xllama_remote.api.client import StreamEvent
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


def print_event(event: AgentEvent) -> None:
    """Human view of an agent event, on stderr (stdout stays the answer)."""
    found = STYLE.get(event.kind)
    if found is None:
        return
    style, prefix = found
    text = event.message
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


def result_object(**fields: Any) -> dict[str, Any]:
    """The single ``--output-format json`` object (same keys for chat and agent)."""
    keys = ("final", "stopped", "steps", "model", "finish_reason", "usage", "session", "messages")
    return {k: fields.get(k) for k in keys}

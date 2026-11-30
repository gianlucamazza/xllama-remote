# SPDX-License-Identifier: MIT
"""Search saved sessions: before opening the REPL, or from /sessions in it."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from prompt_toolkit.layout import Layout

from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui.picker import picker_layout, run_picker


def session_picker_layout(
    sessions: Sequence[SessionInfo],
    finish: Callable[[SessionInfo | None], None],
    *,
    current: str | None = None,
    delete: Callable[[SessionInfo], str | None] | None = None,
    fill: bool = False,
) -> Layout:
    """Newest first; this chat's session marked and chosen first. With
    ``delete``, Del twice deletes a session (never the open one)."""
    recent = sorted(sessions, key=lambda item: item.updated, reverse=True)

    def label(item: SessionInfo) -> str:
        mark = "  [this chat]" if item.id == current else ""
        return f"{item.title}  ·  {item.id}{mark}"

    def details(item: SessionInfo) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item.updated))
        model = item.model or "default"
        return f"ID: {item.id} · {when} · {item.messages} messages\nModel: {model}"

    def remove(item: SessionInfo) -> str | None:
        if item.id == current:
            return "this chat's session stays open: it cannot be deleted here"
        return delete(item) if delete is not None else "deleting is off"

    return picker_layout(
        recent,
        label=label,
        details=details,
        search=lambda item: f"{item.title} {item.id}",
        fill=fill,
        header="Filter by title or ID · ↑↓ select · Enter opens · Esc cancels",
        title="Sessions",
        initial=next((item for item in recent if item.id == current), None),
        empty="No matching sessions",
        finish=finish,
        delete=remove if delete is not None else None,
    )


def pick_session(sessions: Sequence[SessionInfo], *, color: bool = True) -> str | None:
    if not sessions:
        return None

    def build(finish: Callable[[SessionInfo | None], None]) -> Layout:
        return session_picker_layout(sessions, finish)

    chosen: SessionInfo | None = run_picker(build, color=color)
    return chosen.id if chosen is not None else None

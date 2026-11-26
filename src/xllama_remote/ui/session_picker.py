# SPDX-License-Identifier: MIT
"""Search saved sessions before opening the REPL."""

from __future__ import annotations

import time
from collections.abc import Sequence

from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui.picker import pick


def pick_session(sessions: Sequence[SessionInfo], *, color: bool = True) -> str | None:
    recent = sorted(sessions, key=lambda item: item.updated, reverse=True)

    def details(item: SessionInfo) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item.updated))
        return f"ID: {item.id} · {when}\nModel: {item.model or 'default'}"

    chosen = pick(
        recent,
        label=lambda item: f"{item.title}  ·  {item.id}",
        details=details,
        search=lambda item: f"{item.title} {item.id}",
        header="Filter by title or ID · ↑↓ select · Enter opens · Esc cancels",
        empty="No matching sessions",
        color=color,
    )
    return chosen.id if chosen is not None else None

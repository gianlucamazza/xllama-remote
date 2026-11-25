# SPDX-License-Identifier: MIT
"""How a turn decides which tools to offer: one function for REPL, run and evals.

Keeping this in one place means ``xlr model eval`` always measures exactly
what users run, whatever the policy is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from xllama_remote.harness.agent import chat_system
from xllama_remote.harness.context import plain_messages
from xllama_remote.harness.language import detect
from xllama_remote.harness.tool_select import select
from xllama_remote.harness.tools import Tool

Message = dict[str, Any]


def offered_tools(profile: list[Tool], text: str, *, follow_up: bool = False) -> list[Tool]:
    """The tools to send with this turn (empty = plain chat)."""
    return select(profile, text, keep_if_recent=follow_up)


def reply_language(text: str, previous: str | None = None) -> str | None:
    """The language to state in the system prompt for this turn."""
    return detect(text) or previous


def chat_messages(
    history: list[Message], text: str, *, language: str | None, cwd: Path | None
) -> list[Message]:
    """Messages for the plain chat path: a fresh system message, no tool turns."""
    prior = [m for m in plain_messages(history) if m["role"] != "system"]
    return [chat_system(language, cwd), *prior, {"role": "user", "content": text}]

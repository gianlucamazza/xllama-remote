# SPDX-License-Identifier: MIT
"""Client-side context budget for small context windows (default 2048 tokens).

The server also trims (oldest turns first), but trimming here keeps the
behaviour visible and lets the harness drop whole tool groups instead of
orphaning a ``tool`` message from the ``tool_calls`` that produced it.

Ladder, cheapest first:

1. truncate long tool outputs (head + tail);
2. replace all but the newest ``keep_tool_results`` tool outputs with a stub;
3. drop the oldest turn groups, never the system message or the final turn.
"""

from __future__ import annotations

import json
from typing import Any

from xllama_remote.harness import environment

Message = dict[str, Any]

TOOL_OUTPUT_LIMIT = 1500
ELIDED = "[tool result elided to save context]"


def estimate_tokens(messages: list[Message], tools: list[dict[str, Any]] | None = None) -> int:
    """Conservative estimate: ~3 chars per token plus per-message overhead.

    No tokenizer runs on the client; small-model tokenizers average 3.5–4
    chars/token on English, so 3 errs on the side of fitting.
    """
    chars = 0
    for message in messages:
        for key in ("content", "reasoning_content"):  # kept with keep_reasoning
            text = message.get(key)
            if isinstance(text, str):
                chars += len(text)
        if message.get("tool_calls"):
            chars += len(json.dumps(message["tool_calls"]))
    if tools:
        chars += len(json.dumps(tools))
    return chars // 3 + 4 * len(messages) + 8


def truncate_text(text: str, limit: int = TOOL_OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... {cut} chars truncated ...]\n{text[-tail:]}"


def _groups(messages: list[Message]) -> list[list[Message]]:
    """Split into atomic groups: an assistant ``tool_calls`` message owns the
    ``tool`` messages that follow it."""
    groups: list[list[Message]] = []
    for message in messages:
        if message.get("role") == "tool" and groups and groups[-1][0].get("tool_calls"):
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups


def fit(
    messages: list[Message],
    *,
    n_ctx: int,
    reserve: int,
    tools: list[dict[str, Any]] | None = None,
    keep_tool_results: int = 3,
) -> list[Message]:
    """Return a copy of ``messages`` that fits ``n_ctx - reserve`` (best effort)."""
    budget = max(n_ctx - reserve, 64)
    out = [dict(m) for m in messages]

    for m in out:
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            m["content"] = truncate_text(m["content"])
    if estimate_tokens(out, tools) <= budget:
        return out

    tool_idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    for i in tool_idx[: max(len(tool_idx) - keep_tool_results, 0)]:
        out[i]["content"] = ELIDED
    if estimate_tokens(out, tools) <= budget:
        return out

    system = [m for m in out[:1] if m.get("role") == "system"]
    groups = _groups(out[len(system) :])
    # Keep the final user turn and everything after it (the current exchange).
    last_user = max(
        (i for i, g in enumerate(groups) if g[0].get("role") == "user"), default=len(groups) - 1
    )
    if last_user > 0 and environment.is_block(groups[last_user - 1][0]):
        last_user -= 1  # the current turn's environment block belongs to it
    protected = groups[last_user:]
    droppable = groups[:last_user]
    while droppable:
        candidate = system + [m for g in droppable + protected for m in g]
        if estimate_tokens(candidate, tools) <= budget:
            return candidate
        droppable.pop(0)
    return system + [m for g in protected for m in g]


def plain_messages(messages: list[Message]) -> list[Message]:
    """History for the plain chat path (no ``tools`` in the request).

    The server accepts only system/user/assistant with string content there,
    so tool results and tool-call-only assistant turns are dropped; an
    assistant turn that also had text keeps the text.
    """
    out: list[Message] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            continue
        out.append({"role": role, "content": content})
    return out


def reply_reserve(max_tokens: int) -> int:
    """Mirror the server's reserve: ``max(n_predict, 250) + 1``."""
    return max(max_tokens, 250) + 1

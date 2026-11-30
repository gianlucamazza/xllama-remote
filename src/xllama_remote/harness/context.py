# SPDX-License-Identifier: MIT
"""Client-side context budget for small context windows (default 2048 tokens).

The server also trims (oldest turns first), but trimming here keeps the
behaviour visible and lets the harness drop whole tool groups instead of
orphaning a ``tool`` message from the ``tool_calls`` that produced it.

Ladder, cheapest first:

1. truncate long tool outputs (head + tail);
2. replace all but the newest ``keep_tool_results`` tool outputs with a stub;
3. drop the oldest turn groups, never the system message or the final turn.

By default each request is fitted on its own with the least cut: once the
history is full, every new tool result shifts which outputs are stubbed and
every turn drops one more group, so the prompt's prefix changes and a server's
prompt cache misses (a full prefill, ~20 s per 750 tokens on the console).
With a :class:`FitState` the cut is stable instead: what has been cut stays
cut, and when more must go it cuts down to ``LOW_WATER`` of the budget, so the
next turns fit without moving it (Anthropic's ``clear_at_least``, opencode's
``PRUNE_MINIMUM``). With ``informative_stubs`` a stubbed result names the call
that produced it, so the model can run it again (the "keep the record of the
call" practice).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from xllama_remote.harness import environment

Message = dict[str, Any]

TOOL_OUTPUT_LIMIT = 1500
ELIDED = "[tool result elided to save context]"
LOW_WATER = 0.6  # a stable cut leaves the history at this share of its budget


@dataclass
class FitState:
    """A stable fit's cut so far. It only grows within one history, so the
    kept part starts the same way on every request; reset it when the history
    is replaced (``/clear``, ``/compact``)."""

    elided: int = 0  # the oldest tool results replaced by a stub
    dropped: int = 0  # the oldest droppable turn groups left out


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


def breakdown(messages: list[Message]) -> dict[str, int]:
    """Estimated tokens of a history by part, for ``/status``: what to cut
    (or ``/compact``) when the context fills."""
    parts: dict[str, list[Message]] = {
        "system": [],
        "conversation": [],
        "tool calls": [],
        "tool outputs": [],
        "environment": [],
    }
    for message in messages:
        role = message.get("role")
        if role == "system":
            parts["system"].append(message)
        elif environment.is_block(message):
            parts["environment"].append(message)
        elif role == "tool":
            parts["tool outputs"].append(message)
        elif message.get("tool_calls"):
            parts["tool calls"].append(message)
        else:
            parts["conversation"].append(message)
    return {name: estimate_tokens(group) - 8 if group else 0 for name, group in parts.items()}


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


def _stub(messages: list[Message], index: int, informative: bool) -> str:
    """The text that replaces an old tool result."""
    if not informative:
        return ELIDED
    wanted = messages[index].get("tool_call_id")
    for message in reversed(messages[:index]):
        for call in message.get("tool_calls") or ():
            if not isinstance(call, dict) or (wanted and call.get("id") != wanted):
                continue
            function = call.get("function") or {}
            args = str(function.get("arguments") or "")
            if len(args) > 120:
                args = args[:117] + "..."
            name = function.get("name") or "the tool"
            return f"[result of {name} {args} elided to save context; call it again if you need it]"
    return ELIDED


def fit(
    messages: list[Message],
    *,
    n_ctx: int,
    reserve: int,
    tools: list[dict[str, Any]] | None = None,
    keep_tool_results: int = 3,
    state: FitState | None = None,
    informative_stubs: bool = False,
) -> list[Message]:
    """Return a copy of ``messages`` that fits ``n_ctx - reserve`` (best effort).

    ``state`` makes the cut stable across requests (module doc)."""
    budget = max(n_ctx - reserve, 64)
    out = [dict(m) for m in messages]

    for m in out:
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            m["content"] = truncate_text(m["content"])
    if state is not None:
        return _fit_stable(out, budget, tools, state, informative_stubs)
    if estimate_tokens(out, tools) <= budget:
        return out

    tool_idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    for i in tool_idx[: max(len(tool_idx) - keep_tool_results, 0)]:
        out[i]["content"] = _stub(out, i, informative_stubs)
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


def _split(out: list[Message]) -> tuple[list[Message], list[list[Message]], list[list[Message]]]:
    """System message, droppable groups, and the protected current exchange."""
    system = [m for m in out[:1] if m.get("role") == "system"]
    groups = _groups(out[len(system) :])
    last_user = max(
        (i for i, g in enumerate(groups) if g[0].get("role") == "user"), default=len(groups) - 1
    )
    if last_user > 0 and environment.is_block(groups[last_user - 1][0]):
        last_user -= 1  # the current turn's environment block belongs to it
    return system, groups[:last_user], groups[last_user:]


def _fit_stable(
    out: list[Message],
    budget: int,
    tools: list[dict[str, Any]] | None,
    state: FitState,
    informative: bool,
) -> list[Message]:
    """Apply the cut in ``state``; when the result does not fit, extend the
    cut (stubs first, then whole groups, oldest first) down to ``LOW_WATER``
    of the budget and remember it."""
    tool_idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    # Results already stubbed stay stubbed. A new cut may stub down to the
    # newest result: keeping the newest ``keep_tool_results`` would move the
    # boundary on every new result, which is the cache miss this avoids.
    stubbable = max(len(tool_idx) - 1, 0)
    state.elided = min(state.elided, stubbable)

    def assemble() -> list[Message]:
        stubbed = [dict(m) for m in out]
        for i in tool_idx[: state.elided]:
            stubbed[i]["content"] = _stub(out, i, informative)
        system, droppable, protected = _split(stubbed)
        state.dropped = min(state.dropped, len(droppable))
        kept = droppable[state.dropped :] + protected
        return system + [m for g in kept for m in g]

    fitted = assemble()
    if estimate_tokens(fitted, tools) <= budget:
        return fitted
    target = int(budget * LOW_WATER)
    while state.elided < stubbable and estimate_tokens(fitted, tools) > target:
        state.elided += 1
        fitted = assemble()
    system, droppable, _protected = _split(out)
    while state.dropped < len(droppable) and estimate_tokens(fitted, tools) > target:
        state.dropped += 1
        fitted = assemble()
    return fitted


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

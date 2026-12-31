# SPDX-License-Identifier: MIT
"""Summarising compaction: replace older turns with a "state so far" message.

Same pattern as Claude Code's ``/compact`` and Codex's compaction: the model
writes a short summary of the conversation, and the history becomes that
summary plus the latest exchange (from its user message on; that turn's
environment block goes with the older turns, and the next turn stores a
fresh one). The summary is put at the start of the latest user message
rather than in a message of its own, so the kept exchange opens with the
context it needs. Unlike
:func:`~xllama_remote.harness.context.fit`, which drops whole turns, facts
from the dropped turns survive in the summary.

The request goes on the plain chat path (no tools), so tool calls and their
results are rendered into one text transcript. On a 2048-token model the
transcript is cut from the oldest side to fit (at a line, or inside one
long line); what is cut is said in it.
If nothing would be left, compaction refuses instead of summarising nothing.

Turns already shorter than a summary are not summarised: there is nothing to
save, and a small model fills the gap from the prompt (lfm25-1.2b-instruct
summarised "ciao" and its reply with a "file.txt" and "command results" nobody
mentioned). They are kept word for word, and so is a history whose summary
came out no shorter; only the old environment blocks go.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.sampling import Sampling
from xllama_remote.harness import environment
from xllama_remote.harness.context import estimate_tokens, reply_reserve, truncate_text
from xllama_remote.harness.language import instruction
from xllama_remote.harness.reasoning import strip as strip_reasoning

Message = dict[str, Any]

SUMMARY_PREFIX = "Summary of the earlier conversation:\n"
SUMMARY_TOKENS = 300
TOOL_RESULT_CHARS = 400
PROMPT = (
    "Summarize the conversation above so it can be continued without it: what the user "
    "wants, facts learned (file names, contents, command results), decisions made, and "
    "what is still open. Keep names and numbers exact. At most 150 words, no preamble."
)


class CompactionError(Exception):
    """Compaction could not produce a summary; the history is left as it was."""


class NothingToGain(CompactionError):
    """The turns are best left as they are: no summary would save anything."""


@dataclass(frozen=True)
class Compacted:
    messages: list[Message]
    summary: str | None  # None: the turns are kept, only environment blocks went
    replaced: int  # messages folded into the summary


def _latest_exchange(history: list[Message]) -> int:
    """Index of the last user message (start of the exchange that is kept)."""
    starts = [i for i, m in enumerate(history) if m.get("role") == "user"]
    return starts[-1] if starts else len(history)


def transcript(messages: list[Message]) -> str:
    """Text rendering of a conversation, tool turns included (environment
    blocks left out: they are stale, and each new turn brings a fresh one)."""
    lines: list[str] = []
    for m in messages:
        if environment.is_block(m):
            continue
        role, content = m.get("role"), m.get("content")
        text = content if isinstance(content, str) else ""
        if role == "user":
            lines.append(f"User: {text}")
        elif role == "assistant":
            if text.strip():
                lines.append(f"Assistant: {strip_reasoning(text)}")
            for call in m.get("tool_calls") or []:
                fn = call.get("function", {})
                lines.append(f"Assistant called {fn.get('name')}({fn.get('arguments') or '{}'})")
        elif role == "tool":
            lines.append(f"Tool result: {truncate_text(text, TOOL_RESULT_CHARS)}")
    return "\n".join(lines)


def request(
    older: list[Message],
    *,
    n_ctx: int,
    max_tokens: int,
    language: str | None,
) -> list[Message]:
    """The summarisation request, cut from the oldest side to fit ``n_ctx``."""
    system = {"role": "system", "content": "You summarize conversations." + instruction(language)}
    rendered = transcript(older)

    def build(text: str) -> list[Message]:
        wrapped = f"<conversation>\n{text}\n</conversation>\n\n{PROMPT}"
        return [system, {"role": "user", "content": wrapped}]

    budget = n_ctx - reply_reserve(max_tokens)
    messages = build(rendered)
    while estimate_tokens(messages) > budget and rendered:
        excess = (estimate_tokens(messages) - budget) * 3 + 64
        cut = rendered[excess:]
        # Start at a line when there is one; a single long line is cut inside.
        rendered = cut[cut.find("\n") + 1 :] if "\n" in cut else cut
        messages = build("[earlier turns omitted]\n" + rendered)
    if not rendered.strip() or estimate_tokens(messages) > budget:
        raise CompactionError(
            f"no room to summarize: n_ctx {n_ctx} minus a {reply_reserve(max_tokens)}-token "
            "reply leaves too little for the conversation; try /compact trim"
        )
    return messages


def _keep_turns(history: list[Message], reason: str) -> Compacted:
    """``history`` without its environment blocks, when a summary saves nothing."""
    kept = [m for m in history if not environment.is_block(m)]
    if len(kept) == len(history):
        raise NothingToGain(reason)
    return Compacted(kept, None, 0)


def compact(
    client: XllamaClient,
    history: list[Message],
    *,
    model: str | None,
    n_ctx: int,
    max_tokens: int = SUMMARY_TOKENS,
    sampling: Sampling | None = None,
    language: str | None = None,
) -> Compacted:
    """Summarise everything before the latest exchange (system message kept),
    unless the turns themselves are no longer than a summary."""
    system = [m for m in history[:1] if m.get("role") == "system"]
    body = history[len(system) :]
    keep_from = _latest_exchange(body)
    older, recent = body[:keep_from], body[keep_from:]
    if not recent:
        raise CompactionError("no user message to keep after compacting")
    if not older:
        raise CompactionError("nothing to compact before the latest exchange")
    turns = [m for m in older if not environment.is_block(m)]
    if estimate_tokens(turns) <= SUMMARY_TOKENS:
        return _keep_turns(history, "the older turns are already shorter than a summary")
    done = client.complete(
        request(older, n_ctx=n_ctx, max_tokens=max_tokens, language=language),
        model=model,
        max_tokens=max_tokens,
        sampling=sampling,
    )
    summary = strip_reasoning(done.content or "").strip()
    if not summary:
        raise CompactionError(
            "the model returned an empty summary"
            + (" (it hit max_tokens)" if done.finish_reason == "length" else "")
        )
    first = recent[0]  # the latest user message (see _latest_exchange)
    merged = {**first, "content": f"{SUMMARY_PREFIX}{summary}\n\n{first.get('content') or ''}"}
    if estimate_tokens([merged]) >= estimate_tokens([*turns, first]):
        return _keep_turns(history, "the summary is not shorter than the turns it would replace")
    return Compacted([*system, merged, *recent[1:]], summary, len(older))


def describe(messages: list[Message]) -> str:
    """Size of a history, for the REPL."""
    return f"{len(messages)} messages, ~{estimate_tokens(messages)} tokens"

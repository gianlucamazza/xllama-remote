# SPDX-License-Identifier: MIT
"""How a turn is built: one place for the REPL, ``xlr run`` and the evals.

Keeping it in one place means ``xlr model eval`` measures exactly what users
run. Policy (standard, no heuristics):

* the tool profile chosen by the user is offered; BM25 retrieval trims it
  only when it exceeds the model's ``max_tools``, and keeps the last turn's
  set while it still covers the request, so the prompt prefix stays put. ``tool_choice`` and the
  control tools are the agent's turn protocol (``Agent.protocol``);
* ``-t none`` is plain chat;
* the reply language is the user's setting (None = the model mirrors);
* the environment block goes before each turn and is stored with it, so the
  conversation is append-only and the server's cached prefix stays valid.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from xllama_remote.harness import environment
from xllama_remote.harness.agent import chat_system
from xllama_remote.harness.context import estimate_tokens, fit, plain_messages, reply_reserve
from xllama_remote.harness.environment import Placement
from xllama_remote.harness.language import Style
from xllama_remote.harness.models import request_budget
from xllama_remote.harness.tool_retrieval import select
from xllama_remote.harness.tools import Tool

Message = dict[str, Any]


def retrieval_query(text: str, history: list[Message] | None = None) -> str:
    """What tools are retrieved by: the previous user request, then ``text``.

    The conversational-search baseline (current utterance plus the one before):
    a follow-up such as "riprova" or "now for Milan" names no task of its own."""
    for message in reversed(history or []):
        content = message.get("content")
        if (
            message.get("role") == "user"
            and isinstance(content, str)
            and not environment.is_block(message)
        ):
            return f"{content}\n{text}"
    return text


def offered_tools(
    profile: list[Tool],
    text: str,
    *,
    max_tools: int,
    history: list[Message] | None = None,
    previous: Collection[str] = (),
) -> list[Tool]:
    """The tools sent with this turn; ``previous`` names the last turn's, kept
    while they still cover the request (:func:`xllama_remote.harness.tool_retrieval.select`)."""
    return select(profile, retrieval_query(text, history), max_tools, keep=previous)


def chat_turn(
    history: list[Message],
    text: str,
    *,
    language: str | None,
    placement: Placement = environment.DEFAULT_PLACEMENT,
    style: Style | None = None,
    mirror: bool | None = None,
    model: str | None = None,
) -> tuple[list[Message], list[Message]]:
    """A plain-chat request (fresh system message, no tool turns) and the
    messages it adds to the history (the environment block, then ``text``).

    The block has no folder: plain chat cannot use it (harness/environment.py)."""
    prior = [m for m in plain_messages(history) if m["role"] != "system"]
    system = chat_system(
        language,
        placement,
        style=style,
        mirror=mirror,
        model=model,
    )
    added = [environment.message(None)] if placement == "user" else []
    added.append({"role": "user", "content": text})
    return [system, *prior, *added], added


def fit_chat(
    messages: list[Message], *, n_ctx: int, max_tokens: int, reasoning: bool
) -> tuple[list[Message], int]:
    """Plain-chat messages fitted to ``n_ctx`` and the ``max_tokens`` to send.

    ``max_tokens`` has already been through ``reply_budget``. One rule for the
    REPL, ``xlr run`` and the evals."""
    fitted = fit(messages, n_ctx=n_ctx, reserve=reply_reserve(max_tokens))
    budget = request_budget(
        max_tokens, reasoning=reasoning, n_ctx=n_ctx, prompt_tokens=estimate_tokens(fitted)
    )
    return fitted, budget

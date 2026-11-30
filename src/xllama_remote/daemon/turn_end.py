# SPDX-License-Identifier: MIT
"""The ``done`` event that ends a turn, in one place: the service writes it
(``Service._run``) and ``RemoteRuntime`` reads it back into the result a turn
in this process returns. The web client (``static/app.js``) reads the same
fields. The service adds ``context``, ``context_reported``, ``full`` and
``session_model`` to either kind."""

from __future__ import annotations

from typing import Any

from xllama_remote.harness.agent_types import STOPS, AgentResult, Message, StepTrace, Stopped
from xllama_remote.harness.runtime import ChatReply

Event = dict[str, Any]


def agent_done(result: AgentResult, model: str | None) -> Event:
    """An agent turn's end; ``model`` stands in when the reply named none."""
    return {
        "type": "done",
        "final": result.final,
        "stopped": result.stopped,
        "steps": result.steps,
        "model": result.model or model,
        "usage": result.usage,
        "last_usage": result.last_usage,
        "finish_reason": result.finish_reason,
        "trace": [step.as_dict() for step in result.trace],
    }


def chat_done(reply: ChatReply) -> Event:
    """A plain-chat turn's end."""
    return {
        "type": "done",
        "final": reply.text,
        "stopped": "truncated" if reply.finish_reason == "length" else "done",
        "finish_reason": reply.finish_reason,
        "model": reply.model,
        "usage": reply.usage,
        "budget": reply.budget,
    }


def agent_result(end: Event, *, model: str | None, history: list[Message]) -> AgentResult:
    """:func:`agent_done` read back. ``model`` stands in for a missing one;
    the new messages are not sent (the caller reloads the saved history)."""
    raw_stop = end.get("stopped")
    stopped: Stopped = raw_stop if raw_stop in STOPS else "error"
    return AgentResult(
        str(end.get("final") or ""),
        int(end.get("steps") or 0),
        stopped,
        history,
        [],
        dict(end.get("usage") or {}),
        end.get("model") or model,
        dict(end.get("last_usage") or {}),
        finish if isinstance(finish := end.get("finish_reason"), str) else None,
        [step for raw in end.get("trace") or [] if (step := StepTrace.from_dict(raw))],
    )


def chat_reply(end: Event, *, model: str | None, budget: int) -> ChatReply:
    """:func:`chat_done` read back; ``model`` and ``budget`` stand in for missing ones."""
    return ChatReply(
        str(end.get("final") or ""),
        end.get("model") or model,
        dict(end.get("usage") or {}),
        end.get("finish_reason"),
        int(end.get("budget") or budget),
    )

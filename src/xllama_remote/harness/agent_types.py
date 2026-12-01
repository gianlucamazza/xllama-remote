# SPDX-License-Identifier: MIT
"""What an agent turn reports, without the loop that runs it: how it stopped,
its events, its per-request trace, its result and the limits a caller may
set. The daemon's wire format (``daemon/turn_end.py``) and the CLI's result
printing need only these."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeGuard

Message = dict[str, Any]

# "truncated": the last reply hit max_tokens before a call or a complete answer.
# "asked": the task ended on ask_user; its question is the final text.
# "invalid_reply": text where the protocol required a call (never an answer).
Stopped = Literal["done", "truncated", "asked", "invalid_reply", "max_steps", "doom_loop", "error"]

STOPS: tuple[Stopped, ...] = (
    "done",
    "truncated",
    "asked",
    "invalid_reply",
    "max_steps",
    "doom_loop",
    "error",
)

# The run ended on the model's own reply: its requests completed and the
# history holds what the server counted, so the context left can be noted.
REPLIED: tuple[Stopped, ...] = ("done", "truncated", "asked", "invalid_reply")

# A turn that gave the user what it was for: an answer, or a question to answer.
SUCCEEDED: tuple[Stopped, ...] = ("done", "asked")

# "queue": a daemon turn waiting for the console (``data["ahead"]``: the
# requests before it; 0 once admitted). Only the daemon's client sees it.
EventKind = Literal[
    "tool_call", "tool_result", "denied", "retry", "warning", "info", "reasoning", "final", "queue"
]
EVENT_KINDS: tuple[EventKind, ...] = (
    "tool_call",
    "tool_result",
    "denied",
    "retry",
    "warning",
    "info",
    "reasoning",
    "final",
    "queue",
)


def event_kind(raw: object) -> EventKind | None:
    """``raw`` as an event kind (an event read back from the daemon), or None."""
    return next((kind for kind in EVENT_KINDS if kind == raw), None)


@dataclass(frozen=True)
class AgentEvent:
    kind: EventKind
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepTrace:
    """One request of a run as the backend answered it.

    ``usage`` is that request's own usage (``AgentResult.usage`` sums them);
    ``empty`` means the reply carried neither text nor a tool call once inline
    reasoning (``<think>…</think>``) is set aside, the same rule on the chat
    path; ``finish_reason`` then explains it (``length``: the budget ran out;
    ``stop``: the model ended the turn with nothing).
    """

    step: int
    finish_reason: str | None
    usage: dict[str, int]
    tool_calls: int
    empty: bool
    # The prompt size the reply budget was computed from: the server's count
    # of the previous request plus an estimate of what was added, or the
    # estimate alone (Agent._prompt_tokens). Compare with usage.prompt_tokens.
    counted: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "finish_reason": self.finish_reason,
            "usage": dict(self.usage),
            "tool_calls": self.tool_calls,
            "empty": self.empty,
            "counted": self.counted,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> StepTrace | None:
        """Read one entry of a serialized trace (the daemon's); None if malformed."""
        if not isinstance(raw, dict):
            return None
        step, calls, usage = raw.get("step"), raw.get("tool_calls"), raw.get("usage")
        finish = raw.get("finish_reason")
        if not (_count(step) and _count(calls) and isinstance(usage, dict)):
            return None
        counted = raw.get("counted")
        return cls(
            step,
            finish if isinstance(finish, str) else None,
            {k: v for k, v in usage.items() if isinstance(k, str) and _count(v)},
            calls,
            raw.get("empty") is True,
            counted if _count(counted) else None,
        )


def _count(value: Any) -> TypeGuard[int]:
    """A JSON whole number (``bool`` is an ``int`` subclass in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class AgentResult:
    final: str
    steps: int
    stopped: Stopped
    messages: list[Message]
    new_messages: list[Message] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)  # summed over the run's requests
    model: str | None = None
    # The last request's usage alone: its prompt is the conversation as sent,
    # so prompt + completion is the context the run leaves behind.
    last_usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None  # the last request's (stop, length, tool_calls)
    trace: list[StepTrace] = field(default_factory=list)  # one entry per completed request


DEFAULT_MAX_STEPS = 8  # tool rounds per turn when nothing sets them

MAX_STEPS_LIMIT = 50  # the most steps one turn may ask for (xlr run --max-steps)


@dataclass(frozen=True)
class TurnLimits:
    """One turn's own limits over the session's (#69): ``xlr run``'s
    ``--max-steps``, ``--max-tokens`` and ``--temperature``. None keeps the
    session's value; nothing here is saved with the session. None of them
    changes the system message, the offered tools or tool_choice, so a
    warm-up built without them stays valid. A larger ``max_tokens`` reserves
    more of the context: when the history is full, the turn's stable cut
    (``harness/context.FitState``) may grow, and later turns keep it."""

    max_steps: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> TurnLimits:
        """From a request body; ValueError says which field is wrong."""

        def whole(name: str, low: int, high: int | None) -> int | None:
            value = raw.get(name)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
            if value < low or (high is not None and value > high):
                bound = f"{low}–{high}" if high is not None else f"at least {low}"
                raise ValueError(f"{name} must be {bound}, not {value}.")
            return value

        temperature = raw.get("temperature")
        if temperature is not None:
            ok = not isinstance(temperature, bool) and isinstance(temperature, int | float)
            if not ok or not 0 <= temperature <= 2:
                raise ValueError(f"temperature must be a number 0–2, not {temperature!r}.")
        return cls(
            max_steps=whole("max_steps", 1, MAX_STEPS_LIMIT),
            max_tokens=whole("max_tokens", 1, None),
            temperature=float(temperature) if temperature is not None else None,
        )

    def fields(self) -> dict[str, int | float]:
        """The limits that are set, by request name."""
        values = {
            "max_steps": self.max_steps,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        return {k: v for k, v in values.items() if v is not None}

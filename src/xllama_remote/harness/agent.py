# SPDX-License-Identifier: MIT
"""Client-side agent loop for xllama tool proposals.

xllama proposes tool calls (grammar-constrained, ADR 0004/0005) but never
executes them. This loop does, on the PC: model turn → validate → permission
check → hooks → run → ``tool`` message → next turn, until the model answers
or a guard stops it.

How a task ends is the turn protocol (ADR 0003, ``protocol``): under
``"auto"`` any reply without a call is the answer; under ``"required"`` and
``"after-call"`` the server must reply with a call (``tool_choice:
"required"``, from the first step or once the task has acted), and the task
ends through the control tools ``finish``/``ask_user`` (harness/tools/control.py).

Guards for small models: a step cap, a doom-loop detector (the same call
three times), a repair budget for malformed calls, and context recovery on
``context_length_exceeded`` (fewer tools for ``param=tools``, a tighter
budget for ``param=messages``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TypeGuard

from xllama_remote.api.client import ProgressCallback, XllamaClient
from xllama_remote.api.errors import ApiError, ContextLengthError
from xllama_remote.api.sampling import Sampling
from xllama_remote.api.wire import Completion, StreamEvent, ToolCall
from xllama_remote.harness import environment
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.context import (
    FitState,
    estimate_tokens,
    fit,
    plain_messages,
    reply_reserve,
    truncate_text,
)
from xllama_remote.harness.environment import DEFAULT_PLACEMENT, Placement
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.hooks import run as run_hooks
from xllama_remote.harness.language import Style, instruction
from xllama_remote.harness.models import (
    ModelProfile,
    empty_reply_note,
    reply_budget,
    request_budget,
)
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.tools import Tool, ToolContext, ToolError, control
from xllama_remote.harness.web import Web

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
# "auto": no control tools, a text reply is the answer (backends that ignore
# "required"); "required": every step sends it; "after-call": "auto" until the
# task makes a call, so a direct answer stays a text reply (ADR 0003, point 7).
Protocol = Literal["auto", "required", "after-call"]
PROTOCOLS: tuple[Protocol, ...] = ("auto", "required", "after-call")
DEFAULT_PROTOCOL: Protocol = "auto"
EventKind = Literal[
    "tool_call", "tool_result", "denied", "retry", "warning", "info", "reasoning", "final"
]

# Measured on the console (lfm25-1.2b-instruct, Italian prompts, 2026-11-25):
# this wording called list_dir in 6/8 cases; adding the absolute cwd or "you
# can use the tools to look at files" dropped that to 0–4/8. The cwd is given
# to the model through tool results (list_dir prints it) instead.
SYSTEM_PROMPT = (
    "You are xlr, a helpful assistant. Use tools only when the request needs files or "
    "commands; otherwise just answer. Never claim you looked at files unless a tool "
    "returned them."
)
CHAT_PROMPT = (
    "You are xlr, a helpful assistant. No tools are available in this chat: you cannot "
    "read files, list folders, browse the web or run commands. If asked to, say that tools "
    "are off here and never invent their output."
)


def chat_system(
    language: str | None,
    cwd: Path | None = None,
    placement: Placement = "user",
    *,
    style: Style | None = None,
    mirror: bool | None = None,
) -> Message:
    """System message for the plain chat path (no tools offered)."""
    text = CHAT_PROMPT
    if placement == "system":
        text += "\n\n" + environment.block(cwd)
    return {"role": "system", "content": text + instruction(language, style, mirror=mirror)}


DEFAULT_N_CTX = 2048
DOOM_REPEATS = 3  # identical consecutive calls
MAX_REPAIRS = 2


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


def empty_answer_note(done: Completion) -> str:
    """Why a turn ended with no text, with what the server reported about it."""
    details = [f"finish_reason {done.finish_reason or 'none'}"]
    if (tokens := done.usage.get("completion_tokens")) is not None:
        details.append(f"{tokens} completion token{'' if tokens == 1 else 's'}")
    if reasoning := done.usage.get("reasoning_tokens"):
        details.append(f"{reasoning} of them reasoning")
    return f"no answer: the model returned an empty reply ({', '.join(details)})"


def is_blank(content: str | None) -> bool:
    """No answer text once inline reasoning is set aside (``StepTrace.empty``)."""
    return not strip_reasoning(content or "").strip()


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


def _stream_rejected(error: ApiError) -> bool:
    if error.status_code not in (400, 422):
        return False
    message = str(error).casefold()
    if error.param in {"stream", "stream_options"}:
        return error.code in {
            "unsupported_parameter",
            "unsupported_value",
            "not_supported",
            "unknown_parameter",
        } or any(word in message for word in ("not supported", "unsupported", "unknown parameter"))
    return any(
        phrase in message
        for phrase in (
            "streaming is not supported",
            "streaming not supported",
            "stream_options is not supported",
            "tools are not supported with streaming",
        )
    )


def without_controls(messages: list[Message]) -> list[Message]:
    """``messages`` without control calls and their tool replies.

    An assistant message left with neither calls nor text goes too; one left
    with text keeps it, without the ``tool_calls`` key."""
    dropped: set[str] = set()
    out: list[Message] = []
    for message in messages:
        calls = message.get("tool_calls")
        if message.get("role") == "assistant" and calls:
            kept = [c for c in calls if c.get("function", {}).get("name") not in control.NAMES]
            dropped |= {str(c.get("id")) for c in calls if c not in kept}
            if len(kept) != len(calls):
                message = {k: v for k, v in message.items() if k != "tool_calls"}
                if kept:
                    message["tool_calls"] = kept
                elif not message.get("content"):
                    continue
        elif message.get("role") == "tool" and str(message.get("tool_call_id")) in dropped:
            continue
        out.append(message)
    return out


DEFAULT_MAX_STEPS = 8  # tool rounds per turn when nothing sets them
MAX_STEPS_LIMIT = 50  # the most steps one turn may ask for (xlr run --max-steps)


@dataclass(frozen=True)
class TurnLimits:
    """One turn's own limits over the session's (#69): ``xlr run``'s
    ``--max-steps``, ``--max-tokens`` and ``--temperature``. None keeps the
    session's value; nothing here is saved with the session. None of them
    changes the prompt prefix (system, offered tools, tool_choice), so a
    warm-up built without them stays valid; a field that did would have to
    reach the warm-up too."""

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


@dataclass
class _Run:
    """What one :meth:`Agent.run` carries from step to step."""

    messages: list[Message]
    tools: list[Tool]  # the profile's tools still offered (context recovery drops some)
    controls: list[Tool]
    n_ctx: int
    model: str | None
    added: list[Message] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    last_usage: dict[str, int] = field(default_factory=dict)
    finish: str | None = None
    trace: list[StepTrace] = field(default_factory=list)
    acted: bool = False  # the task has made a call other than a control call
    last_key: tuple[str, str] | None = None
    repeats: int = 0
    repairs: int = 0
    ctx_retries: int = 0

    def push(self, message: Message) -> None:
        self.messages.append(message)
        self.added.append(message)

    def result(self, final: str, step: int, stopped: Stopped) -> AgentResult:
        # A control call that did not end the run (malformed, or beside
        # others) is sent back within it, but never saved (point 4).
        saved = without_controls(self.added) if self.controls else self.added
        full = [*self.messages[: len(self.messages) - len(self.added)], *saved]
        return AgentResult(
            final,
            step,
            stopped,
            full,
            saved,
            self.usage,
            self.model,
            self.last_usage,
            self.finish,
            self.trace,
        )


class Agent:
    def __init__(
        self,
        client: XllamaClient,
        *,
        tools: list[Tool],
        permissions: Permissions,
        model: str | None = None,
        hooks: list[HookSpec] | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        sampling: Sampling | None = None,
        max_tokens: int = 512,
        n_ctx: int | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        system_prompt: str | None = None,
        profile: ModelProfile | None = None,
        environment: Placement | None = None,
        language_style: Style | None = None,
        language_mirror: bool | None = None,
        web: Web | None = None,
        seed: int | None = None,
        protocol: Protocol | None = None,
        fit_state: FitState | None = None,
        stable_fit: bool = True,
    ) -> None:
        # A stable context cut (harness/context.py), kept across this run's
        # requests, or across turns when the runtime passes its own;
        # ``stable_fit=False`` fits each request on its own (the old ladder).
        self.fit_state = fit_state if fit_state is not None or not stable_fit else FitState()
        # Only where the server enforces "required" for this model (point 3).
        enforced = profile is None or profile.tool_choice_required
        self.protocol: Protocol = (protocol or DEFAULT_PROTOCOL) if enforced else "auto"
        self.web = web
        self.seed = seed  # evals: one per trial; None = the backend's default
        self.language_style = language_style
        self.language_mirror = language_mirror
        self.profile = profile
        self.environment = environment or DEFAULT_PLACEMENT
        self.system_prompt = (
            system_prompt or (profile.system_prompt if profile else None) or SYSTEM_PROMPT
        )
        self.client = client
        self.tools = list(tools)
        self.permissions = permissions
        self.model = model
        self.hooks = hooks or []
        self.max_steps = max_steps
        # Unset fields are the backend's default; profiles carry model-card values.
        self.sampling = (
            sampling if sampling is not None else (profile.sampling if profile else Sampling())
        )
        self.max_tokens = reply_budget(max_tokens, profile)
        self.reasoning = bool(profile and profile.reasoning)
        self.last_budget = self.max_tokens  # max_tokens of the latest request
        self.last_counted: int | None = None  # the prompt size that budget came from
        self.last_sent: tuple[list[Message], list[dict[str, Any]]] = ([], [])
        self._previous: tuple[list[Message], list[dict[str, Any]], int] | None = None
        self.n_ctx = n_ctx or (profile.n_ctx if profile else DEFAULT_N_CTX)
        self.on_event = on_event or (lambda _e: None)
        self.on_progress: ProgressCallback | None = None
        self.on_delta: Callable[[StreamEvent], None] | None = None
        self.on_stream_rejected: Callable[[], None] | None = None
        # Checked between steps, before each tool call and on every streamed
        # line; set by a caller that may stop the turn from another thread.
        self.cancel: CancelToken | None = None
        self.check_workspace: Callable[[], None] | None = None

    def system_message(self, language: str | None, env: str) -> Message:
        text = self.system_prompt
        if self.environment == "system":
            text += "\n\n" + env
        line = instruction(language, self.language_style, mirror=self.language_mirror)
        return {"role": "system", "content": text + line}

    def _opening(
        self, history: list[Message] | None, language: str | None
    ) -> tuple[list[Message], list[Message]]:
        """What a run sends before its task: the system message and the saved
        history, then the environment block's user message when the block is
        placed there (else ``[]``: in the system message it is already in).
        Shared by :meth:`run` and :meth:`warm`, so both send the same bytes."""
        # The system message is rebuilt each run (cwd, language and tools may
        # change) and never persisted: one saved mid-history by an older
        # version, or after plain-chat turns, would sit between user turns.
        base = [m for m in history or [] if m.get("role") != "system"]
        # One block per task, stored with it (see harness/environment.py).
        env = environment.block(self.permissions.cwd)
        block = [{"role": "user", "content": env}] if self.environment == "user" else []
        return [self.system_message(language, env), *base], block

    def _controls(self, tools: list[Tool]) -> list[Tool]:
        """Offered beside the profile's tools, outside retrieval, never dropped
        by the context recovery; none on the plain path."""
        return list(control.TOOLS) if self.protocol != "auto" and tools else []

    def _choice(self, controls: list[Tool], acted: bool) -> str:
        required = bool(controls) and (self.protocol == "required" or acted)
        return "required" if required else "auto"

    def warm(self, history: list[Message] | None = None, *, language: str | None = None) -> None:
        """Send the opening of the next :meth:`run` (its first request without
        the task) for the server to evaluate ahead of time: the same messages,
        tool schemas and ``tool_choice``, fitted the same way. Nothing is
        recorded: no usage, trace or prompt count for the budget."""
        messages, block = self._opening(history, language)
        messages += block
        tools = list(self.tools)
        controls = self._controls(tools)
        offered = [*tools, *controls]
        schemas = [t.schema() for t in offered]
        self.client.warm(
            self._fitted(messages, offered, self.n_ctx),
            model=self.model,
            sampling=self.sampling,
            seed=self.seed,
            tools=schemas or None,
            tool_choice=self._choice(controls, False) if schemas else None,
        )

    def _emit(self, kind: EventKind, message: str, **data: Any) -> None:
        self.on_event(AgentEvent(kind, message, data))

    def _turn(
        self,
        messages: list[Message],
        tools: list[Tool],
        n_ctx: int,
        tool_choice: str = "auto",
    ) -> Completion:
        schemas = [t.schema() for t in tools]
        fitted = self._fitted(messages, tools, n_ctx)
        self.last_counted, exact = self._prompt_tokens(fitted, schemas)
        self.last_sent = (fitted, schemas)
        self.last_budget = request_budget(
            self.max_tokens,
            reasoning=self.reasoning,
            n_ctx=n_ctx,
            prompt_tokens=self.last_counted,
            exact=exact,
            tools_tokens=estimate_tokens([], schemas) if schemas else 0,
        )
        options: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.last_budget,
            "sampling": self.sampling,
            "seed": self.seed,
            "tools": schemas or None,
            "tool_choice": tool_choice if schemas else None,
        }
        if self.on_delta is not None:
            try:
                return self.client.stream_completion(
                    fitted,
                    on_progress=self.on_progress,
                    on_delta=self.on_delta,
                    check=self.cancel.check if self.cancel is not None else None,
                    **options,
                )
            except ApiError as exc:
                if not _stream_rejected(exc):
                    raise
                self.on_delta = None
                if self.on_stream_rejected:
                    self.on_stream_rejected()
                self._emit("info", "Backend rejected agent streaming. Switching to full replies.")
        check = self.cancel.check if self.cancel is not None else None
        return self.client.complete(fitted, on_progress=self.on_progress, check=check, **options)

    def _prompt_tokens(
        self, fitted: list[Message], schemas: list[dict[str, Any]]
    ) -> tuple[int, bool]:
        """The prompt size to budget the reply with, and whether it is exact
        (grounded in the server's count) or an estimate.

        Within a run, when this request starts with exactly the previous
        request's messages and offers the same tools, the server's own count of
        that request plus an estimate of what was added since (the reply and
        the tool results): ``estimate_tokens`` alone runs ~1.25x high on the
        console's models (ADR 0003, Evidence). Otherwise (first request, after
        ``fit`` dropped or stubbed messages, a changed tool set) the estimate."""
        prev = self._previous
        if prev is not None:
            sent, sent_schemas, counted = prev
            if schemas == sent_schemas and fitted[: len(sent)] == sent:
                return counted + estimate_tokens(fitted[len(sent) :]), True
        return estimate_tokens(fitted, schemas or None), False

    def limit(self, limits: TurnLimits) -> None:
        """Apply one turn's limits, the same way the constructor applies the
        session's: the reply budget through ``reply_budget``, the temperature
        as an explicit override of the profile (``with_overrides``)."""
        if limits.max_steps is not None:
            self.max_steps = limits.max_steps
        if limits.max_tokens is not None:
            self.max_tokens = self.last_budget = reply_budget(limits.max_tokens, self.profile)
        if limits.temperature is not None:
            if self.profile is not None:
                self.profile = self.profile.with_overrides(temperature=limits.temperature)
                self.sampling = self.profile.sampling
            else:
                self.sampling = replace(self.sampling, temperature=limits.temperature)

    def run(
        self, task: str, history: list[Message] | None = None, *, language: str | None = None
    ) -> AgentResult:
        """Run one task. ``history`` is not modified; ``result.messages`` is the
        full transcript and ``result.new_messages`` what this run added (to
        persist), so a failure mid-run leaves the caller's history intact."""
        messages, block = self._opening(history, language)
        base = messages[1:]
        tools = list(self.tools)
        run = _Run(messages, tools, self._controls(tools), self.n_ctx, self.model)
        # (messages, schemas, server prompt_tokens) of the last request; per run only.
        self._previous = None

        if self.web is not None:
            self.web.begin(task, base)
        for message in block:
            run.push(message)
        run.push({"role": "user", "content": task})
        controls = run.controls
        step = 0
        while step < self.max_steps:
            step += 1
            if self.cancel is not None:
                self.cancel.check()
            choice = self._choice(controls, run.acted)
            required = choice == "required"
            try:
                done = self._turn(messages, [*run.tools, *controls], run.n_ctx, tool_choice=choice)
            except ContextLengthError as exc:
                if not self._retry_context(run, exc):
                    raise
                step -= 1
                continue

            self._record(run, done, step)
            message, done = self._reply(done)
            ending = self._control_end(done.tool_calls) if controls else None
            if ending is not None:
                kind, text = ending
                # Stored as plain text, never as the control call (point 4).
                run.push({"role": "assistant", "content": text})
                self._emit("final", text)
                return run.result(text, step, "done" if kind == control.FINISH else "asked")
            if not done.tool_calls and done.finish_reason != "length" and required:
                # The server's parser let text through where a call was due. It
                # is shown labelled and never saved: it is not an answer.
                text = strip_reasoning(done.content or "").strip()
                self._emit(
                    "warning",
                    f"invalid reply: text where a tool call was required: {text or '(empty)'}",
                )
                self._emit("final", "")
                return run.result("", step, "invalid_reply")
            run.push(message)
            if not done.tool_calls:
                final = strip_reasoning(done.content or "")
                message["content"] = message.get("content") or ""  # never a null text turn
                if done.finish_reason == "length":
                    # Cut off before a call or a complete answer: not an answer.
                    self._emit(
                        "warning",
                        f"the reply was cut off at max_tokens ({self.last_budget})"
                        if final
                        else empty_reply_note(self.last_budget, reasoning=self.reasoning),
                    )
                    self._emit("final", final)
                    return run.result(final, step, "truncated")
                if is_blank(final):
                    # Neither text nor a call: the turn ends, but never in silence.
                    self._emit("warning", empty_answer_note(done))
                self._emit("final", final)
                return run.result(final, step, "done")

            stopped = self._run_calls(run, done.tool_calls, step)
            if stopped is not None:
                return stopped

        msg = f"stopped after {self.max_steps} steps without a final answer"
        self._emit("warning", msg)
        return run.result(msg, step, "max_steps")

    def _retry_context(self, run: _Run, exc: ContextLengthError) -> bool:
        """Make the next request smaller after ``context_length_exceeded``:
        fewer tools for ``param=tools``, else a tighter history budget. False
        when nothing is left to try (the caller re-raises ``exc``)."""
        run.ctx_retries += 1
        if exc.param == "tools" and len(run.tools) > 1 and run.ctx_retries <= 3:
            dropped = run.tools.pop()
            self._emit("retry", f"context full: offering fewer tools (dropped {dropped.name})")
            return True
        offered = [*run.tools, *run.controls]
        now = self._fitted(run.messages, offered, run.n_ctx, probe=True)
        smaller = int(run.n_ctx * 0.7)
        if self.fit_state is not None:
            # A stable cut already sits below 70% of n_ctx: shrink what was
            # actually sent instead, or the retry would cut nothing.
            sent = estimate_tokens(now, [t.schema() for t in offered] or None)
            smaller = min(smaller, reply_reserve(self.max_tokens) + int(sent * 0.7))
        # Retry only if a tighter budget actually drops something;
        # the current exchange is protected and cannot shrink.
        if run.ctx_retries > 3 or self._fitted(run.messages, offered, smaller, probe=True) == now:
            return False
        run.n_ctx = smaller
        self._emit("retry", f"context full: compacting history to ~{run.n_ctx} tokens")
        return True

    def _record(self, run: _Run, done: Completion, step: int) -> None:
        """Account one completed request: model, usage, the server's prompt
        count for the next budget, and its trace entry."""
        run.model = done.model or run.model
        for name, value in done.usage.items():
            run.usage[name] = run.usage.get(name, 0) + value
        run.last_usage = dict(done.usage)
        run.finish = done.finish_reason
        # Only a count that is the whole prompt can calibrate. In OpenAI's usage
        # cached_tokens is part of prompt_tokens, so a server that reports it
        # counts the whole prompt (xllama #595, llama.cpp, vLLM); one that
        # does not may report only what it evaluated (Ollama with its cache).
        reported = done.usage.get("prompt_tokens")
        whole = "cached_tokens" in done.usage
        self._previous = (*self.last_sent, reported) if reported and whole else None
        run.trace.append(
            StepTrace(
                step,
                done.finish_reason,
                dict(done.usage),
                len(done.tool_calls),
                empty=not done.tool_calls and is_blank(done.content),
                counted=self.last_counted,
            )
        )

    def _reply(self, done: Completion) -> tuple[Message, Completion]:
        """The assistant message to keep for a reply, and the reply itself
        without its calls when it was cut off at max_tokens."""
        message = done.as_message()
        if isinstance(message.get("content"), str) and not done.reasoning:
            # Fallback for servers that do not separate reasoning yet.
            message["content"] = strip_reasoning(message["content"]) or None
        if done.reasoning and self.on_delta is None:
            self._emit("reasoning", done.reasoning)
        if done.reasoning and self.profile and self.profile.keep_reasoning:
            # Some providers (DeepSeek with tools) require it back in history.
            message["reasoning_content"] = done.reasoning
        if done.finish_reason == "length" and done.tool_calls:
            # Calls in a reply cut off at max_tokens may be partial: none runs.
            message.pop("tool_calls", None)
            message["content"] = message.get("content") or ""
            done = replace(done, tool_calls=[])
        return message, done

    def _run_calls(self, run: _Run, calls: list[ToolCall], step: int) -> AgentResult | None:
        """Answer every call of one reply with a ``tool`` message, in order.
        The run's result when a guard stops it (a doom loop, too many repairs),
        else None for the next step."""
        malformed = False
        for i, call in enumerate(calls):
            is_control = bool(run.controls) and call.name in control.NAMES
            if not is_control:  # a bad control call is a malformed one (MAX_REPAIRS)
                key = (call.name, call.arguments)
                run.repeats = run.repeats + 1 if key == run.last_key else 1
                run.last_key = key
            if not is_control and run.repeats >= DOOM_REPEATS:
                # Answer every pending call so the transcript stays valid.
                for pending in calls[i:]:
                    run.push(
                        {
                            "role": "tool",
                            "tool_call_id": pending.id,
                            "content": "skipped: repeated identical call",
                        }
                    )
                msg = f"stopped: the model repeated {call.name} with the same arguments"
                self._emit("warning", msg)
                return run.result(msg, step, "doom_loop")
            if self.cancel is not None:
                self.cancel.check()  # nothing of the turn is kept, so stop before acting
            if is_control:
                # Beside other calls, or with bad arguments: a malformed call.
                content, ok = self._control_error(call, len(calls)), False
            else:
                run.acted = True
                content, ok = self._execute(call, run.tools)
            malformed = malformed or not ok
            run.push({"role": "tool", "tool_call_id": call.id, "content": content})
        if malformed:
            run.repairs += 1
            if run.repairs > MAX_REPAIRS:
                msg = "stopped: the model kept producing invalid tool calls"
                self._emit("warning", msg)
                return run.result(msg, step, "error")
        return None

    @staticmethod
    def _control_end(calls: list[ToolCall]) -> tuple[control.Control, str] | None:
        """``(kind, text)`` when the reply is one well-formed control call."""
        if len(calls) != 1 or calls[0].name not in control.NAMES:
            return None
        call = calls[0]
        kind: control.Control = "finish" if call.name == control.FINISH else "ask_user"
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return None
        value = args.get(control.ARGUMENT[kind]) if isinstance(args, dict) else None
        if not isinstance(value, str) or not value.strip() or len(args) != 1:
            return None
        return kind, value.strip()

    @staticmethod
    def _control_error(call: ToolCall, calls: int) -> str:
        """The tool error for a control call that cannot end the task."""
        if calls > 1:
            return f"error: {call.name} must be the only call in its reply"
        argument = control.ARGUMENT[call.name]
        return f"error: {call.name} needs one non-empty {argument!r} string argument"

    def _fitted(
        self, messages: list[Message], tools: list[Tool], n_ctx: int, *, probe: bool = False
    ) -> list[Message]:
        """``probe``: a what-if fit that must not extend a stable cut."""
        schemas = [t.schema() for t in tools]
        if not schemas:  # plain path: the server rejects tool turns there
            messages = plain_messages(messages)
        state = self.fit_state
        if state is not None and probe:
            state = replace(state)
        return fit(
            messages,
            n_ctx=n_ctx,
            reserve=reply_reserve(self.max_tokens),
            tools=schemas or None,
            state=state,
        )

    def _execute(self, call: ToolCall, offered: list[Tool]) -> tuple[str, bool]:
        """Run one call; returns (tool message content, call was well-formed).

        Only tools offered in this request may run, even if the model names
        one that was dropped to save context."""
        table = {t.name: t for t in offered}
        tool = table.get(call.name)
        if tool is None:
            names = ", ".join(table) or "none"
            self._emit("warning", f"unknown tool {call.name!r}")
            return f"error: unknown tool {call.name!r}. Available: {names}", False
        try:
            args = tool.validate(json.loads(call.arguments or "{}"))
        except json.JSONDecodeError:
            return "error: arguments are not valid JSON", False
        except ToolError as exc:
            return f"error: {exc}", False

        self._emit(
            "tool_call",
            f"{tool.name} {json.dumps(args, ensure_ascii=False)}",
            tool=tool.name,
            args=args,
        )
        if self.check_workspace is not None:
            self.check_workspace()
        summary = tool.summarize(args) if tool.summarize else ""
        urls = self.web.urls if self.web is not None else None
        decision = self.permissions.check(tool.qualified, tool.risk, args, summary, urls=urls)
        if not decision.allowed:
            self._emit("denied", f"{tool.name}: {decision.reason}", tool=tool.name)
            return f"denied: {decision.reason}", True
        if self.cancel is not None:
            # An approval can take minutes; a turn cancelled meanwhile must not
            # act (nothing of it is saved, so nothing of it may happen).
            self.cancel.check()

        if self.check_workspace is not None:
            self.check_workspace()  # approval may have waited for the controller
        payload = {"tool": tool.name, "arguments": args, "cwd": str(self.permissions.cwd)}
        pre = run_hooks(
            "pre_tool", payload, self.hooks, cwd=self.permissions.cwd, cancel=self.cancel
        )
        for warning in pre.warnings:
            self._emit("warning", warning)
        if pre.block:
            self._emit("denied", f"{tool.name}: {pre.message}", tool=tool.name)
            return f"denied by hook: {pre.message}", True

        if self.check_workspace is not None and self.hooks:
            self.check_workspace()  # a pre-tool hook may also take time
        try:
            ctx = ToolContext(
                Path(self.permissions.cwd), self.permissions, self.web, cancel=self.cancel
            )
            result = tool.run(args, ctx)
        except TurnCancelled:
            raise  # the command was stopped for the cancel: the turn ends, as before a call
        except ToolError as exc:
            result = f"error: {exc}"
        except Exception as exc:  # a tool bug must not kill the session
            result = f"error: {exc.__class__.__name__}: {exc}"
        result = truncate_text(result)
        if self.web is not None and tool.risk == "web" and tool.server is None:
            # Search results and pages may be followed; other tools echo the
            # model's own arguments, so their text never vouches for a URL.
            self.web.urls.note(result, "tool")
        post = run_hooks(
            "post_tool",
            {**payload, "result": result},
            self.hooks,
            cwd=self.permissions.cwd,
            cancel=self.cancel,
        )
        for warning in post.warnings:
            self._emit("warning", warning)
        self._emit("tool_result", result, tool=tool.name)
        return result, True

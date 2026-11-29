# SPDX-License-Identifier: MIT
"""Client-side agent loop for xllama tool proposals.

xllama proposes tool calls (grammar-constrained, ADR 0004/0005) but never
executes them. This loop does, on the PC: model turn → validate → permission
check → hooks → run → ``tool`` message → next turn, until the model answers
in text or a guard stops it.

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
from xllama_remote.harness.cancel import CancelToken
from xllama_remote.harness.context import (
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
from xllama_remote.harness.tools import Tool, ToolContext, ToolError
from xllama_remote.harness.web import Web

Message = dict[str, Any]
# "truncated": the last reply hit max_tokens before a call or a complete answer.
Stopped = Literal["done", "truncated", "max_steps", "doom_loop", "error"]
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


class Agent:
    def __init__(
        self,
        client: XllamaClient,
        *,
        tools: list[Tool],
        permissions: Permissions,
        model: str | None = None,
        hooks: list[HookSpec] | None = None,
        max_steps: int = 8,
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
    ) -> None:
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

    def run(
        self, task: str, history: list[Message] | None = None, *, language: str | None = None
    ) -> AgentResult:
        """Run one task. ``history`` is not modified; ``result.messages`` is the
        full transcript and ``result.new_messages`` what this run added (to
        persist), so a failure mid-run leaves the caller's history intact."""
        # The system message is rebuilt each run (cwd, language and tools may
        # change) and never persisted: one saved mid-history by an older
        # version, or after plain-chat turns, would sit between user turns.
        base = [m for m in history or [] if m.get("role") != "system"]
        added: list[Message] = []
        # One block per task, stored with it (see harness/environment.py).
        env = environment.block(self.permissions.cwd)
        messages = [self.system_message(language, env), *base]

        def push(message: Message) -> None:
            messages.append(message)
            added.append(message)

        usage: dict[str, int] = {}
        model = self.model
        # (messages, schemas, server prompt_tokens) of the last request; per run only.
        self._previous = None

        last_usage: dict[str, int] = {}
        finish: str | None = None
        trace: list[StepTrace] = []

        def result(final: str, step: int, stopped: Stopped) -> AgentResult:
            return AgentResult(
                final, step, stopped, messages, added, usage, model, last_usage, finish, trace
            )

        if self.web is not None:
            self.web.begin(task, base)
        if self.environment == "user":
            push({"role": "user", "content": env})
        push({"role": "user", "content": task})
        tools = list(self.tools)
        n_ctx = self.n_ctx
        last_key: tuple[str, str] | None = None
        repeats = 0
        repairs = 0
        ctx_retries = 0
        step = 0
        while step < self.max_steps:
            step += 1
            if self.cancel is not None:
                self.cancel.check()
            try:
                done = self._turn(messages, tools, n_ctx)
            except ContextLengthError as exc:
                ctx_retries += 1
                if exc.param == "tools" and len(tools) > 1 and ctx_retries <= 3:
                    dropped = tools.pop()
                    self._emit(
                        "retry", f"context full: offering fewer tools (dropped {dropped.name})"
                    )
                else:
                    smaller = int(n_ctx * 0.7)
                    now = self._fitted(messages, tools, n_ctx)
                    # Retry only if a tighter budget actually drops something;
                    # the current exchange is protected and cannot shrink.
                    if ctx_retries > 3 or self._fitted(messages, tools, smaller) == now:
                        raise
                    n_ctx = smaller
                    self._emit("retry", f"context full: compacting history to ~{n_ctx} tokens")
                step -= 1
                continue

            model = done.model or model
            for name, value in done.usage.items():
                usage[name] = usage.get(name, 0) + value
            last_usage = dict(done.usage)
            finish = done.finish_reason
            # Only a count that is the whole prompt can calibrate. In OpenAI's usage
            # cached_tokens is part of prompt_tokens, so a server that reports it
            # counts the whole prompt (xllama #595, llama.cpp, vLLM); one that
            # does not may report only what it evaluated (Ollama with its cache).
            reported = done.usage.get("prompt_tokens")
            whole = "cached_tokens" in done.usage
            self._previous = (*self.last_sent, reported) if reported and whole else None
            trace.append(
                StepTrace(
                    step,
                    done.finish_reason,
                    dict(done.usage),
                    len(done.tool_calls),
                    empty=not done.tool_calls and is_blank(done.content),
                    counted=self.last_counted,
                )
            )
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
            push(message)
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
                    return result(final, step, "truncated")
                self._emit("final", final)
                return result(final, step, "done")

            malformed = False
            for i, call in enumerate(done.tool_calls):
                key = (call.name, call.arguments)
                repeats = repeats + 1 if key == last_key else 1
                last_key = key
                if repeats >= DOOM_REPEATS:
                    # Answer every pending call so the transcript stays valid.
                    for pending in done.tool_calls[i:]:
                        push(
                            {
                                "role": "tool",
                                "tool_call_id": pending.id,
                                "content": "skipped: repeated identical call",
                            }
                        )
                    msg = f"stopped: the model repeated {call.name} with the same arguments"
                    self._emit("warning", msg)
                    return result(msg, step, "doom_loop")
                if self.cancel is not None:
                    self.cancel.check()  # nothing of the turn is kept, so stop before acting
                content, ok = self._execute(call, tools)
                malformed = malformed or not ok
                push({"role": "tool", "tool_call_id": call.id, "content": content})
            if malformed:
                repairs += 1
                if repairs > MAX_REPAIRS:
                    msg = "stopped: the model kept producing invalid tool calls"
                    self._emit("warning", msg)
                    return result(msg, step, "error")

        msg = f"stopped after {self.max_steps} steps without a final answer"
        self._emit("warning", msg)
        return result(msg, step, "max_steps")

    def _fitted(self, messages: list[Message], tools: list[Tool], n_ctx: int) -> list[Message]:
        schemas = [t.schema() for t in tools]
        if not schemas:  # plain path: the server rejects tool turns there
            messages = plain_messages(messages)
        return fit(
            messages, n_ctx=n_ctx, reserve=reply_reserve(self.max_tokens), tools=schemas or None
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
        pre = run_hooks("pre_tool", payload, self.hooks)
        for warning in pre.warnings:
            self._emit("warning", warning)
        if pre.block:
            self._emit("denied", f"{tool.name}: {pre.message}", tool=tool.name)
            return f"denied by hook: {pre.message}", True

        if self.check_workspace is not None and self.hooks:
            self.check_workspace()  # a pre-tool hook may also take time
        try:
            ctx = ToolContext(Path(self.permissions.cwd), self.permissions, self.web)
            result = tool.run(args, ctx)
        except ToolError as exc:
            result = f"error: {exc}"
        except Exception as exc:  # a tool bug must not kill the session
            result = f"error: {exc.__class__.__name__}: {exc}"
        result = truncate_text(result)
        if self.web is not None and tool.risk == "web" and tool.server is None:
            # Search results and pages may be followed; other tools echo the
            # model's own arguments, so their text never vouches for a URL.
            self.web.urls.note(result, "tool")
        post = run_hooks("post_tool", {**payload, "result": result}, self.hooks)
        for warning in post.warnings:
            self._emit("warning", warning)
        self._emit("tool_result", result, tool=tool.name)
        return result, True

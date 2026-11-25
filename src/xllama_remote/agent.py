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
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from xllama_remote import catalog
from xllama_remote.client import Completion, ToolCall, XllamaClient
from xllama_remote.context import fit, reply_reserve, truncate_text
from xllama_remote.errors import ContextLengthError
from xllama_remote.hooks import HookSpec
from xllama_remote.hooks import run as run_hooks
from xllama_remote.permissions import Permissions
from xllama_remote.tools import Tool, ToolContext, ToolError

Message = dict[str, Any]
Stopped = Literal["done", "max_steps", "doom_loop", "error"]
EventKind = Literal["tool_call", "tool_result", "denied", "retry", "warning", "final"]

SYSTEM_PROMPT = (
    "You are xlr, an assistant that can use tools on the user's computer. "
    "Working directory: {cwd}. Use a tool only when you need it, one call at a "
    "time, with paths relative to the working directory. When you have the "
    "answer, reply in plain text without calling a tool."
)
DOOM_REPEATS = 3
MAX_REPAIRS = 2


@dataclass(frozen=True)
class AgentEvent:
    kind: EventKind
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    final: str
    steps: int
    stopped: Stopped
    messages: list[Message]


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
        temperature: float = 0.1,
        max_tokens: int = 512,
        n_ctx: int | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        self.client = client
        self.tools = list(tools)
        self.permissions = permissions
        self.model = model
        self.hooks = hooks or []
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n_ctx = n_ctx or catalog.n_ctx(model)
        self.on_event = on_event or (lambda _e: None)

    def system_message(self) -> Message:
        return {"role": "system", "content": SYSTEM_PROMPT.format(cwd=self.permissions.cwd)}

    def _emit(self, kind: EventKind, message: str, **data: Any) -> None:
        self.on_event(AgentEvent(kind, message, data))

    def _turn(self, messages: list[Message], tools: list[Tool], n_ctx: int) -> Completion:
        schemas = [t.schema() for t in tools]
        fitted = fit(
            messages,
            n_ctx=n_ctx,
            reserve=reply_reserve(self.max_tokens),
            tools=schemas or None,
        )
        return self.client.complete(
            fitted,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            tools=schemas or None,
            tool_choice="auto" if schemas else None,
        )

    def run(self, task: str, history: list[Message] | None = None) -> AgentResult:
        messages = history if history is not None else []
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, self.system_message())
        messages.append({"role": "user", "content": task})

        tools = list(self.tools)
        n_ctx = self.n_ctx
        seen: Counter[tuple[str, str]] = Counter()
        repairs = 0
        ctx_retries = 0
        step = 0
        while step < self.max_steps:
            step += 1
            try:
                done = self._turn(messages, tools, n_ctx)
            except ContextLengthError as exc:
                ctx_retries += 1
                if ctx_retries > 3:
                    raise
                if exc.param == "tools" and len(tools) > 1:
                    dropped = tools.pop()
                    self._emit(
                        "retry", f"context full: offering fewer tools (dropped {dropped.name})"
                    )
                else:
                    n_ctx = int(n_ctx * 0.7)
                    self._emit("retry", f"context full: compacting history to ~{n_ctx} tokens")
                step -= 1
                continue

            messages.append(done.as_message())
            if not done.tool_calls:
                if done.finish_reason == "length":
                    self._emit("warning", "reply hit max_tokens and may be cut off")
                final = done.content or ""
                self._emit("final", final)
                return AgentResult(final, step, "done", messages)

            malformed = False
            for call in done.tool_calls:
                key = (call.name, call.arguments)
                seen[key] += 1
                if seen[key] >= DOOM_REPEATS:
                    msg = f"stopped: the model repeated {call.name} with the same arguments"
                    self._emit("warning", msg)
                    return AgentResult(msg, step, "doom_loop", messages)
                content, ok = self._execute(call)
                malformed = malformed or not ok
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            if malformed:
                repairs += 1
                if repairs > MAX_REPAIRS:
                    msg = "stopped: the model kept producing invalid tool calls"
                    self._emit("warning", msg)
                    return AgentResult(msg, step, "error", messages)

        msg = f"stopped after {self.max_steps} steps without a final answer"
        self._emit("warning", msg)
        return AgentResult(msg, step, "max_steps", messages)

    def _execute(self, call: ToolCall) -> tuple[str, bool]:
        """Run one call; returns (tool message content, call was well-formed)."""
        table = {t.name: t for t in self.tools}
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
            "tool_call", f"{tool.name} {json.dumps(args, ensure_ascii=False)}", tool=tool.name
        )
        summary = tool.summarize(args) if tool.summarize else ""
        decision = self.permissions.check(tool.name, tool.risk, args, summary)
        if not decision.allowed:
            self._emit("denied", f"{tool.name}: {decision.reason}", tool=tool.name)
            return f"denied: {decision.reason}", True

        payload = {"tool": tool.name, "arguments": args, "cwd": str(self.permissions.cwd)}
        pre = run_hooks("pre_tool", payload, self.hooks)
        for warning in pre.warnings:
            self._emit("warning", warning)
        if pre.block:
            self._emit("denied", f"{tool.name}: {pre.message}", tool=tool.name)
            return f"denied by hook: {pre.message}", True

        try:
            result = tool.run(args, ToolContext(Path(self.permissions.cwd), self.permissions))
        except ToolError as exc:
            result = f"error: {exc}"
        except Exception as exc:  # a tool bug must not kill the session
            result = f"error: {exc.__class__.__name__}: {exc}"
        result = truncate_text(result)
        post = run_hooks("post_tool", {**payload, "result": result}, self.hooks)
        for warning in post.warnings:
            self._emit("warning", warning)
        self._emit("tool_result", result, tool=tool.name)
        return result, True

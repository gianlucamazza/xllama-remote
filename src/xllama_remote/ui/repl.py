# SPDX-License-Identifier: MIT
"""Interactive multi-turn session. ``/tools none`` is plain chat; any other
profile lets the model use tools on this PC.

Every turn is still one HTTP request with the whole (fitted) history: the
server is stateless. Slash commands are handled locally.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console

from xllama_remote import __version__
from xllama_remote.api.client import ModelInfo, RequestProgress, StreamEvent, XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.harness import model_choice
from xllama_remote.harness.agent import Agent, AgentEvent
from xllama_remote.harness.compaction import SUMMARY_TOKENS, CompactionError, compact, describe
from xllama_remote.harness.context import estimate_tokens, fit, reply_reserve
from xllama_remote.harness.language import NAMES, normalize
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile, empty_reply_note, reply_budget
from xllama_remote.harness.reasoning import strip as strip_reasoning
from xllama_remote.harness.sessions import Session, display_question
from xllama_remote.harness.tools.registry import known_profile
from xllama_remote.harness.turn import chat_turn, fit_chat, offered_tools
from xllama_remote.ui import output, render

Message = dict[str, Any]
REPLY_TOKENS = 512  # the REPL's reply budget before reply_budget() adjusts it per model

# name → (arguments, one-line help, group); completion, /help and dispatch use it.
COMMANDS = {
    "/history": (" [N]", "show the last N exchanges (default 5)", "Conversation"),
    "/compact": (" [trim]", "summarize older turns, or drop them with trim", "Conversation"),
    "/clear": ("", "forget the conversation", "Conversation"),
    "/model": (" [ID]", "switch model, or pick one from a list", "Model & tools"),
    "/tools": (" PROFILE", "none, read, edit, shell, web, all (auto = all)", "Model & tools"),
    "/thinking": (" on|off", "show the reasoning of thinking models", "Model & tools"),
    "/lang": (" CODE|auto", "reply language (it, en, es…); auto = mirror you", "Model & tools"),
    "/status": ("", "model, tools, context and the last turn's tokens", "Session"),
    "/help": (" [COMMAND]", "this list, or one command in detail", "Session"),
    "/exit": ("", "quit (Ctrl+D works too)", "Session"),
}
ALIASES = {"/models": "/model", "/m": "/model", "/quit": "/exit", "/q": "/exit", "/h": "/help"}
DETAILS = {
    "/model": "/model ID switches to a chat model the backend serves; a mistyped id gets "
    "suggestions. Bare /model opens a picker (a list with --plain-repl).\n"
    "Context, tool count, reply budget and temperature follow the model.",
    "/tools": "/tools PROFILE sets the tools offered to the model: none (plain chat), "
    "read, edit, shell, web, all. The status bar shows the current one.",
    "/compact": "/compact asks the model to summarize older turns (kept facts survive); "
    "/compact trim just drops them, with no request.",
    "/history": "/history N shows the last N exchanges (1–50) of this conversation.",
    "/lang": "/lang it|en|… fixes the reply language; /lang auto lets the model mirror you.",
    "/thinking": "/thinking on shows the reasoning of thinking models; off hides it.",
    "/status": "/status shows model, tools, language, saving, context and token counts.",
    "/clear": "/clear forgets the conversation (and empties a saved session).",
}
KEYS = "Keys: Enter sends · Alt+Enter new line · Tab completes · ↑ history · Ctrl+R search"


def help_text(topic: str = "") -> str:
    """Commands by group, or one command (aliases accepted) in detail."""
    if topic:
        name = topic if topic.startswith("/") else "/" + topic
        name = ALIASES.get(name, name)
        if name in COMMANDS:
            args, line, _ = COMMANDS[name]
            return DETAILS.get(name, f"{name}{args}  {line}")
        return f"no command {topic}" + suggest_command(name)
    groups: dict[str, list[str]] = {}
    for name, (args, line, group) in COMMANDS.items():
        groups.setdefault(group, []).append(f"  {name + args:<19}{line}")
    blocks = [f"{group}\n" + "\n".join(rows) for group, rows in groups.items()]
    return "\n".join(blocks) + "\n" + KEYS


def suggest_command(name: str) -> str:
    import difflib

    close = difflib.get_close_matches(name, [*COMMANDS, *ALIASES], n=1, cutoff=0.75)
    return f" (did you mean {ALIASES.get(close[0], close[0])}?)" if close else " (try /help)"


@dataclass
class ReplState:
    model: str | None
    tools: str = "read"
    max_tokens: int = 512
    history: list[Message] = field(default_factory=list)
    language: str | None = None
    cwd: Path | None = None
    max_tools: int = 6
    show_thinking: bool = False
    n_ctx: int = 2048
    reasoning: bool = False  # the model thinks before answering (reply budget, notes)
    full_noted: bool = False  # "history no longer fits" said since the last compaction
    temperature: float | None = None  # the model profile's; None = the backend's default

    @property
    def agent(self) -> bool:
        return self.tools != "none"


class Repl:
    def __init__(
        self,
        client: XllamaClient,
        state: ReplState,
        *,
        session: Session | None,
        agent_factory: Callable[[ReplState], Agent],
        input_fn: Callable[[str], str] = input,
        out: TextIO,
        err: TextIO,
        enhanced: bool = False,
        save: bool = True,
        resumed: bool = False,
        stream_agent: bool = False,
    ) -> None:
        self.client = client
        self.state = state
        self.session = session if save else None
        self.resumed = session if resumed else None
        self.last_usage: tuple[str | None, dict[str, int]] | None = None
        self.last_seconds: float | None = None
        # Context in use as the backend counted it: the last request's prompt +
        # reply. None until a turn completes, and after /clear, /compact or a
        # turn that stopped early (the history changed without a count).
        self.context_reported: int | None = None
        self.agent_factory = agent_factory
        self.input_fn = input_fn
        self.out = out
        self.err = err
        self.enhanced = enhanced
        self.stream_agent = stream_agent
        self._agent_preview: render.ReplStream | None = None
        self.console = (
            Console(file=out, highlight=False)
            if enhanced and output.is_tty(out) and output.use_color(out)
            else None
        )
        self.progress = (
            render.ReplProgress(Console(file=err, no_color=not output.use_color(err)))
            if enhanced and output.is_tty(err)
            else None
        )
        self.profile_for: Callable[[str | None], ModelProfile] | None = None
        # The backend's model list (re-read: the active model changes) and kind,
        # for /model; None when the caller does not provide them (tests, scripts).
        self.list_models: Callable[[], Sequence[ModelInfo]] | None = None
        self.backend_kind = "openai"
        # Bare /model in the full editor: a picker over model_choice.choices().
        self.pick_model: Callable[[Sequence[ModelChoice]], str | None] | None = None
        self.select_tools: Callable[[str], str] | None = None
        self.on_language: Callable[[str | None], None] | None = None
        self.where = ""  # "xbox" (profile) or the host, for the header line
        self.fresh_model = False  # a /model switch since the last reply (footer wording)
        self.startup_notes: list[str] = []
        if session:
            state.history = list(session.messages)

    def _styled(self, text: str, style: str) -> str:
        """ANSI style on a colour terminal; the plain text otherwise (NO_COLOR, pipes)."""
        if not (output.is_tty(self.err) and output.use_color(self.err)):
            return text
        codes = {"dim": "2", "red": "31", "yellow": "33"}
        return f"\x1b[{codes[style]}m{text}\x1b[0m"

    def note(self, text: str) -> None:
        """Information: indented, dimmed."""
        self.err.write(self._styled("  " + output.literal(text), "dim") + "\n")
        self.err.flush()

    def _warn(self, text: str) -> None:
        self.err.write(self._styled("  " + output.literal(text), "yellow") + "\n")
        self.err.flush()

    def _error(self, text: str) -> None:
        self.err.write(self._styled("error: " + output.literal(text), "red") + "\n")
        self.err.flush()

    def _say(self, text: str, *, to_err: bool = False) -> None:
        stream = self.err if to_err else self.out
        stream.write(output.literal(text) + "\n")
        stream.flush()

    def _save_turn(self, messages: list[Message], model: str | None) -> None:
        if self.session:
            try:
                self.session.extend(messages, model=model)
            except (XlrError, KeyboardInterrupt) as exc:
                detail = str(exc) or "interrupted"
                raise XlrError(f"Turn not saved or added to the conversation: {detail}") from exc

    def run(self) -> None:
        # One header line, then the notes collected before the REPL started
        # (language, resumed session); the status bar carries the rest.
        where = f" on {self.where}" if self.where else ""
        self._say(
            f"xlr {__version__} · {self.state.model or 'console default'}{where} · /help",
            to_err=True,
        )
        if self.resumed:
            self.note(f"resumed “{self.resumed.title}” ({self.resumed.id}) · /history")
        for note in self.startup_notes:
            self.note(note)
        while True:
            try:
                line = self.input_fn("xlr> ")
            except (EOFError, KeyboardInterrupt):
                self._say("", to_err=True)
                return
            trimmed = line.strip()
            if not trimmed:
                continue
            try:
                if trimmed.startswith("/") and (
                    not self.enhanced or ("\n" not in line and "\r" not in line)
                ):
                    if self._command(trimmed) == "exit":
                        return
                else:
                    self._turn(line if self.enhanced else trimmed)
            except XlrError as exc:
                self._error(str(exc))
            except KeyboardInterrupt:
                self.note("interrupted")

    def _command(self, line: str) -> str | None:
        cmd, *args = line.split(maxsplit=1)
        cmd = ALIASES.get(cmd, cmd)
        arg = args[0] if args else ""
        st = self.state
        if cmd == "/exit":
            return "exit"
        if cmd == "/help":
            self._say(help_text(arg.strip()))
        elif cmd == "/history":
            self._show_history(arg)
        elif cmd == "/status" and not arg:
            self._show_status()
        elif cmd == "/model":
            if arg:
                self.switch_model(arg)
            else:
                self._choose_model()
        elif cmd == "/tools" and known_profile(arg):
            st.tools = self.select_tools(arg) if self.select_tools is not None else arg
            self._say(f"tools: {st.tools}", to_err=True)
        elif cmd == "/lang":
            st.language = normalize(arg) if arg not in ("", "auto", "off") else None
            shown = NAMES.get(st.language or "", st.language) or "auto (the model mirrors you)"
            self._say(f"reply language: {shown}", to_err=True)
            if self.on_language is not None:
                self.on_language(st.language)
        elif cmd == "/thinking" and arg in ("on", "off"):
            st.show_thinking = arg == "on"
            self._say(f"thinking: {'shown' if st.show_thinking else 'hidden'}", to_err=True)
        elif cmd == "/clear":
            if self.session:
                self.session.rewrite([])
            st.history = []
            st.full_noted = False
            self.last_usage = None
            self.context_reported = None
            self._say("history cleared", to_err=True)
        elif cmd == "/compact" and arg in ("", "trim"):
            self._compact(trim=arg == "trim")
        else:
            known = cmd in COMMANDS
            what = "incomplete or invalid" if known else "unknown command"
            hint = f" (/help {cmd[1:]})" if known else suggest_command(cmd)
            self._error(f"{what}: {line}{hint}")
        return None

    def apply_profile(self, prof: ModelProfile) -> None:
        """Context, tools, reply budget, reasoning and temperature from a profile:
        one rule at startup and on /model."""
        st = self.state
        st.n_ctx, st.max_tools = prof.n_ctx, prof.max_tools
        st.max_tokens = reply_budget(REPLY_TOKENS, prof)
        st.reasoning = prof.reasoning
        st.temperature = prof.temperature

    def switch_model(self, requested: str) -> bool:
        """The only way the REPL changes model (``harness/model_choice`` rules).

        On any problem the model stays as it was. On success every piece of
        state that depends on the model follows it, and the session records it
        so /clear, /compact and resume keep it."""
        st = self.state
        listed = self.list_models() if self.list_models is not None else None
        verdict = model_choice.validate(requested, listed, self.backend_kind)
        if not verdict.ok or verdict.model is None:
            self._error(f"{verdict.note} (model unchanged)")
            return False
        model = verdict.model
        prof = None
        if self.profile_for is not None:
            try:
                prof = self.profile_for(model)
            except XlrError as exc:  # e.g. a bad [models."<id>"] override
                self._error(f"{exc} (model unchanged)")
                return False
        if self.session:
            try:  # first: if the header cannot be written, nothing has changed
                self.session.set_model(model)
            except XlrError as exc:
                self._error(f"{exc} (model unchanged)")
                return False
        previous = st.model
        if prof is not None:
            self.apply_profile(prof)
        st.model = model
        st.full_noted = False
        self.context_reported = None  # the old model's count says nothing now
        self.fresh_model = model != previous
        self._say(f"model: {model}", to_err=True)
        if verdict.note:
            self.note(verdict.note)
        resident = any(m.id == model and m.active for m in listed or ())
        if self.backend_kind == "xllama" and model != previous and not resident:
            self.note(
                "the console loads it now; the first reply takes longer and "
                "the cached prompt is rebuilt"
            )
        if prof is not None and st.agent and not prof.tools:
            self._warn(
                f"{model} is not known to support tool calls: /tools none for plain "
                f'chat, or set [models."{model}"] tools = true if it does'
            )
        if self.on_language is not None:
            self.on_language(st.language)
        return True

    def _choose_model(self) -> None:
        """Bare /model: the picker in the full editor, else the list."""
        listed = list(self.list_models()) if self.list_models is not None else []
        rows = model_choice.choices(listed, self.backend_kind)  # [] when nothing was listed
        if not rows:
            self._say(f"model: {self.state.model or 'console default'} (no list from the backend)")
            return
        if self.pick_model is not None:
            chosen = self.pick_model(rows)
            if chosen is not None:
                self.switch_model(chosen)
            return
        for row in rows:
            self._say(model_choice.row_label(row, current=self.state.model))

    def _show_history(self, arg: str) -> None:
        try:
            limit = int(arg) if arg else 5
        except ValueError:
            limit = 0
        if not 1 <= limit <= 50:
            self._say("usage: /history [1–50]", to_err=True)
            return

        exchanges: deque[tuple[str, list[str]]] = deque(maxlen=limit)
        for message in self.state.history:
            body = message.get("content")
            if not isinstance(body, str):
                continue
            role = message.get("role")
            question = display_question(message)
            if question is not None:
                exchanges.append((question, []))
            elif role == "assistant" and exchanges and not message.get("tool_calls"):
                answer = strip_reasoning(body)
                if answer.strip():
                    exchanges[-1][1].append(answer)
        if not exchanges:
            self._say("No conversation history.")
        for question, answers in exchanges:
            self._say(f"User: {question}")
            self._say("Assistant: " + ("\n".join(answers) if answers else "[no saved reply]"))

    def context_tokens(self) -> tuple[int, bool]:
        """Tokens the conversation takes, and whether the backend reported them.

        After a turn: that turn's prompt plus reply, as the backend counted them
        (system prompt, tool definitions and environment blocks included). Before
        the first one: the client-side estimate of the history, which leaves
        those out."""
        st = self.state
        if self.context_reported is not None:
            return self.context_reported, True
        return (estimate_tokens(st.history) if st.history else 0), False

    def _note_context(self, usage: dict[str, int] | None) -> None:
        prompt = (usage or {}).get("prompt_tokens")
        self.context_reported = (
            prompt + usage.get("completion_tokens", 0) if prompt and usage else None
        )

    def status_line(self) -> str:
        """The editor's bottom bar: model, tools, context, cache, saving."""
        st = self.state
        model = st.model or "console default"
        model = model if len(model) <= 32 else model[:31] + "…"
        used, reported = self.context_tokens()
        parts = [model, f"tools {st.tools}", f"ctx {'' if reported else '~'}{used}/{st.n_ctx}"]
        usage = self.last_usage[1] if self.last_usage else {}
        if usage.get("prompt_tokens") and "cached_tokens" in usage:
            parts.append(f"cache {usage['cached_tokens'] * 100 // usage['prompt_tokens']}%")
        parts.append("saved" if self.session else "not saved")
        return " · ".join(parts)

    def _footer(self, usage: dict[str, int]) -> None:
        """One dim line after a reply: time, generated tokens, prompt reuse."""
        if not self.enhanced or self.last_seconds is None:
            return
        parts = [f"{self.last_seconds:.1f} s"]
        if usage.get("completion_tokens"):
            parts.append(f"{usage['completion_tokens']} tokens")
        if usage.get("prompt_tokens") and "cached_tokens" in usage:
            share = usage["cached_tokens"] * 100 // usage["prompt_tokens"]
            if share == 0 and self.fresh_model:
                parts.append("new model, nothing cached yet")
            else:
                parts.append(f"{share}% of the prompt reused")
        self.fresh_model = False
        self._say("  " + " · ".join(parts), to_err=True)

    def _show_status(self) -> None:
        st = self.state
        language = NAMES.get(st.language or "", st.language) or "auto"
        saving = f"saved session {self.session.id}" if self.session else "in memory"
        used, reported = self.context_tokens()
        context = (
            f"Context: {used}/{st.n_ctx} tokens (backend count of the last turn)"
            if reported
            else f"Context estimate: {used}/{st.n_ctx} tokens (history only)"
        )
        self._say(
            f"Model: {st.model or 'console default'} · Tools: {st.tools} · Language: {language}"
        )
        self._say(f"Session: {saving} · {context}")
        if self.last_usage is None:
            self._say("No completed turn in this run.")
            return
        model, usage = self.last_usage
        fields = (
            ("prompt", "prompt_tokens"),
            ("completion", "completion_tokens"),
            ("cached", "cached_tokens"),
            ("reasoning", "reasoning_tokens"),
        )
        counts = " · ".join(f"{label} {usage.get(key, '—')}" for label, key in fields)
        self._say(f"Last turn ({model or 'console default'}, backend-reported tokens): {counts}")

    def _compact(self, *, trim: bool) -> None:
        st = self.state
        before = describe(st.history)
        if self.session:
            self.session.check_current()
        if trim:
            history = fit(st.history, n_ctx=st.n_ctx // 2, reserve=0, keep_tool_results=1)
        else:
            self._say("summarizing older turns…", to_err=True)
            try:
                done = compact(
                    self.client,
                    st.history,
                    model=st.model,
                    n_ctx=st.n_ctx,
                    max_tokens=max(SUMMARY_TOKENS, st.max_tokens),
                    language=st.language,
                )
            except (CompactionError, XlrError) as exc:
                self._say(f"not compacted: {exc}", to_err=True)
                return
            history = done.messages
        if self.session:
            self.session.rewrite(history)
        st.history = history
        if not trim:
            self._say(done.summary, to_err=True)
        st.full_noted = False
        self.context_reported = None  # until the next turn is counted
        self._say(f"history: {before} → {describe(st.history)}", to_err=True)

    def _note_if_full(self) -> None:
        """Say once when older turns start being left out of requests."""
        st = self.state
        budget = st.n_ctx - reply_reserve(st.max_tokens)
        if st.full_noted or estimate_tokens(st.history) <= budget:
            return
        st.full_noted = True
        self._warn(
            f"the history no longer fits {st.n_ctx} tokens, so older turns are left out "
            "of requests; /compact summarizes them"
        )

    def _turn(self, line: str) -> None:
        if self.session:
            self.session.check_current()
        start = time.monotonic()
        try:
            usage = self._answer(line)
        finally:
            self._close_progress()
        self.last_seconds = time.monotonic() - start
        self._footer(usage)
        self._note_if_full()

    def _close_progress(self) -> None:
        if self.progress:
            self.progress.close()

    def _discard_agent_preview(self) -> None:
        if self._agent_preview is not None:
            self._agent_preview.pause()
            self._agent_preview = None

    def _agent_progress(self, event: RequestProgress) -> None:
        if event.phase == "sending":
            self._discard_agent_preview()
        if self.progress:
            self.progress.update(event)

    def _agent_delta(self, event: StreamEvent) -> None:
        self._close_progress()
        if self._agent_preview is None:
            console = self.console
            if console is None and output.is_tty(self.out):
                console = Console(file=self.out, no_color=True)
            self._agent_preview = render.ReplStream(
                self.out,
                self.err,
                console,
                show_thinking=self.state.show_thinking,
                provisional=True,
            )
        self._agent_preview.feed(event)

    def _disable_agent_stream(self) -> None:
        self.stream_agent = False

    def agent_event(self, event: AgentEvent) -> None:
        self._close_progress()
        if event.kind in {"tool_call", "tool_result", "denied", "retry"}:
            self._discard_agent_preview()
        elif self._agent_preview is not None:
            self._agent_preview.pause()
        if event.kind == "reasoning":
            if self.state.show_thinking:
                self._say(event.message, to_err=True)
        else:
            render.print_event(event, literal=True, cwd=self.state.cwd)

    def _answer_agent(self, line: str) -> dict[str, int]:
        st = self.state
        agent = self.agent_factory(st)
        if self.stream_agent or self.progress:
            agent.on_progress = self._agent_progress
        if self.stream_agent:
            agent.on_delta = self._agent_delta
            agent.on_stream_rejected = self._disable_agent_stream
        agent.tools = offered_tools(agent.tools, line, max_tools=st.max_tools)
        try:
            result = agent.run(line, history=st.history, language=st.language)
        except (XlrError, KeyboardInterrupt):
            self._close_progress()
            if self._agent_preview is not None:
                self._agent_preview.finish(complete=False)
            raise
        finally:
            self._discard_agent_preview()
        self._close_progress()
        if self.console is not None:
            render.repl_markdown(self.console, result.final)
        else:
            self._say(result.final)
        model = result.model or st.model
        self._save_turn(result.new_messages, model)
        st.history = result.messages
        if result.stopped == "done":
            self.last_usage = model, result.usage
        self._note_context(result.last_usage if result.stopped == "done" else None)
        return result.usage

    def _answer(self, line: str) -> dict[str, int]:
        """Answer one line; returns the backend's usage for the turn."""
        st = self.state
        if st.agent:
            return self._answer_agent(line)
        built, added = chat_turn(st.history, line, language=st.language, cwd=st.cwd)
        messages, budget = fit_chat(
            built,
            n_ctx=st.n_ctx,
            max_tokens=st.max_tokens,
            reasoning=st.reasoning,
        )
        display = render.ReplStream(
            self.out, self.err, self.console, show_thinking=st.show_thinking
        )
        finish = None
        model = st.model
        usage: dict[str, int] = {}
        complete = False
        try:
            stream = self.client.stream(
                messages,
                model=st.model,
                max_tokens=budget,
                temperature=st.temperature,
                on_progress=self.progress.update if self.progress else None,
            )
            with closing(stream) as events:
                for event in events:
                    if event.reasoning or event.text:
                        self._close_progress()
                        display.feed(event)
                    finish = event.finish_reason or finish
                    model = event.model or model
                    usage = event.usage or usage
            complete = True
        finally:
            self._close_progress()
            text = display.finish(complete=complete)
        reply = {"role": "assistant", "content": text}
        self._save_turn([*added, reply], model)
        st.history += [*added, reply]
        self.last_usage = model, usage
        self._note_context(usage)
        if finish == "length":
            text = reply["content"]
            note = (
                "[reply hit max_tokens]"
                if text
                else empty_reply_note(budget, reasoning=st.reasoning)
            )
            self._say(note, to_err=True)
        return usage

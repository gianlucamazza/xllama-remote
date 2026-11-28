# SPDX-License-Identifier: MIT
"""Interactive multi-turn session. ``/tools none`` is plain chat; any other
profile lets the model use tools on this PC.

Every turn is still one HTTP request with the whole (fitted) history: the
server is stateless. Slash commands are handled locally. The conversation
itself (state, model switch, turns, saving) is a ``harness.runtime``
:class:`SessionRuntime`; this module only draws it and reads keys.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

from rich.console import Console

from xllama_remote import __version__
from xllama_remote.api.client import RequestProgress, XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.api.wire import ModelInfo, StreamEvent
from xllama_remote.harness import model_choice
from xllama_remote.harness.agent import Agent, AgentEvent
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.language import NAMES, normalize
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile, empty_reply_note, resolve
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.harness.runtime import (
    ConversationState,
    NotCompacted,
    Runtime,
    SessionLike,
    SessionRuntime,
)
from xllama_remote.harness.sessions import Session, display_exchanges
from xllama_remote.harness.tools.registry import known_profile
from xllama_remote.ui import output, render
from xllama_remote.ui.fullscreen_render import (
    ReplScreen,
    ScreenProgress,
    ScreenStream,
    TranscriptWriter,
)

Message = dict[str, Any]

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
    "Context, tool count, reply budget and sampling follow the model.",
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
class ReplState(ConversationState):
    """The conversation's state plus what only the terminal shows."""

    show_thinking: bool = False


class Repl:
    def __init__(
        self,
        client: XllamaClient,
        state: ReplState,
        *,
        session: Session | None,
        agent_factory: Callable[[ReplState], Agent],
        approve: Callable[[ApprovalRequest], bool] | None = None,
        input_fn: Callable[[str], str] = input,
        out: TextIO,
        err: TextIO,
        enhanced: bool = False,
        save: bool = True,
        resumed: bool = False,
        stream_agent: bool = False,
        runtime: Runtime[ReplState] | None = None,
    ) -> None:
        # In this process, or a session of the local daemon (#43) that the
        # caller built; the REPL draws either the same way.
        self.runtime: Runtime[ReplState] = runtime or SessionRuntime(
            client,
            state,
            session=session,
            agent_factory=agent_factory,
            approve=approve,
            save=save,
        )
        self.state = state
        self.resumed = session if resumed else None
        self.last_seconds: float | None = None
        self.input_fn = input_fn
        self.out = out
        self.err = err
        self.enhanced = enhanced
        self.stream_agent = stream_agent
        self.screen: ReplScreen | None = None
        self.cancel: CancelToken | None = None
        self.modal_approve: Callable[[ApprovalRequest], bool] | None = None
        self.confirm: Callable[[str], bool] | None = None
        self._agent_preview: render.ReplStream | ScreenStream | None = None
        self.console = (
            Console(file=out, highlight=False)
            if enhanced and output.is_tty(out) and output.use_color(out)
            else None
        )
        self.progress: render.ReplProgress | ScreenProgress | None = (
            render.ReplProgress(Console(file=err, no_color=not output.use_color(err)))
            if enhanced and output.is_tty(err)
            else None
        )
        # Bare /model in the full editor: a picker over model_choice.choices().
        self.pick_model: Callable[[Sequence[ModelChoice]], str | None] | None = None
        self.select_tools: Callable[[str], str] | None = None
        self.on_language: Callable[[str | None], None] | None = None
        self.where = ""  # "xbox" (profile) or the host, for the header line
        self.fresh_model = False  # a /model switch since the last reply (footer wording)
        self.startup_notes: list[str] = []

    # The conversation lives in the runtime; these read and set it there.
    @property
    def client(self) -> XllamaClient | None:
        return self.runtime.client

    @property
    def session(self) -> SessionLike | None:
        return self.runtime.session

    @property
    def last_usage(self) -> tuple[str | None, dict[str, int]] | None:
        return self.runtime.last_usage

    @last_usage.setter
    def last_usage(self, value: tuple[str | None, dict[str, int]] | None) -> None:
        self.runtime.last_usage = value

    @property
    def context_reported(self) -> int | None:
        return self.runtime.context_reported

    @context_reported.setter
    def context_reported(self, value: int | None) -> None:
        self.runtime.context_reported = value

    @property
    def profile_for(self) -> Callable[[str | None], ModelProfile] | None:
        return self.runtime.profile_for

    @profile_for.setter
    def profile_for(self, value: Callable[[str | None], ModelProfile] | None) -> None:
        self.runtime.profile_for = value

    @property
    def list_models(self) -> Callable[[], Sequence[ModelInfo]] | None:
        return self.runtime.list_models

    @list_models.setter
    def list_models(self, value: Callable[[], Sequence[ModelInfo]] | None) -> None:
        self.runtime.list_models = value

    @property
    def backend_kind(self) -> str:
        return self.runtime.backend_kind

    @backend_kind.setter
    def backend_kind(self, value: str) -> None:
        self.runtime.backend_kind = value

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
        if self.screen is not None:
            self.screen.write(output.literal(text) + "\n", role="error")
            return
        self.err.write(self._styled("error: " + output.literal(text), "red") + "\n")
        self.err.flush()

    def _say(self, text: str, *, to_err: bool = False) -> None:
        stream = self.err if to_err else self.out
        stream.write(output.literal(text) + "\n")
        stream.flush()

    def attach_screen(self, screen: ReplScreen) -> None:
        """Route all interactive output into the fullscreen application's transcript."""
        self.screen = screen
        self.out = self.err = TranscriptWriter(screen)
        self.enhanced = True
        self.console = None
        self.progress = ScreenProgress(screen)
        profile_for = self.profile_for or (
            lambda model: resolve(model, backend=self.backend_kind, database={})
        )
        self.pick_model = lambda rows: screen.choose_model(rows, self.state.model, profile_for)

    def startup(self) -> None:
        # The fullscreen app has a persistent header. Both modes show startup notes.
        if self.screen is None:
            where = f" on {self.where}" if self.where else ""
            self._say(
                f"xlr {__version__} · {self.state.model or 'console default'}{where} · /help",
                to_err=True,
            )
        if self.resumed:
            if self.screen is not None:
                for question, answer in display_exchanges(self.state.history):
                    self.screen.write_user(question)
                    if answer:
                        self.screen.write_answer(answer, complete=True)
                    else:
                        self.note("[no saved reply]")
            self.note(f"resumed “{self.resumed.title}” ({self.resumed.id}) · /history")
        for note in self.startup_notes:
            self.note(note)
        if not self.state.agent:
            # Plain chat cannot see files; say so, or a small model claims it can.
            self.note("File access is off · /tools read to enable file reading")

    def run(self) -> None:
        self.startup()
        while True:
            try:
                line = self.input_fn("xlr> ")
            except (EOFError, KeyboardInterrupt):
                self._say("", to_err=True)
                return
            if not self.process_line(line):
                return

    def process_line(self, line: str) -> bool:
        """Handle a submitted line, returning false when the user asks to exit."""
        trimmed = line.strip()
        if not trimmed:
            return True
        try:
            if trimmed.startswith("/") and (
                not self.enhanced or ("\n" not in line and "\r" not in line)
            ):
                return self._command(trimmed) != "exit"
            self._turn(line if self.enhanced else trimmed)
        except (KeyboardInterrupt, TurnCancelled):
            self.note("interrupted")
        except XlrError as exc:
            self._error(str(exc))
        return True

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
            self.runtime.set_tools(self.select_tools(arg) if self.select_tools is not None else arg)
            self._say(f"tools: {st.tools}", to_err=True)
        elif cmd == "/lang":
            self.runtime.set_language(normalize(arg) if arg not in ("", "auto", "off") else None)
            shown = NAMES.get(st.language or "", st.language) or "auto (the model mirrors you)"
            self._say(f"reply language: {shown}", to_err=True)
            if self.on_language is not None:
                self.on_language(st.language)
        elif cmd == "/thinking" and arg in ("on", "off"):
            st.show_thinking = arg == "on"
            self._say(f"thinking: {'shown' if st.show_thinking else 'hidden'}", to_err=True)
        elif cmd == "/clear":
            self.runtime.clear()
            if self.screen is not None:
                self.screen.clear_transcript()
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
        """Context, tools, reply budget, reasoning and sampling from a profile:
        one rule at startup and on /model."""
        self.runtime.apply_profile(prof)

    def switch_model(self, requested: str) -> bool:
        """/model: the runtime switches (``harness/model_choice`` rules); this
        shows the outcome. On any problem the model stays as it was."""
        done = self.runtime.switch_model(requested)
        if not done.ok:
            self._error(done.error)
            return False
        self.fresh_model = done.model != done.previous
        self._say(f"model: {done.model}", to_err=True)
        for note in done.notes:
            self.note(note)
        for warning in done.warnings:
            self._warn(warning)
        if self.on_language is not None:
            self.on_language(self.state.language)
        return True

    def _choose_model(self) -> None:
        """Bare /model: the picker in the full editor, else the list."""
        rows = self.runtime.model_choices()  # [] when nothing was listed
        if not rows:
            self._say(f"model: {self.state.model or 'console default'} (no list from the backend)")
            return
        if self.pick_model is not None:
            chosen = self.pick_model(rows)
            if chosen is not None and chosen != self.state.model:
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

        exchanges = deque(display_exchanges(self.state.history), maxlen=limit)
        if not exchanges:
            self._say("No conversation history.")
        for question, answer in exchanges:
            self._say(f"User: {question}")
            self._say(f"Assistant: {answer or '[no saved reply]'}")

    def context_tokens(self) -> tuple[int, bool]:
        """Tokens the conversation takes, and whether the backend reported them."""
        return self.runtime.context_tokens()

    def _note_context(self, usage: dict[str, int] | None) -> None:
        self.runtime.note_context(usage)

    def status_details(self) -> tuple[str, ...]:
        """Metadata shared by the line editor and fullscreen session header."""
        st = self.state
        used, reported = self.context_tokens()
        parts = [f"tools {st.tools}", f"ctx {'' if reported else '~'}{used}/{st.n_ctx}"]
        usage = self.last_usage[1] if self.last_usage else {}
        if usage.get("prompt_tokens") and "cached_tokens" in usage:
            parts.append(f"cache {usage['cached_tokens'] * 100 // usage['prompt_tokens']}%")
        parts.append("saved" if self.session else "not saved")
        return tuple(parts)

    def status_line(self) -> str:
        model = self.state.model or "console default"
        model = model if len(model) <= 32 else model[:31] + "…"
        return " · ".join((model, *self.status_details()))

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
        if self.screen is not None:
            self.screen.write(" · ".join(parts) + "\n", role="metadata")
        else:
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
        self.runtime.check_current()
        if not trim:
            self._say("summarizing older turns…", to_err=True)
        try:
            done = self.runtime.compact(trim=trim)
        except NotCompacted as exc:
            self._say(f"not compacted: {exc}", to_err=True)
            return
        if done.summary is not None:
            self._say(done.summary, to_err=True)
        self._say(f"history: {done.before} → {done.after}", to_err=True)

    def _note_if_full(self) -> None:
        """Say once when older turns start being left out of requests."""
        if self.runtime.newly_full():
            st = self.state
            self._warn(
                f"the history no longer fits {st.n_ctx} tokens, so older turns are left out "
                "of requests; /compact summarizes them"
            )

    def _turn(self, line: str) -> None:
        self.runtime.check_current()
        start = time.monotonic()
        if self.screen is not None:
            self.screen.phase(
                f"Waiting for {output.literal(self.state.model or 'console default')}…"
            )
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

    def _new_stream(self, *, provisional: bool = False) -> render.ReplStream | ScreenStream:
        if self.screen is not None:
            return ScreenStream(self.screen, show_thinking=self.state.show_thinking)
        console = self.console
        if provisional and console is None and output.is_tty(self.out):
            console = Console(file=self.out, no_color=True)
        return render.ReplStream(
            self.out,
            self.err,
            console,
            show_thinking=self.state.show_thinking,
            provisional=provisional,
        )

    def _agent_delta(self, event: StreamEvent) -> None:
        if self.screen is None:
            self._close_progress()
        if self._agent_preview is None:
            self._agent_preview = self._new_stream(provisional=True)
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
                if self.screen is not None:
                    self.screen.write(output.literal(event.message) + "\n", role="thinking")
                else:
                    self._say(event.message, to_err=True)
        elif self.screen is not None:
            if (formatted := render.format_event(event, self.state.cwd)) is not None:
                text = output.literal(formatted[1]) + "\n"
                if event.kind in {"tool_call", "tool_result"}:
                    self.screen.write(text, role="tool")
                elif event.kind == "denied":
                    self.screen.write(text, role="error")
                else:
                    self.screen.write(text)
        else:
            render.print_event(event, literal=True, cwd=self.state.cwd)

    def _show_answer(self, text: str) -> None:
        # The streamed preview goes first, as before the runtime: the answer is
        # drawn once even if saving it fails right after.
        self._discard_agent_preview()
        self._close_progress()
        if self.screen is not None:
            self.screen.write_answer(output.literal(text))
        elif self.console is not None:
            render.repl_markdown(self.console, text)
        else:
            self._say(text)

    def _answer_agent(self, line: str) -> dict[str, int]:
        streaming = self.stream_agent
        try:
            result = self.runtime.agent_turn(
                line,
                on_progress=self._agent_progress if streaming or self.progress else None,
                on_delta=self._agent_delta if streaming else None,
                on_stream_rejected=self._disable_agent_stream if streaming else None,
                on_answer=self._show_answer,
                cancel=self.cancel,
                approve=self.modal_approve,
                on_event=self.agent_event,  # the same one the local factory sets
            )
        except (XlrError, KeyboardInterrupt):
            self._close_progress()
            if self._agent_preview is not None:
                self._agent_preview.finish(complete=False)
            raise
        finally:
            self._discard_agent_preview()
        return result.usage

    def _answer(self, line: str) -> dict[str, int]:
        """Answer one line; returns the backend's usage for the turn."""
        st = self.state
        if st.agent:
            return self._answer_agent(line)
        display = self._new_stream()

        def on_event(event: StreamEvent) -> None:
            if self.screen is None:
                self._close_progress()
            display.feed(event)

        def on_end(complete: bool) -> None:
            self._close_progress()
            display.finish(complete=complete)

        reply = self.runtime.chat_turn(
            line,
            on_event=on_event,
            on_progress=self.progress.update if self.progress else None,
            on_end=on_end,
            cancel=self.cancel,
        )
        if reply.finish_reason == "length":
            note = (
                "[reply hit max_tokens]"
                if reply.text
                else empty_reply_note(reply.budget, reasoning=st.reasoning)
            )
            self._say(note, to_err=True)
        return reply.usage

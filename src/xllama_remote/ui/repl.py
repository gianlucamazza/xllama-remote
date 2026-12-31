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
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console

from xllama_remote import __version__
from xllama_remote.api import backend as backend_mod
from xllama_remote.api.client import RequestProgress, XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.api.wire import ModelInfo, StreamEvent
from xllama_remote.harness import model_choice
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.context import breakdown
from xllama_remote.harness.language import NAMES, normalize
from xllama_remote.harness.model_choice import Downloadable, ModelChoice
from xllama_remote.harness.models import ModelProfile, empty_reply_note, resolve
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.harness.runtime import (
    ConversationState,
    NotCompacted,
    Runtime,
    SessionLike,
    SessionRuntime,
)
from xllama_remote.harness.sessions import (
    Session,
    SessionInfo,
    display_exchanges,
    display_timeline,
)
from xllama_remote.harness.tools.registry import PROFILES, known_profile
from xllama_remote.ui import clipboard, output, render
from xllama_remote.ui.commands import ALIASES, COMMANDS, help_text, starts_command, suggest_command
from xllama_remote.ui.fullscreen_render import (
    ReplScreen,
    ScreenProgress,
    ScreenStream,
    TranscriptWriter,
)

Message = dict[str, Any]


def _cache_reuse(usage: dict[str, int]) -> int | None:
    prompt = usage.get("prompt_tokens", 0)
    if prompt > 0 and "cached_tokens" in usage:
        return usage["cached_tokens"] * 100 // prompt
    return None


ReplState = ConversationState


# (sessions, this chat's id, delete) → the chosen id; delete returns why it refused.
SessionChooser = Callable[
    [Sequence[SessionInfo], str | None, Callable[[SessionInfo], str | None]], str | None
]


@dataclass(frozen=True)
class Relaunch:
    """What /sessions or /new asked for when the REPL returns: the launcher
    opens ``session_id``, or (None) a new session with these settings."""

    session_id: str | None
    model: str | None = None
    tools: str | None = None
    cwd: Path | None = None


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
        if isinstance(self.runtime, SessionRuntime):
            # The user types between turns: time to warm the prompt (warm()).
            self.runtime.warm_enabled = True
        # The console itself, for speech to text (/voice): a daemon's
        # session sends turns through the daemon, and its runtime may hold none.
        self._speech = client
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
        self.choose_trust: Callable[[Path, str], str | None] | None = None
        self.tool_profiles: Callable[[], dict[str, tuple[str, ...]]] = lambda: PROFILES
        self.pick_tools: Callable[[str, bool, dict[str, tuple[str, ...]]], str | None] | None = None
        self.ask_write: Callable[[ApprovalRequest], str] | None = None
        self.accept_edits = False  # explicit launcher flag
        self._edit_folder: str | None = None  # granted in this editor, never serialized
        self.disable_launch_edits: Callable[[], object] | None = None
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
        # The saved default for new sessions, marked in the picker.
        self.default_model: Callable[[], str | None] | None = None
        self.select_tools: Callable[[str], str] | None = None
        self.on_language: Callable[[str | None], None] | None = None
        # /voice in the fullscreen chat: start recording (ui/voice.py).
        self.start_voice: Callable[[], None] | None = None
        self.voice_model: str | None = None  # chosen by /voice ID, else the first listed
        # After a /model switch: keep it as the default; returns a note.
        self.on_model: Callable[[str], str | None] | None = None
        self.where = ""  # "xbox" (profile) or the host, for the header line
        self.fresh_model = False  # a /model switch since the last reply (footer wording)
        self.startup_notes: list[str] = []
        # A change of model, tools, language or history: told in the transcript,
        # where it stays, not in the command panel that the next Enter closes.
        self._recording = False
        self.on_state: Callable[[], None] | None = None  # e.g. redraw the header
        # Call lines waiting for their outputs, in order (Ctrl+O names each output).
        self._calls: deque[str] = deque(maxlen=64)
        # /sessions and /new: the launcher reopens the REPL on another session.
        self.relaunch: Relaunch | None = None
        self.list_sessions: Callable[[], list[SessionInfo]] | None = None
        self.delete_session: Callable[[str], None] | None = None
        self.choose_session: SessionChooser | None = None
        # Sends text to the terminal's clipboard (OSC 52); False when it cannot.
        self.clipboard: Callable[[str], bool] | None = None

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
    def list_catalog(self) -> Callable[[], Downloadable] | None:
        return self.runtime.list_catalog

    @list_catalog.setter
    def list_catalog(self, value: Callable[[], Downloadable] | None) -> None:
        self.runtime.list_catalog = value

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

    @contextmanager
    def _state_change(self) -> Iterator[None]:
        """Lines written inside go to the transcript in fullscreen, even while
        a command's output fills the panel; then the header is refreshed."""
        self._recording = self.screen is not None
        try:
            yield
        finally:
            self._recording = False
            if self.on_state is not None:
                self.on_state()

    def note(self, text: str) -> None:
        """Information: indented, dimmed."""
        if self._recording and self.screen is not None:
            self.screen.record("  " + output.literal(text) + "\n")
            return
        self.err.write(self._styled("  " + output.literal(text), "dim") + "\n")
        self.err.flush()

    def _warn(self, text: str) -> None:
        if self.screen is not None:
            line = "  " + output.literal(text) + "\n"
            if self._recording:
                self.screen.record(line, role="warning")
            else:
                self.screen.write(line, role="warning")
            return
        self.err.write(self._styled("  " + output.literal(text), "yellow") + "\n")
        self.err.flush()

    def _error(self, text: str) -> None:
        if self.screen is not None:
            self.screen.write(output.literal(text) + "\n", role="error")
            return
        self.err.write(self._styled("error: " + output.literal(text), "red") + "\n")
        self.err.flush()

    def _say(self, text: str, *, to_err: bool = False) -> None:
        if self._recording and self.screen is not None:
            self.screen.record(output.literal(text) + "\n")
            return
        stream = self.err if to_err else self.out
        stream.write(output.literal(text) + "\n")
        stream.flush()

    def attach_screen(self, screen: ReplScreen) -> None:
        """Route interactive output through the fullscreen application's active view."""
        self.screen = screen
        self.out = self.err = TranscriptWriter(screen)
        self.enhanced = True
        self.console = None
        self.progress = ScreenProgress(screen)
        profile_for = self.profile_for or (
            lambda model: resolve(model, backend=self.backend_kind, database={})
        )
        self.pick_model = lambda rows: screen.choose_model(rows, self.state.model, profile_for)
        self.choose_session = screen.choose_session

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
                self._replay(self.screen)
            self.note(f"resumed “{self.resumed.title}” ({self.resumed.id}) · /history")
        for note in self.startup_notes:
            self.note(note)
        if not self.state.agent:
            # Plain chat cannot see files; say so, or a small model claims it can.
            self.note("File access is off · enable with /tools read")
        self.runtime.warm()  # while the first message is typed

    def _replay(self, screen: ReplScreen) -> None:
        """A resumed session's questions, answers and tool activity, drawn
        as they were during the turns (tool outputs again behind Ctrl+O)."""
        for kind, text, data in display_timeline(self.state.history):
            if kind == "user":
                screen.write_user(text)
            elif kind == "assistant":
                screen.write_answer(text, complete=True)
            elif kind == "no_reply":
                self.note("[no saved reply]")
            elif kind == "tool_call":
                self.agent_event(AgentEvent("tool_call", text, data))
            elif kind == "tool_result":
                self.agent_event(AgentEvent("tool_result", text, data))
        self._calls.clear()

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
            if starts_command(line, single_line=self.enhanced):
                return self._command(trimmed) != "exit"
            if self.screen is not None:
                self.screen.write_user(line)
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
        elif cmd == "/tools" and (not arg or known_profile(arg) or arg == "ask"):
            self._tools(arg)
        elif cmd == "/lang":
            with self._state_change():
                self.runtime.set_language(
                    normalize(arg) if arg not in ("", "auto", "off") else None
                )
                shown = NAMES.get(st.language or "", st.language) or "auto (the model mirrors you)"
                self._say(f"reply language: {shown}", to_err=True)
                if self.on_language is not None:
                    self.on_language(st.language)
            self.runtime.warm()  # the system message names the reply language
        elif cmd == "/thinking" and arg in ("on", "off"):
            with self._state_change():
                self.runtime.set_show_thinking(arg == "on")
                self._say(f"thinking: {'shown' if st.show_thinking else 'hidden'}", to_err=True)
        elif cmd == "/clear":
            with self._state_change():
                self.runtime.clear()
                if self.screen is not None:
                    self.screen.clear_transcript()
                self._say("history cleared", to_err=True)
        elif cmd == "/copy":
            self._copy(arg.strip())
        elif cmd == "/sessions":
            return self._sessions(arg.strip())
        elif cmd == "/new" and not arg:
            st = self.state
            self.relaunch = Relaunch(None, model=st.model, tools=st.tools, cwd=st.cwd)
            return "exit"
        elif cmd == "/voice":
            self._voice(arg.strip())
        elif cmd == "/compact" and arg in ("", "trim"):
            self._compact(trim=arg == "trim")
        else:
            known = cmd in COMMANDS
            what = "incomplete or invalid" if known else "unknown command"
            hint = f" (/help {cmd[1:]})" if known else suggest_command(cmd)
            self._error(f"{what}: {line}{hint}")
        return None

    def _voice(self, model: str) -> None:
        """/voice [ID]: record in the fullscreen chat; ID picks the speech model."""
        if self.start_voice is None:
            self._error("voice input needs the fullscreen chat (not --plain-repl)")
            return
        if model:
            self.voice_model = model
        self.start_voice()

    def voice_check(self) -> None:
        """Before the microphone opens: the console must transcribe (xllama
        /health ``capabilities.transcriptions``; a server that does not report
        capabilities is tried)."""
        reported = backend_mod.from_health(self._speech.server_info())
        if reported is not None and "transcriptions" not in reported:
            raise XlrError(
                "This console does not transcribe speech (no 'transcriptions' capability)."
            )

    def transcribe(self, wav: bytes) -> str:
        """A recorded clip as text, in the reply language when one is set."""
        model = self.voice_model or model_choice.transcription_model(
            self.list_models() if self.list_models is not None else []
        )
        if model is None:
            raise XlrError(model_choice.NO_TRANSCRIPTION_MODEL)
        self.voice_model = model
        return self._speech.transcribe(wav, model=model, language=self.state.language)

    def _sessions(self, arg: str) -> str | None:
        """/sessions [ID]: "exit" with ``relaunch`` set when one was chosen."""
        if self.list_sessions is None:
            self._error("sessions are not available here")
            return None
        try:
            sessions = self.list_sessions()
        except XlrError as exc:
            self._error(str(exc))
            return None
        current = self.session.id if self.session is not None else None
        if arg:
            matches = [s for s in sessions if s.id == arg] or [
                s for s in sessions if s.id.startswith(arg)
            ]
            if len(matches) != 1:
                what = "no session" if not matches else f"{len(matches)} sessions"
                self._error(f"{what} matching {arg} (/sessions lists them)")
                return None
            chosen: str | None = matches[0].id
        elif not sessions:
            self._say("No saved sessions.")
            return None
        elif self.choose_session is None:
            for item in sorted(sessions, key=lambda s: s.updated, reverse=True)[:20]:
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item.updated))
                mark = "  [this chat]" if item.id == current else ""
                self._say(f"{item.id}  {when}  {item.title}{mark}")
            self._say("Open one with /sessions ID.")
            return None
        else:
            chosen = self.choose_session(sessions, current, self._delete_saved)
        if chosen is None:
            return None
        if chosen == current:
            self._say("That is this chat's session.")
            return None
        self.relaunch = Relaunch(chosen)
        return "exit"

    def _delete_saved(self, item: SessionInfo) -> str | None:
        if self.delete_session is None:
            return "deleting is off"
        try:
            self.delete_session(item.id)
        except XlrError as exc:
            return str(exc)
        return None

    def _copy(self, arg: str) -> None:
        """/copy [N]: an answer to the clipboard, through the terminal."""
        try:
            back = int(arg) if arg else 1
        except ValueError:
            back = 0
        if back < 1:
            self._error("usage: /copy [N] (N = 1 for the last answer)")
            return
        answers = [answer for _q, answer in display_exchanges(self.state.history) if answer]
        if back > len(answers):
            self._say("No answer to copy." if not answers else f"Only {len(answers)} answers.")
            return
        text = answers[-back]
        if len(text) > clipboard.LIMIT:
            self._error(f"the answer is too long to copy ({len(text)} characters)")
            return
        if self.clipboard is None or not self.clipboard(text):
            self._error("no terminal to copy through")
            return
        which = "the last answer" if back == 1 else f"answer {back} from the end"
        self._say(f"copied {which} ({len(text)} characters) through the terminal")

    @property
    def writes_allowed(self) -> bool:
        return self.accept_edits or (
            self._edit_folder is not None and self._edit_folder == str(self.state.cwd)
        )

    def _tools(self, profile: str) -> None:
        if not profile:
            if self.pick_tools is None:
                self._say(f"tools: {self.state.tools} · profiles: {', '.join(PROFILES)}")
                self._say("Workspace writes: " + ("allowed" if self.writes_allowed else "ask"))
                return
            selected = self.pick_tools(self.state.tools, self.writes_allowed, self.tool_profiles())
            if selected is None:
                return
            profile = selected
        if profile == "ask":
            if self.accept_edits and self.disable_launch_edits is not None:
                self.disable_launch_edits()
            self.accept_edits = False
            self._edit_folder = None
            with self._state_change():
                self._say("Workspace writes now ask for approval.")
            return
        chosen = self.select_tools(profile) if self.select_tools is not None else profile
        with self._state_change():
            self.runtime.set_tools(chosen)
            self._say(f"tools: {self.state.tools}", to_err=True)
        self.runtime.warm()  # other tool schemas, so another prompt opening

    def _approve_tool(self, request: ApprovalRequest) -> bool:
        # Only the executing permission engine marks eligible workspace writes.
        folder = request.write_workspace
        if folder is not None and self.state.cwd is not None and folder == str(self.state.cwd):
            if self._edit_folder == folder:
                return True
            if self.ask_write is not None:
                choice = self.ask_write(request)
                if choice == "session":
                    self._edit_folder = folder
                return choice in ("once", "session")
        return self.modal_approve(request) if self.modal_approve else False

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
        with self._state_change():
            self._say(f"model: {done.model}", to_err=True)
            for note in done.notes:
                self.note(note)
            for warning in done.warnings:
                self._warn(warning)
            if self.on_language is not None:
                self.on_language(self.state.language)
            if self.on_model is not None and done.model:
                try:
                    saved = self.on_model(done.model)
                except XlrError as exc:
                    self._warn(f"the default model was not saved: {exc}")
                else:
                    if saved:
                        self.note(saved)
        self.runtime.warm()  # last: the new model's system message and tools
        return True

    def _choose_model(self) -> None:
        """Bare /model: the picker in the full editor, else the list."""
        listed, note = self.runtime.model_choices()  # [] when nothing was listed
        if note:
            self.note(note)
        rows = model_choice.ordered(
            listed,
            current=self.state.model,
            default=self.default_model() if self.default_model is not None else None,
        )
        if not rows:
            self._say(f"model: {self.state.model or 'console default'} (no list from the backend)")
            return
        if self.pick_model is not None:
            chosen = self.pick_model(rows)
            if chosen is not None and chosen != self.state.model:
                self.switch_model(chosen)
            return
        for line in model_choice.row_lines(rows, current=self.state.model):
            self._say(line)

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

    def cache_share(self) -> int | None:
        """Percent of the last request's prompt the backend reused, if reported."""
        return _cache_reuse(self.last_usage[1] if self.last_usage else {})

    def shell_notice(self) -> str | None:
        """``shell unconfined`` (or ``refused``) when this session's
        ``run_shell`` runs without a sandbox where its commands run (the
        daemon, for an attached session); None when confined or not offered."""
        shell = self.runtime.shell_confinement()
        if shell is None or shell.confined:
            return None
        return "shell refused" if shell.refused else "shell unconfined"

    def status_details(self) -> tuple[str, ...]:
        """Session metadata for the line editor."""
        st = self.state
        used, reported = self.context_tokens()
        parts = [f"tools {st.tools}", f"ctx {'' if reported else '~'}{used}/{st.n_ctx}"]
        if (shell := self.shell_notice()) is not None:
            parts.append(shell)
        usage = self.last_usage[1] if self.last_usage else {}
        if (share := _cache_reuse(usage)) is not None:
            parts.append(f"cache {share}%")
        parts.append("saved" if self.session else "not saved")
        return tuple(parts)

    def status_line(self) -> str:
        model = self.state.model or "console default"
        model = model if len(model) <= 32 else model[:31] + "…"
        return " · ".join((model, *self.status_details()))

    def _footer(self, usage: dict[str, int]) -> None:
        """Show reply duration, with token statistics in the line editor."""
        if not self.enhanced or self.last_seconds is None:
            return
        duration = f"{self.last_seconds:.1f} s"
        if self.screen is not None:
            self.screen.write(duration + "\n", role="metadata")
            self.fresh_model = False
            return
        parts = [duration]
        if usage.get("completion_tokens"):
            parts.append(f"{usage['completion_tokens']} tokens")
        if (share := _cache_reuse(usage)) is not None:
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
        if st.history:
            parts = breakdown(st.history)
            shown = " · ".join(f"{name} ~{count}" for name, count in parts.items() if count)
            self._say(f"History by part (estimate): {shown}")
        if st.cwd is not None:
            self._say(f"Workspace: {output.literal(str(st.cwd))}")
        self._say(f"Show thinking: {'on' if st.show_thinking else 'off'}")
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
        if (share := _cache_reuse(usage)) is not None:
            counts += f" · cache reuse {share}%"
        self._say(f"Last turn ({model or 'console default'}, backend-reported tokens): {counts}")

    def _compact(self, *, trim: bool) -> None:
        self.runtime.check_current()
        if not trim:
            self._say("summarizing older turns…", to_err=True)
        try:
            done = self.runtime.compact(trim=trim)
        except NotCompacted as exc:
            self._say(f"not compacted: {exc}", to_err=True)
            self.runtime.warm()  # a summary request may have taken the cached prompt
            return
        if done.summary is not None:
            self._say("Summary written by the model, in place of the older turns:", to_err=True)
            self._say(done.summary, to_err=True)
        elif not trim:
            self._say(
                "messages kept as they are; "
                "only old environment blocks (date, folder) were removed",
                to_err=True,
            )
        self._say(f"history: {done.before} → {done.after}", to_err=True)
        self.runtime.warm()  # another history, so another prompt

    def _note_if_full(self) -> None:
        """Say once when older turns start being left out of requests."""
        if self.runtime.newly_full():
            st = self.state
            self._warn(
                f"the history no longer fits {st.n_ctx} tokens, so older turns are left out "
                "of requests; /compact summarizes them"
            )

    def _turn(self, line: str) -> None:
        self._calls.clear()  # a call left without an output belongs to no later one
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

    def _queue_status(self, ahead: int) -> None:
        """A daemon turn waiting for the console: a status line while it waits
        (the fullscreen status, else one dim line each time it changes)."""
        if self.screen is not None:
            self.screen.phase(
                render.queue_label(ahead)
                if ahead
                else f"Waiting for {output.literal(self.state.model or 'console default')}…"
            )
        elif ahead:
            self._close_progress()
            render.print_event(AgentEvent("queue", "", {"ahead": ahead}), literal=True)

    def agent_event(self, event: AgentEvent) -> None:
        if event.kind == "queue":
            self._queue_status(int(event.data.get("ahead") or 0))
            return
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
                if event.kind == "tool_call":
                    self._calls.append(formatted[1])
                elif event.kind == "tool_result":
                    call = self._calls.popleft() if self._calls else ""
                    self.screen.keep_output(call, event.message)
                if event.kind in {"tool_call", "tool_result"}:
                    self.screen.write(text, role="tool")
                elif event.kind == "denied":
                    self.screen.write(text, role="error")
                elif event.kind in {"warning", "retry"}:
                    self.screen.write(text, role="warning")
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
                approve=self._approve_tool if self.modal_approve is not None else None,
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

# SPDX-License-Identifier: MIT
"""The interactive chat's single screen, including turn-time questions and pickers."""

from __future__ import annotations

import asyncio
import logging
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from types import FrameType
from typing import TypeVar

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import FormattedText, fragment_list_width
from prompt_toolkit.history import History, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import SearchToolbar

from xllama_remote.api.errors import XlrError
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui.clipboard import osc52
from xllama_remote.ui.command_panel import CommandResultPanel
from xllama_remote.ui.commands import starts_command
from xllama_remote.ui.dialogs import confirmation_layout, output_viewer_layout
from xllama_remote.ui.model_picker import ModelDetails, model_picker_layout
from xllama_remote.ui.output import literal, use_color
from xllama_remote.ui.prompt import SlashCompleter, bind_editor_keys
from xllama_remote.ui.session_picker import session_picker_layout
from xllama_remote.ui.tool_picker import tools_layout, trust_layout
from xllama_remote.ui.transcript import Transcript, WriteRole
from xllama_remote.ui.voice import VoiceInput

T = TypeVar("T")
OUTPUTS_KEPT = 50
log = logging.getLogger(__name__)


def _single_line(text: str) -> str:
    return " ".join(literal(text).split())


def _clip(text: str, width: int) -> str:
    """Elide at terminal cell boundaries, including double-width characters."""
    if width <= 0:
        return ""
    if get_cwidth(text) <= width:
        return text
    cells = 0
    for index, char in enumerate(text):
        cells += get_cwidth(char)
        if cells >= width:
            return text[:index] + "…"
    return text


def _add_fields(line: FormattedText, width: int, fields: Sequence[str]) -> FormattedText:
    room = width - fragment_list_width(line)
    for field in fields:
        value = _single_line(field)
        size = get_cwidth(value) + 3
        if value and size <= room:
            line.extend([("", " · "), ("", value)])
            room -= size
    return line


@dataclass(frozen=True)
class ChatHeader:
    model: str
    backend: str = ""
    profile: str = "chat only"
    notices: tuple[str, ...] = ()

    def render(self, width: int) -> FormattedText:
        margin = " " if width >= 4 else ""
        space = width - 2 * len(margin)
        model = _single_line(self.model)
        profile = _single_line(self.profile)
        profile_width = get_cwidth(profile) + 3
        if space <= profile_width:
            return FormattedText([("class:header.model", _clip(model, width))])

        model = _clip(model, space - profile_width)
        line = FormattedText([("", margin), ("class:header.model", model)])
        backend_room = space - get_cwidth(model) - profile_width - 3
        backend = _single_line(self.backend)
        if backend_room >= min(4, get_cwidth(backend)):
            line = _add_fields(line, width, [_clip(backend, backend_room)])
        line = _add_fields(line, width, [profile])

        if self.notices:
            notices = " · ".join(self.notices)
            if fragment_list_width(line) + 3 + get_cwidth(notices) <= width:
                return _add_fields(line, width, [notices])
            line.append(("", "\n" + margin + _clip(notices, space)))
        return line


class FullscreenChat:
    def __init__(
        self,
        header: Callable[[], ChatHeader | str],
        models: Callable[[], Sequence[str]],
        *,
        history: History | None = None,
        info: Callable[[], Sequence[str]] = tuple,
        voice: VoiceInput | None = None,
    ) -> None:
        # Ctrl+G and /voice: record, transcribe on the console, into the draft.
        self._voice = voice
        self._info = info  # context and cache, shown in the idle status line
        self._transcript = Transcript()
        self._result = CommandResultPanel()
        self._state_lock = threading.Lock()
        self._busy = False
        self._stopping = False
        self._phase = ""
        self._command = ""
        self._started = 0.0
        self._closed = False
        self._dismiss: Callable[[], None] | None = None
        # One modal at a time: a second approval waits for the first to close.
        self._modal_lock = threading.Lock()
        self.error_hint = ""  # " · details in <log file>", set by the session
        # Whole tool outputs (call line, text) for Ctrl+O; the transcript shows a few lines.
        self._outputs: deque[tuple[str, str]] = deque(maxlen=OUTPUTS_KEPT)
        self._submit: Callable[[str], None]
        self._interrupt: Callable[[], None]

        self._completer = SlashCompleter(models)
        self._draft = Buffer(
            multiline=True,
            history=history if history is not None else InMemoryHistory(),
            completer=self._completer,
            complete_while_typing=Condition(lambda: starts_command(self._draft.text)),
            enable_history_search=Condition(lambda: not starts_command(self._draft.text)),
        )
        # Ctrl+F: find in the conversation (the toolbar below searches drafts).
        self._finding = False
        self._find_result = ""
        self._find = Buffer(multiline=False, on_text_changed=lambda _b: self._find_step(0))
        finder = Window(
            BufferControl(
                buffer=self._find,
                input_processors=[BeforeInput("Find › ", style="class:prompt")],
            ),
            height=1,
            wrap_lines=False,
        )
        self._finder = finder
        search = SearchToolbar()
        editor = BufferControl(
            buffer=self._draft,
            search_buffer_control=search.control,
            preview_search=True,
        )

        def heading() -> FormattedText:
            info = header()
            if isinstance(info, str):
                info = ChatHeader(info)
            return info.render(get_app().output.get_size().columns)

        def prefix(line: int, wrap: int) -> FormattedText:
            width = get_app().output.get_size().columns
            prompt = "Draft › " if self._busy else "xlr › "
            if width < 20:
                prompt = "› " if width > 2 else ""
            if line or wrap:
                prompt = " " * get_cwidth(prompt)
            return FormattedText([("class:prompt", prompt)])

        self._layout = Layout(
            FloatContainer(
                HSplit(
                    [
                        ConditionalContainer(
                            Window(
                                FormattedTextControl(heading),
                                height=Dimension(min=1, max=2),
                                dont_extend_height=True,
                                wrap_lines=False,
                            ),
                            filter=Condition(lambda: get_app().output.get_size().rows >= 4),
                        ),
                        Window(self._transcript),
                        ConditionalContainer(
                            Window(height=1, char="─", style="dim"),
                            filter=Condition(lambda: get_app().output.get_size().rows >= 12),
                        ),
                        self._result.container,
                        ConditionalContainer(finder, filter=Condition(lambda: self._finding)),
                        Window(
                            editor,
                            height=lambda: Dimension(
                                min=1, max=max(1, min(6, get_app().output.get_size().rows // 3))
                            ),
                            dont_extend_height=True,
                            wrap_lines=True,
                            get_line_prefix=prefix,
                        ),
                        search,
                        ConditionalContainer(
                            Window(
                                FormattedTextControl(
                                    lambda: self._status(get_app().output.get_size().columns)
                                ),
                                height=1,
                            ),
                            filter=Condition(lambda: get_app().output.get_size().rows >= 2),
                        ),
                    ]
                ),
                floats=[Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=6))],
            ),
            focused_element=editor,
        )
        self._app: Application[None] = Application(
            layout=self._layout,
            full_screen=True,
            key_bindings=self._keys(),
            mouse_support=True,
            color_depth=None if use_color() else ColorDepth.DEPTH_1_BIT,
            style=Style.from_dict(
                {
                    "header.model": "bold fg:ansicyan",
                    "prompt": "bold fg:ansicyan",
                    "activity": "bold fg:ansicyan",
                    "user": "bold fg:ansicyan",
                    "assistant": "bold",
                    "system": "italic",
                    "metadata": "dim",
                    "tool": "bold fg:ansiyellow",
                    "warning": "bold fg:ansiyellow",
                    "error": "bold fg:ansired",
                    "thinking": "italic",
                    "partial": "bold italic",
                    "find-match": "reverse",
                }
            ),
        )
        # Alt+Y is Esc then y. Esc alone (deny, close) waits this long for a
        # second key, not prompt_toolkit's default second.
        self._app.timeoutlen = 0.15
        # A lone Esc byte is held this long to tell it from an escape sequence
        # (arrow keys), which a terminal sends in one write: 0.5 s by default.
        self._app.ttimeoutlen = 0.05

    def _visible_page(self) -> Transcript:
        return self._result.page if self._result.visible else self._transcript

    def _voice_status(self, width: int) -> FormattedText | None:
        voice = self._voice
        if voice is None or voice.state == "idle":
            return None
        seconds = int(voice.elapsed)
        if voice.state == "recording":
            line = FormattedText(
                [
                    ("class:error", "● "),
                    ("class:activity", f"Recording {seconds // 60}:{seconds % 60:02d} / 0:30"),
                ]
            )
            return _add_fields(line, width, ["Enter stops", "Esc discards"])
        frame = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(voice.elapsed * 8) % 10]
        return FormattedText(
            [("class:activity", f"{frame} Transcribing on the console…"), ("", f" {seconds}s")]
        )

    def _status(self, width: int) -> FormattedText:
        scrolled = self._transcript.top is not None
        if (voice_line := self._voice_status(width)) is not None:
            return voice_line
        with self._state_lock:
            if self._busy:
                elapsed = time.monotonic() - self._started
                frame = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(elapsed * 8) % 10]
                phase = _single_line(self._phase) or "Working"
                if self._command:
                    phase = f"Running {self._command}"
                elif self._stopping:
                    phase = "Stopping…"
                timer = f"{int(elapsed)}s"
                room = width - get_cwidth(timer) - 3
                if room < 1:
                    return FormattedText([("class:activity", _clip(timer, width))])
                hints = []
                if not self._command and not self._stopping:
                    hints.append("Ctrl+C stops" if width >= 40 else "^C stop")
                if scrolled:
                    hints.append("End latest")
                # Retain the main action on a phone-sized screen even when the
                # phase contains a long model name. Leave room for its first word.
                if hints and room >= get_cwidth(hints[0]) + 12:
                    room -= get_cwidth(hints[0]) + 3
                line = FormattedText(
                    [("class:activity", f"{frame} {_clip(phase, room)}"), ("", f" {timer}")]
                )
                return _add_fields(line, width, hints)
        if self._finding:
            first = self._find_result or "type to find"
            hints = ["Enter/↑ older", "↓ newer", "Esc closes"]
        elif self._result.visible:
            first, hints = "Esc closes result", ["Enter sends"]
            if self._result.page.overflows:
                hints.insert(0, "PgUp/PgDn scroll")
        elif scrolled:
            first, hints = "End latest", ["PgUp/PgDn scroll"]
        else:
            first, hints = "Enter sends", ["/help", "Alt+Enter new line", "PgUp scrolls"]
            if self._voice is not None:
                hints.insert(1, "Ctrl+G voice")
            if self._outputs:
                hints.insert(1, "Ctrl+O tool output")
            hints[:0] = [str(item) for item in self._info()]
        return _add_fields(FormattedText([("", _clip(first, width))]), width, hints)

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        editing = has_focus(self._draft)
        recording = Condition(lambda: self._voice is not None and self._voice.state == "recording")

        @keys.add("c-g", filter=editing & recording, eager=True)
        @keys.add("enter", filter=editing & recording, eager=True)
        def stop_recording(_event: KeyPressEvent) -> None:
            self._finish_voice()

        @keys.add("escape", filter=editing & recording, eager=True)
        def discard_recording(_event: KeyPressEvent) -> None:
            if self._voice is not None:
                self._voice.cancel()

        @keys.add(
            "c-g",
            filter=editing
            & ~recording
            & Condition(lambda: self._voice is not None and not self._busy),
        )
        def start_recording(_event: KeyPressEvent) -> None:
            self._begin_voice()

        @keys.add("enter", filter=editing & ~recording, eager=True)
        def send(_event: KeyPressEvent) -> None:
            line = self._draft.text
            if not line.strip():
                return
            with self._state_lock:
                if self._busy or self._closed:
                    return
                self._busy = True
                self._stopping = False
                self._command = literal(line.strip().split()[0]) if starts_command(line) else ""
                self._phase = "Working"
                self._started = time.monotonic()
            self._draft.reset(append_to_history=True)
            self._result.dismiss()
            if not self._command:
                self._transcript.top = None
            self._submit(line)

        bind_editor_keys(keys, self._completer, editing)

        @keys.add(
            "escape", filter=editing & Condition(lambda: self._result.visible and not self._busy)
        )
        def close_result(_event: KeyPressEvent) -> None:
            self._result.dismiss()

        @keys.add("pageup", filter=editing)
        def previous(_event: KeyPressEvent) -> None:
            page = self._visible_page()
            page.scroll(-page.page_size)

        @keys.add("pagedown", filter=editing)
        def following(_event: KeyPressEvent) -> None:
            page = self._visible_page()
            page.scroll(page.page_size)

        @keys.add(
            "end",
            filter=editing
            & Condition(
                lambda: self._visible_page().top is not None and self._visible_page().overflows
            ),
        )
        def latest(_event: KeyPressEvent) -> None:
            self._visible_page().top = None

        @keys.add("c-c", filter=editing, eager=True)
        @keys.add("<sigint>", filter=editing, eager=True)
        def interrupt(_event: KeyPressEvent) -> None:
            if self._voice is not None and self._voice.state == "recording":
                self._voice.cancel()
            elif self._busy:
                self._cancel_turn()
            elif self._draft.text:
                self._draft.reset()
            else:
                self.stop()

        @keys.add("c-d", filter=editing & Condition(lambda: not self._draft.text), eager=True)
        def quit_chat(_event: KeyPressEvent) -> None:
            if self._busy:
                self._cancel_turn()
            self.stop()

        overflowing = Condition(lambda: self._transcript.overflows)
        empty_draft = Condition(lambda: not self._draft.text)

        @keys.add("home", filter=editing & empty_draft & overflowing)
        def oldest(_event: KeyPressEvent) -> None:
            self._visible_page().to_start()

        @keys.add("c-up", filter=editing)
        def line_up(_event: KeyPressEvent) -> None:
            self._visible_page().scroll(-1)

        @keys.add("c-down", filter=editing)
        def line_down(_event: KeyPressEvent) -> None:
            self._visible_page().scroll(1)

        @keys.add("c-x", "c-e", filter=editing & Condition(lambda: not self._busy))
        def external_editor(_event: KeyPressEvent) -> None:
            # $VISUAL or $EDITOR on the draft; the chat comes back when it exits.
            self._draft.open_in_editor()

        @keys.add("c-f", filter=editing)
        def find(event: KeyPressEvent) -> None:
            self._finding = True
            self._find_result = ""
            event.app.layout.focus(self._finder)
            if self._find.text:
                self._find_step(0)

        finding = has_focus(self._find)

        @keys.add("enter", filter=finding, eager=True)
        @keys.add("up", filter=finding)
        @keys.add("c-f", filter=finding)
        def find_older(_event: KeyPressEvent) -> None:
            self._find_step(-1)

        @keys.add("down", filter=finding)
        def find_newer(_event: KeyPressEvent) -> None:
            self._find_step(1)

        @keys.add("escape", filter=finding, eager=True)
        @keys.add("c-c", filter=finding, eager=True)
        def end_find(event: KeyPressEvent) -> None:
            self._finding = False
            self._transcript.end_find()
            event.app.layout.focus(self._draft)

        @keys.add("c-o", filter=editing & Condition(lambda: bool(self._outputs)))
        def show_outputs(_event: KeyPressEvent) -> None:
            self._open_outputs()

        @keys.add("c-z", filter=editing)
        def suspend(event: KeyPressEvent) -> None:
            event.app.suspend_to_background()

        return keys

    def _open_outputs(self) -> None:
        """On the UI thread. A worker's modal (an approval) may replace the
        viewer; closing the viewer then leaves that modal in place."""
        with self._state_lock:
            outputs = list(self._outputs)
        if not outputs or self._app.layout is not self._layout:
            return
        viewer: Layout

        def close() -> None:
            if self._app.layout is viewer:
                self._app.layout = self._layout
            self._app.invalidate()

        viewer = output_viewer_layout(outputs, close)
        self._app.layout = viewer

    def _find_step(self, step: int) -> None:
        position, total = self._transcript.find(self._find.text, step)
        if not self._find.text:
            self._find_result = ""
        elif total:
            self._find_result = f"{position}/{total}"
        else:
            self._find_result = "no match"

    def copy(self, text: str) -> bool:
        """Ask the terminal to put ``text`` on the clipboard (OSC 52)."""

        def send() -> None:
            self._app.output.write_raw(osc52(text))
            self._app.output.flush()

        with self._state_lock:
            return not self._closed and self._post(send)

    def keep_output(self, call: str, text: str) -> None:
        """A tool's whole output, for Ctrl+O."""
        with self._state_lock:
            self._outputs.append((literal(call), literal(text)))

    def _cancel_turn(self) -> None:
        if not self._command:
            with self._state_lock:
                self._stopping = True
            self._interrupt()

    def _post(self, callback: Callable[[], None]) -> bool:
        loop = self._app.loop
        if loop is None:
            return False
        try:
            loop.call_soon_threadsafe(callback)
        except RuntimeError:
            if not loop.is_closed():
                raise
            return False
        return True

    def _redraw(self) -> None:
        # Send invalidations to the UI thread. During shutdown the application
        # can drop its loop between invalidate()'s internal checks on a worker.
        with self._state_lock:
            if not self._closed:
                self._post(self._app.invalidate)

    async def _animate(self) -> None:
        while True:
            await asyncio.sleep(0.125)
            voice = self._voice
            if voice is not None and voice.state == "recording" and voice.full:
                self._finish_voice()  # the console's 30 s
            if self._busy or (voice is not None and voice.state != "idle"):
                self._app.invalidate()

    def start_voice(self) -> None:
        """/voice, from the turn worker: start recording on the UI thread."""
        self._post(self._begin_voice)

    def _begin_voice(self) -> None:
        voice = self._voice
        if voice is None:
            return
        try:
            voice.start()
        except XlrError as exc:
            self._transcript.write(f"{literal(str(exc))}\n", role="error")
        self._app.invalidate()

    def _finish_voice(self) -> None:
        """Stop recording; the console's text arrives in the draft from a worker."""
        voice = self._voice
        if voice is None:
            return

        def work() -> None:
            try:
                text = voice.finish()
            except XlrError as exc:
                message = f"voice: {exc}"
                self._post(lambda: self.write(literal(message) + "\n", role="error"))
                return
            self._post(lambda: self._dictated(text))

        threading.Thread(target=work, name="xlr-voice", daemon=True).start()
        self._app.invalidate()

    def _dictated(self, text: str) -> None:
        if not text:
            self._transcript.write("voice: no speech heard\n", role="warning")
        else:
            draft = self._draft.text
            self._draft.insert_text(
                text if not draft or draft.endswith((" ", "\n")) else " " + text
            )
        self._app.invalidate()

    def run(self, submit: Callable[[str], None], interrupt: Callable[[], None]) -> None:
        self._submit, self._interrupt = submit, interrupt
        termination_signal: int | None = None

        def ready() -> None:
            asyncio.get_running_loop().set_exception_handler(self._ui_error)
            self._app.create_background_task(self._animate())
            if self._closed or termination_signal is not None:
                self._exit_app()

        def terminate(signum: int, _frame: FrameType | None) -> None:
            # Let prompt_toolkit finish the active paint and restore its terminal.
            nonlocal termination_signal
            termination_signal = signum
            self._post(self._exit_app)

        main_thread = threading.current_thread() is threading.main_thread()
        old_handler = signal.signal(signal.SIGTERM, terminate) if main_thread else None
        try:
            self._app.run(pre_run=ready, set_exception_handler=False)
        except EOFError:
            pass
        finally:
            self._close()
            if old_handler is not None:
                signal.signal(signal.SIGTERM, old_handler)
        if termination_signal is not None:
            raise SystemExit(128 + termination_signal)

    def _ui_error(self, _loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        """A bug in a key handler or a paint: log it, name it, keep the chat.

        prompt_toolkit's own handler prints the traceback over the screen and
        waits for Enter; the chat would be unusable and the text lost."""
        exc = context.get("exception")
        log.error(
            "unexpected error in the chat: %s",
            context.get("message"),
            exc_info=exc if isinstance(exc, BaseException) else None,
        )
        if isinstance(exc, BaseException):
            name = type(exc).__name__
            text = f"{name}: {exc}" if str(exc) else name
        else:
            text = str(context.get("message") or "unexpected error")
        self._transcript.write(f"{literal(text)}{self.error_hint}\n", role="error")
        self._app.invalidate()

    def record(self, text: str, *, role: WriteRole = "system") -> None:
        """Into the conversation even during a command: a change of model,
        tools or language stays visible after the command's panel closes."""
        self._transcript.write(text, role=role)
        self._redraw()

    def write(self, text: str, *, role: WriteRole = "system") -> None:
        with self._state_lock:
            if self._command:
                self._result.write(text, role)
            else:
                self._transcript.write(text, role=role)
        self._redraw()

    def clear_transcript(self) -> None:
        with self._state_lock:
            self._outputs.clear()
        self._transcript.clear()
        self._redraw()

    def write_answer(self, text: str, *, complete: bool = True) -> None:
        self._transcript.write_answer(text, complete=complete)
        self._redraw()

    def write_user(self, text: str) -> None:
        self._transcript.write_user(text)
        self._redraw()

    def preview(self, text: str) -> None:
        self._transcript.preview(text)
        self._redraw()

    def phase(self, text: str) -> None:
        with self._state_lock:
            self._phase = literal(text)
        self._redraw()

    def finish(self) -> None:
        self._transcript.preview("")
        with self._state_lock:
            self._busy = False
            self._command = ""
            self._phase = ""
        self._redraw()

    def _close(self) -> None:
        if self._voice is not None:
            self._voice.cancel()  # the microphone closes with the chat
        with self._state_lock:
            self._closed = True
            if self._dismiss is not None:
                self._dismiss()
                self._dismiss = None

    def _exit_app(self) -> None:
        if self._app.is_running and not self._app.is_done:
            self._app.exit()

    def stop(self) -> None:
        self._close()
        self._post(self._exit_app)

    def _modal(
        self,
        make: Callable[[Callable[[T], None]], Layout],
        cancel: T,
        jobs: SimpleQueue[Callable[[], None] | None] | None = None,
    ) -> T:
        """Called by a worker. Only the UI thread changes focus or handles a reply."""
        answer: Future[T] = Future()

        def close(result: T) -> None:
            with self._state_lock:
                if answer.done():
                    return
                self._app.layout = self._layout
                self._dismiss = None
                answer.set_result(result)
            self._redraw()

        def open_modal() -> None:
            if answer.done():
                return
            try:
                self._app.layout = make(close)
            except Exception as exc:
                with self._state_lock:
                    if not answer.done():
                        self._dismiss = None
                        answer.set_exception(exc)
            self._redraw()

        with self._modal_lock:
            with self._state_lock:
                if self._closed or self._dismiss is not None or not self._post(open_modal):
                    return cancel
                self._dismiss = lambda: answer.set_result(cancel)
            if jobs is not None:
                # Wake the worker either for a selected model's detail probe or
                # when the modal closes. Only this worker uses the backend client.
                answer.add_done_callback(lambda _answer: jobs.put(None))
                while not answer.done():
                    job = jobs.get()
                    if job is not None and not answer.done():
                        job()
            return answer.result()

    def choose_model(
        self,
        rows: Sequence[ModelChoice],
        current: str | None,
        profile_for: Callable[[str], ModelProfile],
    ) -> str | None:
        if not rows:
            return None

        details = ModelDetails(profile_for, self._redraw)

        def picker(close: Callable[[str | None], None]) -> Layout:
            return model_picker_layout(rows, current, details.summary, close, fill=True)

        return self._modal(picker, None, details.jobs)

    def choose_session(
        self,
        sessions: Sequence[SessionInfo],
        current: str | None,
        delete: Callable[[SessionInfo], str | None],
    ) -> str | None:
        """/sessions: the chosen session's id, or None."""

        def picker(close: Callable[[str | None], None]) -> Layout:
            return session_picker_layout(
                sessions,
                lambda item: close(item.id if item is not None else None),
                current=current,
                delete=delete,
                fill=True,
            )

        return self._modal(picker, None)

    def choose_tools(
        self, current: str, writes_allowed: bool, profiles: dict[str, tuple[str, ...]]
    ) -> str | None:
        def picker(close: Callable[[str | None], None]) -> Layout:
            return tools_layout(current, writes_allowed, profiles, close)

        return self._modal(picker, None)

    def choose_trust(self, cwd: Path, profile: str) -> str | None:
        def picker(close: Callable[[str | None], None]) -> Layout:
            return trust_layout(cwd, profile, close)

        return self._modal(picker, None)

    def approve_write(self, request: ApprovalRequest) -> str:
        def build(close: Callable[[str], None]) -> Layout:
            return confirmation_layout(
                request,
                lambda yes: close("once" if yes else "deny"),
                self._cancel_turn,
                lambda: close("session"),
            )

        return self._modal(build, "deny")

    def confirm(self, prompt: str | ApprovalRequest) -> bool:
        def approval(close: Callable[[bool], None]) -> Layout:
            return confirmation_layout(prompt, close, self._cancel_turn)

        return self._modal(approval, False)

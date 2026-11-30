# SPDX-License-Identifier: MIT
"""Role-aware transcript output and replaceable streamed replies."""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

from xllama_remote.api.client import RequestProgress
from xllama_remote.api.wire import StreamEvent
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui import output, render

if TYPE_CHECKING:
    from xllama_remote.ui.transcript import WriteRole


class ReplScreen(Protocol):
    def write(self, text: str, *, role: WriteRole = "system") -> None: ...
    def record(self, text: str, *, role: WriteRole = "system") -> None: ...
    def keep_output(self, call: str, text: str) -> None: ...
    def write_user(self, text: str) -> None: ...
    def write_answer(self, text: str, *, complete: bool = True) -> None: ...
    def clear_transcript(self) -> None: ...
    def preview(self, text: str) -> None: ...
    def phase(self, text: str) -> None: ...
    def choose_session(
        self,
        sessions: Sequence[SessionInfo],
        current: str | None,
        delete: Callable[[SessionInfo], str | None],
    ) -> str | None: ...
    def choose_model(
        self,
        rows: Sequence[ModelChoice],
        current: str | None,
        profile_for: Callable[[str], ModelProfile],
    ) -> str | None: ...


class TranscriptWriter(io.StringIO):
    """File-like destination for REPL text and Rich diagnostics."""

    def __init__(self, screen: ReplScreen) -> None:
        super().__init__()
        self.screen = screen

    def write(self, text: str) -> int:
        self.screen.write(output.literal(text))
        return len(text)


class ScreenProgress:
    def __init__(self, screen: ReplScreen) -> None:
        self.screen = screen

    def update(self, event: RequestProgress) -> None:
        self.screen.phase(render.progress_label(event))

    def close(self) -> None:
        self.screen.phase("")


class ScreenStream:
    """Each inference request has its own preview and reasoning-tag parser."""

    def __init__(self, screen: ReplScreen, *, show_thinking: bool) -> None:
        self.screen = screen
        self.show_thinking = show_thinking
        self.splitter = ThinkSplitter()
        self.answer = ""
        self.thinking_midline = False

    def feed(self, event: StreamEvent) -> None:
        if event.reasoning:
            self._show(True, event.reasoning)
        for thinking, text in self.splitter.feed(event.text):
            self._show(thinking, text)

    def _show(self, thinking: bool, text: str) -> None:
        shown = output.literal(text)
        if not shown:
            return
        if thinking:
            self.screen.phase("Thinking…")
            if self.show_thinking:
                self.screen.write(shown, role="thinking")
                self.thinking_midline = not shown.endswith("\n")
        else:
            self._end_reasoning()
            self.answer += shown
            self.screen.phase("Generating…")
            self.screen.preview(self.answer)

    def _end_reasoning(self) -> None:
        if self.thinking_midline:
            self.screen.write("\n", role="thinking")
            self.thinking_midline = False

    def pause(self) -> None:
        self._end_reasoning()
        self.screen.preview("")

    def finish(self, *, complete: bool) -> None:
        for thinking, text in self.splitter.flush():
            self._show(thinking, text)
        self._end_reasoning()
        if self.answer or complete:
            self.screen.write_answer(self.answer, complete=complete)
        else:
            self.screen.preview("")

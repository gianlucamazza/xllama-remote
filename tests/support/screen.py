"""A screen that records what the REPL writes, for tests without a terminal."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import ModelProfile
from xllama_remote.ui.transcript import WriteRole


class Screen:
    def __init__(self) -> None:
        self.transcript = ""
        self.previews: list[str] = []
        self.phases: list[str] = []

        self.roles: list[str] = []
        self.recorded: list[str] = []
        self.outputs: list[tuple[str, str]] = []
        self.next_session: str | None = None

    def write(self, text: str, *, role: WriteRole = "system") -> None:
        self.transcript += text
        self.roles.append(role)

    def record(self, text: str, *, role: WriteRole = "system") -> None:
        self.transcript += text
        self.roles.append(role)
        self.recorded.append(text)

    def keep_output(self, call: str, text: str) -> None:
        self.outputs.append((call, text))

    def write_user(self, text: str) -> None:
        self.transcript += text + "\n"
        self.roles.append("user")

    def write_answer(self, text: str, *, complete: bool = True) -> None:
        self.previews.append("")
        self.transcript += text + "\n"
        self.roles.append("assistant" if complete else "partial")

    def clear_transcript(self) -> None:
        self.transcript = ""
        self.roles.clear()
        self.previews.clear()

    def preview(self, text: str) -> None:
        self.previews.append(text)

    def phase(self, text: str) -> None:
        self.phases.append(text)

    def choose_session(self, sessions, current, delete):
        self.session_choice = (sessions, current, delete)
        return self.next_session

    def choose_model(
        self,
        rows: Sequence[ModelChoice],
        current: str | None,
        profile_for: Callable[[str], ModelProfile] | None,
    ) -> str | None:
        return next(row.id for row in rows if row.on_backend and row.id != current)

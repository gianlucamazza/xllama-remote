# SPDX-License-Identifier: MIT
"""Terminal editor for the interactive REPL."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.enums import DEFAULT_BUFFER
from prompt_toolkit.filters import Condition, Filter, has_focus
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.key_binding.bindings.completion import generate_completions
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style

from xllama_remote.harness.language import NAMES
from xllama_remote.harness.tools.registry import ALIASES, PROFILES
from xllama_remote.ui.repl import ALIASES as COMMAND_ALIASES
from xllama_remote.ui.repl import COMMANDS

SLASH = re.compile(r"[ \t]*(/[a-z-]*)(?:[ \t]+(\S*))?")


class SlashCompleter(Completer):
    def __init__(self, models: Callable[[], Sequence[str]]) -> None:
        self.models = models

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        if not document.is_cursor_at_the_end:
            return
        match = SLASH.fullmatch(document.text)
        if not match:
            return
        command, argument = match.groups()
        if argument is None:
            for name, (_, description, _group) in COMMANDS.items():
                if name.startswith(command):
                    yield Completion(name, start_position=-len(command), display_meta=description)
            return
        command = COMMAND_ALIASES.get(command, command)  # /m <Tab> completes like /model
        choices: Sequence[str]
        if command == "/model":
            choices = self.models()
        else:
            choices = {
                "/tools": (*PROFILES, *ALIASES),
                "/lang": (*NAMES, "auto", "system"),
                "/compact": ("trim",),
                "/thinking": ("on", "off"),
            }.get(command, ())
        for choice in choices:
            if choice.startswith(argument) and choice.isprintable():
                yield Completion(choice, start_position=-len(argument))


def starts_command(text: str) -> bool:
    """The menu opens by itself only for slash commands, never inside a prompt."""
    return text.lstrip().startswith("/") and "\n" not in text


def bind_editor_keys(keys: KeyBindings, completer: SlashCompleter, editing: Filter) -> None:
    """Tab completes a slash command and Alt+Enter adds a line in either editor."""

    @keys.add("tab", filter=editing, eager=True)
    def complete(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        if buffer.complete_state is None:
            matches = list(
                completer.get_completions(buffer.document, CompleteEvent(completion_requested=True))
            )
            if len(matches) == 1:
                buffer.apply_completion(matches[0])
                return
        generate_completions(event)

    @keys.add("escape", "enter", filter=editing)
    def insert_line(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")


def prompt_session(
    *,
    models: Callable[[], Sequence[str]] = tuple,
    color: bool = True,
    toolbar: Callable[[], str] | None = None,
) -> PromptSession[str]:
    keys = KeyBindings()
    completer = SlashCompleter(models)

    bind_editor_keys(keys, completer, has_focus(DEFAULT_BUFFER))

    @keys.add("c-c", filter=has_focus(DEFAULT_BUFFER), eager=True)
    def discard_draft(event: KeyPressEvent) -> None:
        if event.current_buffer.text:
            event.current_buffer.reset()
        else:
            event.app.exit(exception=KeyboardInterrupt())

    session: PromptSession[str] = PromptSession(
        history=InMemoryHistory(),
        completer=completer,
        # prompt_toolkit turns completion-while-typing off while prefix history
        # search is on, so the two take turns: the menu for "/…", Up searches
        # history for anything else (Ctrl+R works either way).
        complete_while_typing=Condition(lambda: starts_command(session.default_buffer.text)),
        bottom_toolbar=(lambda: f" {toolbar()} ") if toolbar is not None else None,
        style=Style.from_dict({"bottom-toolbar": "noreverse bg:default fg:ansibrightblack"}),
        enable_history_search=Condition(lambda: not starts_command(session.default_buffer.text)),
        key_bindings=keys,
        color_depth=None if color else ColorDepth.DEPTH_1_BIT,
    )
    return session

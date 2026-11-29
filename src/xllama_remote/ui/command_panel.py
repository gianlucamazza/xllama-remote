# SPDX-License-Identifier: MIT
"""Temporary, pageable output for a fullscreen slash command."""

from __future__ import annotations

from prompt_toolkit.application import get_app
from prompt_toolkit.filters import Condition
from prompt_toolkit.layout import ConditionalContainer, Window

from xllama_remote.ui.transcript import Transcript, WriteRole


class CommandResultPanel:
    def __init__(self) -> None:
        self.page = Transcript()
        self.page.top = 0
        self.visible = False
        self._window = Window(self.page, height=self._height)
        self.container = ConditionalContainer(self._window, filter=Condition(lambda: self.visible))

    def _height(self) -> int:
        size = get_app().output.get_size()
        return min(size.rows // 3, self.page.row_count(size.columns))

    def write(self, text: str, role: WriteRole) -> None:
        if text:
            self.page.write(text, role="command" if role == "system" else role)
            self.visible = True

    def dismiss(self) -> None:
        # The editor thread replaces the page between turns. The turn worker only writes.
        if self.visible:
            self.visible = False
            self.page = Transcript()
            self.page.top = 0
            self._window.content = self.page

# SPDX-License-Identifier: MIT
"""A bug in a fullscreen turn is shown by name and logged with its traceback."""

from __future__ import annotations

import io
import logging
import threading
from contextlib import nullcontext
from typing import Any

import pytest

from xllama_remote.ui import fullscreen_session


class FakeScreen:
    def __init__(self, **_kw: Any) -> None:
        self.lines: list[tuple[str, str]] = []
        self.finished = threading.Event()

    def write(self, text: str, role: str = "") -> None:
        self.lines.append((role, text))

    def finish(self) -> None:
        self.finished.set()

    def stop(self) -> None:
        pass

    choose_trust = choose_tools = approve_write = confirm = stop

    def run(self, submit: Any, _interrupt: Any) -> None:
        submit("hello")
        assert self.finished.wait(5)


class FakeRepl:
    cancel = None
    err = io.StringIO()

    def attach_screen(self, screen: FakeScreen) -> None:
        self.screen = screen

    def startup(self) -> None:
        pass

    def process_line(self, _line: str) -> bool:
        raise KeyError("model")


def test_a_bug_in_a_turn_is_named_and_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    screens: list[FakeScreen] = []

    def make(**kw: Any) -> FakeScreen:
        screens.append(FakeScreen(**kw))
        return screens[-1]

    monkeypatch.setattr(fullscreen_session, "FullscreenChat", make)
    monkeypatch.setattr(fullscreen_session, "chat_header", lambda _repl: "title")
    monkeypatch.setattr(fullscreen_session.output, "diagnostics_to", lambda _err: nullcontext())
    with caplog.at_level(logging.ERROR, logger="xllama_remote.ui.fullscreen_session"):
        fullscreen_session.run_fullscreen(FakeRepl(), lambda: [])  # type: ignore[arg-type]
    assert screens[0].lines == [("error", "KeyError: 'model'\n")]
    assert caplog.records and caplog.records[0].exc_info is not None

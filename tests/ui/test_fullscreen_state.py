# SPDX-License-Identifier: MIT
"""Fullscreen robustness: state changes stay in the transcript, UI bugs keep the
chat alive, warnings keep their colour, Esc answers at once, modals queue."""

from __future__ import annotations

import io
import logging
import threading

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent, merge_key_bindings
from prompt_toolkit.output import DummyOutput
from tests.conftest import BASE_URL
from tests.support.screen import Screen
from tests.support.wait import until

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.ui import render
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.transcript import Transcript


def _text(page: Transcript, width: int = 100) -> str:
    content = page.create_content(width, 200)
    return "\n".join(
        "".join(piece[1] for piece in content.get_line(i)) for i in range(content.line_count)
    )


def _repl(client: XllamaClient, screen: Screen) -> Repl:
    repl = Repl(
        client,
        ReplState(model="current"),
        out=io.StringIO(),
        err=io.StringIO(),
        session=None,
        agent_factory=lambda _: pytest.fail("unexpected inference"),
    )
    repl.list_models = lambda: [ModelInfo("current"), ModelInfo("new")]
    repl.attach_screen(screen)
    return repl


def test_state_changes_are_recorded_and_refresh_the_header() -> None:
    screen = Screen()
    refreshed = []
    with XllamaClient(BASE_URL) as client:
        repl = _repl(client, screen)
        repl.on_state = lambda: refreshed.append(repl.state.model)
        repl.on_model = lambda model: f"default model for profile xbox: {model}"
        repl.process_line("/model new")
        repl.process_line("/thinking on")
        repl.process_line("/status")
    recorded = "".join(screen.recorded)
    assert "model: new" in recorded and "default model for profile xbox: new" in recorded
    assert "thinking: shown" in recorded
    # A lookup is not a change: it stays in the command panel.
    assert "Model: new" in screen.transcript and "Model: new" not in recorded
    assert refreshed == ["new", "new"]


def test_warnings_keep_their_role() -> None:
    screen = Screen()
    with XllamaClient(BASE_URL) as client:
        repl = _repl(client, screen)
        repl.agent_event(AgentEvent("retry", "backend busy, retrying", {}))
        repl.agent_event(AgentEvent("warning", "no answer: the model returned an empty reply", {}))
        repl._warn("plain warning")
    assert screen.roles == ["warning", "warning", "warning"]


def test_unconfined_sandbox_warning_is_shown_in_the_transcript() -> None:
    """The attached TUI draws the turn warning, not only the daemon's stderr."""
    notice = (
        "shell commands run without an OS sandbox (no bwrap); "
        'set [agent] sandbox = "off" to silence this or "bwrap" to require it.'
    )
    screen = Screen()
    with XllamaClient(BASE_URL) as client:
        repl = _repl(client, screen)
        repl.agent_event(AgentEvent("warning", notice, {}))
    assert "without an OS sandbox" in screen.transcript
    assert screen.roles == ["warning"]


def test_queue_status_line_shows_and_clears() -> None:
    screen = Screen()
    with XllamaClient(BASE_URL) as client:
        repl = _repl(client, screen)
        repl.agent_event(AgentEvent("queue", "", {"ahead": 2}))
        repl.agent_event(AgentEvent("queue", "", {"ahead": 1}))
        assert screen.phases[-1] == "waiting for the console · 1 ahead"
        repl.agent_event(AgentEvent("queue", "", {"ahead": 0}))
    assert screen.phases == [
        "waiting for the console · 2 ahead",
        "waiting for the console · 1 ahead",
        "Waiting for current…",  # cleared: back to the turn's own status
    ]
    assert screen.transcript == ""  # a status, not a line of the conversation
    # Without the fullscreen: one dim line each time the place changes, none on admission.
    queued = AgentEvent("queue", "", {"ahead": 2})
    assert render.format_event(queued, None) == ("dim", "· waiting for the console · 2 ahead")
    assert render.format_event(AgentEvent("queue", "", {"ahead": 0}), None) is None


def test_record_reaches_the_transcript_during_a_command() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        chat._command = "/model"
        chat.write("Model details\n")
        chat.record("model: new\n")
        chat.record("  careful\n", role="warning")
    assert "Model details" in _text(chat._result.page)
    shown = _text(chat._transcript)
    assert "model: new" in shown and "Warning" in shown and "Model details" not in shown
    assert chat._app.timeoutlen <= 0.2 and chat._app.ttimeoutlen <= 0.1


def test_a_bug_in_a_key_handler_is_shown_and_the_chat_stays(
    caplog: pytest.LogCaptureFixture,
) -> None:
    keys = KeyBindings()

    @keys.add("c-t")
    def broken(_event: KeyPressEvent) -> None:
        raise KeyError("model")

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        chat.error_hint = " · details in ~/log"
        app_keys = chat._app.key_bindings
        assert app_keys is not None
        chat._app.key_bindings = merge_key_bindings([app_keys, keys])
        inp.send_text("\x14")
        sent = []

        def submit(text: str) -> None:
            sent.append(text)
            chat.finish()
            chat.stop()

        def later() -> None:
            # Once the broken key's error is in the transcript, the chat is still up.
            until(lambda: "KeyError" in _text(chat._transcript))
            inp.send_text("still here\r")

        threading.Thread(target=later, daemon=True).start()
        with caplog.at_level(logging.ERROR, logger="xllama_remote.ui.fullscreen"):
            chat.run(submit, lambda: None)
    assert sent == ["still here"]
    assert "KeyError: 'model' · details in ~/log" in _text(chat._transcript)
    assert any(r.exc_info for r in caplog.records)


def test_a_second_modal_waits_instead_of_being_denied() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        answers: list[bool] = []
        chat._modal_lock.acquire()  # a first approval is open
        worker = threading.Thread(target=lambda: answers.append(chat.confirm("run it?")))
        worker.start()
        worker.join(0.3)
        assert worker.is_alive() and not answers  # waiting, not refused
        chat._close()
        chat._modal_lock.release()
        worker.join(5)
    assert answers == [False]

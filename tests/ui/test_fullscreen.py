# SPDX-License-Identifier: MIT
from __future__ import annotations

import asyncio
import threading

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import resolve
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.transcript import Transcript


def test_the_transcript_uses_its_whole_width_where_rich_sees_a_legacy_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rich takes a column off a legacy Windows console; the chat's layout
    console never writes to one, so it keeps the window's width (#175)."""
    import rich.console

    monkeypatch.setattr(rich.console, "detect_legacy_windows", lambda: True)
    monkeypatch.setenv("LINES", "24")  # with a known height Rich takes the column off
    transcript = Transcript()
    transcript.write("abcdef", role="plain")
    page = transcript.create_content(3, 5)
    rows = ["".join(piece[1] for piece in page.get_line(i)) for i in range(page.line_count)]
    assert rows[-2:] == ["abc", "def"]


def test_transcript_wrap_scroll_and_provisional_output() -> None:
    transcript = Transcript()
    transcript.write("a\nb\nc\nd\n", role="plain")

    def visible(width: int) -> list[str]:
        page = transcript.create_content(width, 3)
        return ["".join(piece[1] for piece in page.get_line(i)) for i in range(page.line_count)]

    transcript.preview("試ab")
    assert visible(3)[-2:] == ["試a", "b"]
    transcript.top = 1
    assert visible(3) == ["b", "c", "d"]
    transcript.preview("discarded")
    transcript.preview("")
    transcript.write("final\n", role="plain")
    assert visible(3) == ["b", "c", "d"]
    transcript.scroll(-1)
    assert visible(3) == ["a", "b", "c"]
    transcript.top = None
    assert visible(9) == ["c", "d", "final"]


def test_editor_history_completion_paste_and_busy_draft() -> None:
    submissions = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        inp.send_text("/he\t\r\x1b[200~multi\n  line\x1b[201~\x1b\rfinal\r")
        inp.send_text("draft\r\x03\r")

        # After a submit the editor reloads its history asynchronously: keys
        # that browse it go once that load is done, not after a fixed delay
        # (under a loaded test run 50 ms was not always enough).
        pending: list[str] = []
        # The tasks already given a callback, held so that a new task can never
        # take a freed one's id (a set of ids did, and the keys never went).
        hooked: list[object] = []

        def after_render(_app: object) -> None:
            # A submit cancels the load and the next render starts a new one
            # (BufferControl.create_content); send when that load is done,
            # whether it already is or not.
            task = chat._draft._load_history_task
            if not pending or task is None or any(t is task for t in hooked):
                return
            hooked.append(task)
            task.add_done_callback(lambda _done: inp.send_text(pending.pop(0)))

        def submit(text: str) -> None:
            submissions.append(text)
            if len(submissions) == 3:
                pending.append("\x1b[A\r")
            if len(submissions) == 4:
                pending.append("\x12multi\r\r\x04")
            if len(submissions) != 2:
                chat.finish()

        interrupts = []

        def interrupt() -> None:
            interrupts.append(True)
            chat.finish()

        chat._app.after_render += after_render
        chat.run(submit, interrupt)
    assert interrupts == [True]
    assert submissions == [
        "/help",
        "multi\n  line\nfinal",
        "draft",
        "draft",
        "multi\n  line\nfinal",
    ]


@pytest.mark.parametrize(
    ("keys", "expected", "cancelled"),
    [("y\r", False, False), ("\x1by", True, False), ("\x03", False, True), ("stop", False, False)],
)
def test_worker_approval_restores_draft_or_wakes_on_exit(
    keys: str,
    expected: bool,
    cancelled: bool,
) -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        results = []
        interrupts = []
        opened = False

        def on_render(_app: object) -> None:
            nonlocal opened
            if chat._app.layout is not chat._layout and not opened:
                opened = True
                if keys == "stop":
                    chat.stop()
                else:
                    inp.send_text(keys)

        def worker() -> None:
            results.append(chat.confirm("Allow run_shell?\n" + "command " * 40))
            chat.finish()
            chat.stop()

        background = threading.Thread(target=worker)
        chat._app.after_render += on_render
        inp.send_text("start\rdraft")

        def submit(_line: str) -> None:
            background.start()

        chat.run(submit, lambda: interrupts.append(True))
        background.join(timeout=2)
    assert opened and results == [expected]
    assert bool(interrupts) == cancelled
    assert chat._draft.text == "draft"
    assert not chat.confirm("already closed")


def test_model_picker_filters_in_running_chat() -> None:
    rows = [ModelChoice(name, None, False, True, True) for name in ("first", "second")]
    results = []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        opened = False

        def on_render(_app: object) -> None:
            nonlocal opened
            if chat._app.layout is not chat._layout and not opened:
                opened = True
                inp.send_text("sec\r")

        def worker() -> None:
            results.append(
                chat.choose_model(
                    rows, "first", lambda m: resolve(m, backend="openai", database={})
                )
            )
            chat.stop()

        thread = threading.Thread(target=worker)
        inp.send_text("/model\r")
        chat._app.after_render += on_render
        chat.run(lambda _line: thread.start(), lambda: None)
        thread.join(timeout=2)
    assert results == ["second"]


def test_picker_closes_while_detail_probe_is_running_on_the_turn_worker() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        row = ModelChoice("first", None, False, True, True)
        editor_restored = threading.Event()
        probe_started = threading.Event()
        responsive = []
        chosen = []
        probe_threads = []

        def probe(name: str):
            probe_threads.append(threading.current_thread())
            probe_started.set()
            inp.send_text("\x03")  # Cancel the modal while the backend probe is pending.
            responsive.append(editor_restored.wait(2))
            return resolve(name, backend="openai", database={})

        def worker() -> None:
            chosen.append(chat.choose_model([row], None, probe))
            chat.stop()

        def after_render(_app: object) -> None:
            if probe_started.is_set() and chat._app.layout is chat._layout:
                editor_restored.set()

        thread = threading.Thread(target=worker)

        def submit(_line: str) -> None:
            asyncio.get_running_loop().call_later(4, chat.stop)
            thread.start()

        chat._app.after_render += after_render
        inp.send_text("/model\r")
        chat.run(submit, lambda: None)
        thread.join(2)
    assert chosen == [None]
    assert responsive == [True]
    assert probe_threads == [thread]

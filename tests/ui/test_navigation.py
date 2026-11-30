# SPDX-License-Identifier: MIT
"""Finding, scrolling, copying and remembering drafts in the terminal chat."""

from __future__ import annotations

import base64
import io
import stat
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from tests.conftest import BASE_URL

from xllama_remote.api.client import XllamaClient
from xllama_remote.ui import history as history_mod
from xllama_remote.ui.clipboard import osc52
from xllama_remote.ui.fullscreen import FullscreenChat
from xllama_remote.ui.fullscreen_session import chat_info
from xllama_remote.ui.repl import Repl, ReplState
from xllama_remote.ui.transcript import Transcript


def _until(condition: Callable[[], object], timeout: float = 10.0) -> bool:
    """Wait for ``condition`` instead of a fixed sleep: keys reach the app
    when its loop runs, which a loaded test machine delays."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _status(chat: FullscreenChat, width: int = 160) -> str:
    return "".join(f[1] for f in chat._status(width))


def test_find_steps_through_matches_and_marks_the_row() -> None:
    page = Transcript()
    page.write("".join(f"line {i}{' needle' if i % 10 == 0 else ''}\n" for i in range(50)))
    page.create_content(40, 5)
    assert page.find("NEEDLE", 0) == (5, 5)  # the newest, case-insensitive
    assert page.find("needle", -1) == (4, 5)
    assert page.find("needle", -1) == (3, 5)
    assert page.find("needle", 1) == (4, 5)
    content = page.create_content(40, 5)
    marked = [
        "".join(f[1] for f in content.get_line(i))
        for i in range(content.line_count)
        if any("find-match" in f[0] for f in content.get_line(i))
    ]
    assert marked == ["line 30 needle"]
    assert page.find("absent", 0) == (0, 0)
    page.end_find()
    content = page.create_content(40, 5)
    assert not any(
        "find-match" in f[0] for i in range(content.line_count) for f in content.get_line(i)
    )


def test_ctrl_f_finds_in_the_chat_and_esc_returns_to_the_draft() -> None:
    seen: dict[str, object] = {}
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple)
        chat._transcript.write("".join(f"row {i}\n" for i in range(80)) + "special row\n")
        chat._transcript.write("".join(f"row {i}\n" for i in range(80, 160)))

        def drive() -> None:
            _until(lambda: chat._app.is_running)
            inp.send_text("\x06")  # Ctrl+F
            _until(lambda: chat._finding)
            inp.send_text("special")
            _until(lambda: chat._find_result == "1/1")
            seen["result"] = chat._find_result
            seen["status"] = _status(chat)
            seen["top"] = chat._transcript.top
            inp.send_text("\x1b")
            _until(lambda: not chat._finding)
            seen["finding"] = chat._finding
            inp.send_text("typed\r")

        threading.Thread(target=drive, daemon=True).start()
        sent: list[str] = []

        def submit(line: str) -> None:
            sent.append(line)
            chat.finish()
            chat.stop()

        chat.run(submit, lambda: None)
    assert seen["result"] == "1/1" and "Esc closes" in str(seen["status"])
    assert isinstance(seen["top"], int) and seen["finding"] is False
    assert sent == ["typed"]


def test_home_and_ctrl_arrows_scroll_and_idle_status_shows_context() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        chat = FullscreenChat(lambda: "model", tuple, info=lambda: ("ctx 1.2k/8k", "cache 75%"))
        assert _status(chat).startswith("Enter sends · ctx 1.2k/8k · cache 75% · /help")
        chat._transcript.write("".join(f"row {i}\n" for i in range(100)))
        positions: list[int | None] = []

        def drive() -> None:
            # Home needs the transcript laid out once (it overflows only then).
            _until(lambda: chat._app.is_running and chat._transcript.overflows)
            inp.send_text("\x1b[H")  # Home
            _until(lambda: chat._transcript.top == 0)
            positions.append(chat._transcript.top)
            inp.send_text("\x1b[1;5B")  # Ctrl+Down
            _until(lambda: chat._transcript.top == 1)
            positions.append(chat._transcript.top)
            inp.send_text("\x04")

        threading.Thread(target=drive, daemon=True).start()
        chat.run(lambda _line: None, lambda: None)
    assert positions == [0, 1]


def _repl(answers: list[str], copied: list[str] | None) -> Repl:
    client = XllamaClient(BASE_URL)
    state = ReplState(model="m")
    for i, answer in enumerate(answers):
        state.history.append({"role": "user", "content": f"q{i}"})
        state.history.append({"role": "assistant", "content": answer})
    repl = Repl(
        client,
        state,
        out=io.StringIO(),
        err=io.StringIO(),
        session=None,
        agent_factory=lambda _: pytest.fail("unexpected inference"),
    )
    if copied is not None:
        repl.clipboard = lambda text: copied.append(text) or True
    return repl


def test_copy_sends_the_chosen_answer_through_the_terminal() -> None:
    copied: list[str] = []
    repl = _repl(["first", "second"], copied)
    repl.process_line("/copy")
    repl.process_line("/copy 2")
    repl.process_line("/copy 3")
    repl.process_line("/copy x")
    assert copied == ["second", "first"]
    out, err = repl.out.getvalue(), repl.err.getvalue()  # type: ignore[attr-defined]
    assert "copied the last answer (6 characters)" in out
    assert "answer 2 from the end" in out and "Only 2 answers." in out
    assert "usage: /copy [N]" in err
    nothing = _repl([], copied)
    nothing.process_line("/copy")
    assert "No answer to copy." in nothing.out.getvalue()  # type: ignore[attr-defined]
    no_terminal = _repl(["a"], None)
    no_terminal.process_line("/copy")
    assert "no terminal to copy through" in no_terminal.err.getvalue()  # type: ignore[attr-defined]
    payload = osc52("ciao ✓")
    assert payload.startswith("\x1b]52;c;") and payload.endswith("\x07")
    assert base64.b64decode(payload[7:-1]).decode() == "ciao ✓"


def test_chat_info_formats_context_and_cache() -> None:
    repl = _repl(["answer"], None)
    repl.state.n_ctx = 8192
    repl.runtime.note_context({"prompt_tokens": 1200, "completion_tokens": 34})
    repl.last_usage = ("m", {"prompt_tokens": 1200, "cached_tokens": 900})
    info = chat_info(repl)
    assert info[0] == "ctx 1.2k/8.2k"
    assert len(info) in (1, 2)


def test_drafts_are_kept_for_a_saved_chat_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(history_mod.draft_history(saved=False), InMemoryHistory)
    target = tmp_path / "state" / "history"
    kept = history_mod.draft_history(saved=True, path=target)
    assert isinstance(kept, FileHistory)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    monkeypatch.setattr(history_mod, "KEEP", 3)
    for text in ("a", "b", "c", "d", "e"):
        kept.store_string(text)
    reopened = history_mod.draft_history(saved=True, path=target)
    assert list(reopened.load_history_strings()) == ["e", "d", "c"]
    assert target.read_text().count("\n#") + target.read_text().startswith("#") <= 3
    # A path that cannot be used: drafts stay in memory.
    blocked = tmp_path / "file"
    blocked.write_text("")
    assert isinstance(
        history_mod.draft_history(saved=True, path=blocked / "history"), InMemoryHistory
    )

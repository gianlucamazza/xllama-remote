"""The REPL's alternate screen, and picker keys that arrive twice."""

from __future__ import annotations

import io

import pytest

from xllama_remote.ui.screen import ENTER, LEAVE, alternate_screen


def test_enters_and_always_leaves() -> None:
    out = io.StringIO()
    with alternate_screen(out, enabled=True):
        out.write("inside")
    assert out.getvalue() == ENTER + "inside" + LEAVE
    for error in (RuntimeError("boom"), KeyboardInterrupt()):
        out = io.StringIO()
        with pytest.raises(type(error)), alternate_screen(out, enabled=True):
            raise error
        assert out.getvalue() == ENTER + LEAVE


def test_disabled_writes_nothing() -> None:
    out = io.StringIO()
    with alternate_screen(out, enabled=False):
        pass
    assert out.getvalue() == ""


def test_sigterm_still_restores_the_screen() -> None:
    import os
    import signal

    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGTSTP)
    out = io.StringIO()
    with pytest.raises(SystemExit), alternate_screen(out, enabled=True):
        os.kill(os.getpid(), signal.SIGTERM)
    assert out.getvalue().endswith(LEAVE)
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGTSTP)) == before


def test_suspend_shows_the_normal_screen_and_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    from xllama_remote.ui import screen

    stopped: list[int] = []
    monkeypatch.setattr(screen.os, "kill", lambda _pid, signum: stopped.append(signum))
    out = io.StringIO()
    with alternate_screen(out, enabled=True):
        handler = signal.getsignal(signal.SIGTSTP)
        assert callable(handler)
        handler(signal.SIGTSTP, None)  # Ctrl+Z during a turn
        assert signal.getsignal(signal.SIGTSTP) is handler  # ready for the next one
    assert stopped == [signal.SIGTSTP]
    assert out.getvalue() == ENTER + LEAVE + ENTER + LEAVE


def test_picker_survives_a_second_cancel_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Esc then Ctrl+C: the pending Esc fired after Ctrl+C had exited, and the second
    exit raised 'Return value already set' in the event loop."""
    from prompt_toolkit.application import Application, create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from xllama_remote.ui.picker import pick

    calls_after_done: list[bool] = []
    original = Application.exit

    def spy(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        calls_after_done.append(self.is_done)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Application, "exit", spy)
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("\x1b\x03")
        chosen = pick(["a", "b"], label=str, details=str, search=str, header="h")
    assert chosen is None and calls_after_done == [False]  # exactly one exit, before done


def test_terminal_capabilities_have_one_definition(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from xllama_remote.ui import output

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    for name in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(sys, name, Tty())
    monkeypatch.setenv("TERM", "xterm-256color")
    assert output.can_ask() and output.interactive() and output.can_redraw(sys.stderr)
    monkeypatch.setenv("TERM", "dumb")
    assert output.can_ask() and not output.interactive() and not output.can_redraw(sys.stderr)
    monkeypatch.setattr(sys, "stdin", io.StringIO())  # piped input
    assert not output.can_ask() and not output.interactive()

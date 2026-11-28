"""The REPL's alternate screen, and picker keys that arrive twice."""

from __future__ import annotations

import io

import pytest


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

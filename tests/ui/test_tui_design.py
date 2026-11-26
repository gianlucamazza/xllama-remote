"""TUI layout: grouped help, aliases, suggestions, header, transient marks."""

from __future__ import annotations

import io

from xllama_remote.api.client import StreamEvent
from xllama_remote.ui import render
from xllama_remote.ui.repl import COMMANDS, Repl, ReplState, help_text


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _repl(lines: list[str], err: io.StringIO, out: io.StringIO | None = None) -> Repl:
    replies = iter(lines)
    return Repl(
        None,  # type: ignore[arg-type]
        ReplState(model="lfm25-8b-a1b", tools="none"),
        session=None,
        agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
        input_fn=lambda _p: next(replies),
        out=out or io.StringIO(),
        err=err,
    )


def test_help_is_grouped_and_has_one_exit_command() -> None:
    text = help_text()
    assert text.index("Conversation") < text.index("Model & tools") < text.index("Session")
    assert "/exit" in text and "/quit" not in text and "/quit" not in COMMANDS
    assert text.rstrip().splitlines()[-1].startswith("Keys:")


def test_help_for_one_command_accepts_aliases_and_suggests() -> None:
    assert help_text("model").startswith("/model ID switches")
    assert help_text("/models") == help_text("model")
    assert "did you mean /model?" in help_text("modle")


def test_aliases_and_suggestions_at_the_prompt() -> None:
    err, out = io.StringIO(), io.StringIO()
    repl = _repl(["/models", "/hsitory", "/quit"], err, out)
    repl.run()  # /quit still exits, though only /exit is listed
    assert "lfm25-8b-a1b" in out.getvalue() or "no list" in out.getvalue()  # /models = /model
    assert "unknown command: /hsitory (did you mean /history?)" in err.getvalue()


def test_header_is_one_line_then_the_notes() -> None:
    err = io.StringIO()
    repl = _repl(["/exit"], err)
    repl.where = "xbox"
    repl.startup_notes = ["model card doesn't list Italian; replies may drift"]
    repl.run()
    lines = err.getvalue().splitlines()
    assert lines[0].endswith("· lfm25-8b-a1b on xbox · /help") and lines[0].startswith("xlr ")
    assert lines[1] == "  model card doesn't list Italian; replies may drift"  # no colour: pipe


def test_thinking_mark_is_erased_on_a_terminal_and_plain_in_pipes() -> None:
    for err, transient in ((_Tty(), True), (io.StringIO(), False)):
        out = io.StringIO()
        stream = render.ReplStream(out, err, None, show_thinking=False)
        stream.feed(StreamEvent(text="<think>hmm</think>"))
        stream.feed(StreamEvent(text="answer"))
        stream.finish(complete=True)
        if transient:
            assert "thinking…" in err.getvalue() and "\r\x1b[2K" in err.getvalue()
        else:
            assert err.getvalue() == "(thinking…)\n"

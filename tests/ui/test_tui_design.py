"""TUI layout: grouped help, aliases, suggestions, header, transient marks."""

from __future__ import annotations

import io

from xllama_remote.api.wire import StreamEvent
from xllama_remote.ui import render
from xllama_remote.ui.commands import COMMANDS, help_text
from xllama_remote.ui.repl import Repl, ReplState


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
    asked: list[bool] = []
    repl.list_models = lambda: asked.append(True) or []  # /models must reach /model
    repl.run()  # /quit still exits, though only /exit is listed
    assert asked == [True] and "(no list from the backend)" in out.getvalue()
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


def test_alias_completes_arguments_like_its_command() -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from xllama_remote.ui.prompt import SlashCompleter

    completer = SlashCompleter(lambda: ["lfm25-350m", "llama32-3b"])
    found = [c.text for c in completer.get_completions(Document("/m l"), CompleteEvent())]
    assert found == ["lfm25-350m", "llama32-3b"]


def test_no_colour_terminal_gets_a_plain_transient_mark(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("NO_COLOR", "1")
    err = _Tty()
    stream = render.ReplStream(io.StringIO(), err, None, show_thinking=False)
    stream.feed(StreamEvent(text="<think>x</think>"))
    stream.feed(StreamEvent(text="ok"))
    stream.finish(complete=True)
    assert "\x1b[2m" not in err.getvalue() and "  thinking…" in err.getvalue()


def test_approval_shows_the_command_exactly_and_no_target_for_cwd(
    tmp_path,
    monkeypatch,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    import typer

    from xllama_remote.cli import agent, state
    from xllama_remote.harness.permissions import ApprovalRequest

    monkeypatch.setattr(state.output, "is_tty", lambda _s: True)
    monkeypatch.setattr(typer, "confirm", lambda *a, **k: False)
    ask = agent.repl_approver(tmp_path)
    assert ask is not None
    command = f"cd /tmp && rm -rf {tmp_path}/src"
    request = ApprovalRequest(tool="run_shell", target=str(tmp_path), summary=command)
    assert ask(request) is False
    shown = capsys.readouterr().err
    assert "? Allow run_shell\n" in shown and command in shown  # not shortened


def test_trust_prompt_survives_brackets_in_the_folder_name(
    tmp_path,
    monkeypatch,
    capsys,  # type: ignore[no-untyped-def]
) -> None:
    import typer

    from xllama_remote.cli import state, trust

    folder = tmp_path / "proj[dev] [bold]"
    folder.mkdir()
    monkeypatch.delenv("XLR_TRUST", raising=False)
    monkeypatch.setattr(state.output, "is_tty", lambda _s: True)
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: "no")
    assert trust.ensure_trust(folder, "read") == "none"
    assert "proj[dev] [bold]" in capsys.readouterr().err

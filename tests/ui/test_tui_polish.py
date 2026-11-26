"""Inline TUI details: tool event lines, status bar, footer, slash menu."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from xllama_remote.harness.agent import AgentEvent
from xllama_remote.ui import render
from xllama_remote.ui.prompt import starts_command
from xllama_remote.ui.repl import Repl, ReplState


def _repl(state: ReplState, err: io.StringIO, *, enhanced: bool = True) -> Repl:
    return Repl(
        None,  # type: ignore[arg-type]
        state,
        session=None,
        agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
        input_fn=lambda _p: "/exit",
        out=io.StringIO(),
        err=err,
        enhanced=enhanced,
    )


def test_paths_are_shown_relative_to_cwd_and_home(tmp_path: Path) -> None:
    text = f"{tmp_path}/src/app.py and {tmp_path} and {Path.home()}/.config"
    assert render.short_paths(text, tmp_path) == "src/app.py and . and ~/.config"


def test_tool_call_line_uses_the_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    event = AgentEvent(
        "tool_call",
        "ignored",
        {"tool": "grep", "args": {"pattern": "a b", "path": str(tmp_path / "src")}},
    )
    render.print_event(event, cwd=tmp_path)
    assert capsys.readouterr().err.strip() == '● grep pattern="a b" path=src'


def test_tool_result_shows_its_first_lines_indented(capsys: pytest.CaptureFixture[str]) -> None:
    render.print_event(AgentEvent("tool_result", "\n".join(f"l{i}" for i in range(7)), {}))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "  ⎿ l0" and lines[1] == "     l1" and lines[-1] == "     … 3 more lines"


def test_status_line_before_and_after_a_turn() -> None:
    state = ReplState(model="lfm25-8b-a1b", tools="read", n_ctx=8192)
    state.history = [{"role": "user", "content": "x" * 300}]
    repl = _repl(state, io.StringIO())
    assert repl.status_line().startswith("lfm25-8b-a1b · tools read · ctx ~")
    assert repl.status_line().endswith("not saved")
    usage = {"prompt_tokens": 1676, "completion_tokens": 166, "cached_tokens": 778}
    repl.last_usage = ("lfm25-8b-a1b", usage)
    line = repl.status_line()
    assert "ctx 1842/8192" in line and "cache 46%" in line


def test_footer_after_a_reply() -> None:
    err = io.StringIO()
    repl = _repl(ReplState(model="m"), err)
    repl.last_seconds = 2.34
    repl._footer({"prompt_tokens": 200, "completion_tokens": 40, "cached_tokens": 150})
    assert err.getvalue() == "  2.3 s · 40 tokens · prompt 200 (75% reused)\n"
    plain = io.StringIO()
    quiet = _repl(ReplState(model="m"), plain, enhanced=False)
    quiet.last_seconds = 1.0
    quiet._footer({"completion_tokens": 3})
    assert plain.getvalue() == ""  # scripts and --plain-repl keep their output


def test_slash_menu_opens_only_for_commands() -> None:
    assert starts_command("/st") and starts_command("  /model ")
    assert not starts_command("leggi /etc/hosts") and not starts_command("/x\nmore")


def test_menu_opens_while_typing_a_command_and_history_search_otherwise() -> None:
    import asyncio

    from xllama_remote.ui.prompt import prompt_session

    async def check() -> None:  # setting the text starts completion, which needs a loop
        session = prompt_session()
        buffer = session.default_buffer
        buffer.text = "/st"
        assert buffer.complete_while_typing()
        buffer.text = "leggi il file"
        assert not buffer.complete_while_typing()

    asyncio.run(check())


def test_a_long_path_is_shortened_before_it_is_cut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    deep = tmp_path / ("d" * 90) / "file.txt"
    render.print_event(
        AgentEvent("tool_call", "x", {"tool": "read_file", "args": {"path": str(deep)}}),
        cwd=tmp_path,
    )
    shown = capsys.readouterr().err.strip()
    assert shown.startswith("● read_file path=ddd") and str(tmp_path) not in shown

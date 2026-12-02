"""Inline TUI details: tool event lines, status bar, footer, slash menu."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from xllama_remote.harness.agent_types import AgentEvent
from xllama_remote.ui import render
from xllama_remote.ui.commands import starts_command
from xllama_remote.ui.repl import Repl, ReplState


def _repl(state: ReplState, err: io.StringIO, *, enhanced: bool = True) -> Repl:
    return Repl(
        None,
        state,
        session=None,
        agent_factory=lambda s: None,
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


def test_unconfined_sandbox_warning_is_a_yellow_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """xlr run and the line REPL print the same turn warning the TUI shows."""
    notice = (
        "shell commands run without an OS sandbox (no bwrap); "
        'set [agent] sandbox = "off" to silence this or "bwrap" to require it.'
    )
    event = AgentEvent("warning", notice)
    assert render.format_event(event, None) == ("yellow", f"! {notice}")
    render.print_event(event)
    assert "without an OS sandbox" in capsys.readouterr().err


def test_status_line_before_and_after_a_turn() -> None:
    state = ReplState(model="lfm25-8b-a1b", tools="read", n_ctx=8192)
    state.history = [{"role": "user", "content": "x" * 300}]
    repl = _repl(state, io.StringIO())
    assert repl.status_line().startswith("lfm25-8b-a1b · tools read · ctx ~")
    assert repl.status_line().endswith("not saved")
    usage = {"prompt_tokens": 1676, "completion_tokens": 166, "cached_tokens": 778}
    repl.last_usage = ("lfm25-8b-a1b", usage)
    repl.runtime.note_context(usage)  # what a completed turn does
    line = repl.status_line()
    assert "ctx 1842/8192" in line and "cache 46%" in line


@pytest.mark.parametrize("profile", ["none", "read", "edit", "shell", "web", "all", "auto"])
def test_fullscreen_header_names_the_active_profile(profile: str) -> None:
    from xllama_remote.ui.fullscreen_session import chat_header

    repl = _repl(ReplState(model="m", tools=profile), io.StringIO())
    expected = "all" if profile == "auto" else profile
    header = chat_header(repl)
    assert header.profile == ("chat only" if profile == "none" else f"tools: {expected}")
    assert header.notices == ("not saved",)


@pytest.mark.parametrize("used", [849, 850])
@pytest.mark.parametrize("reported", [False, True])
def test_fullscreen_context_threshold(
    used: int, reported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.ui.fullscreen_session import chat_header

    repl = _repl(ReplState(model="m", tools="none", n_ctx=1000), io.StringIO())
    monkeypatch.setattr(repl, "context_tokens", lambda: (used, reported))
    notices = chat_header(repl).notices
    context = "ctx 85%" if reported else "ctx ~85%"
    assert notices == ((context, "not saved") if used == 850 else ("not saved",))


def test_footer_after_a_reply() -> None:
    err = io.StringIO()
    repl = _repl(ReplState(model="m"), err)
    repl.last_seconds = 2.34
    repl._footer({"prompt_tokens": 200, "completion_tokens": 40, "cached_tokens": 150})
    assert err.getvalue() == "  2.3 s · 40 tokens · 75% of the prompt reused\n"
    plain = io.StringIO()
    quiet = _repl(ReplState(model="m"), plain, enhanced=False)
    quiet.last_seconds = 1.0
    quiet._footer({"completion_tokens": 3})
    assert plain.getvalue() == ""  # scripts and --plain-repl keep their output


def test_slash_menu_opens_only_for_commands() -> None:
    assert starts_command("/st") and starts_command("  /model ")
    assert not starts_command("leggi /etc/hosts")
    assert not starts_command("/x\nmore") and not starts_command("/x\rmore")


def test_menu_opens_while_typing_a_command_and_history_search_otherwise() -> None:
    import asyncio

    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from xllama_remote.ui.prompt import prompt_session

    async def check() -> None:  # setting the text starts completion, which needs a loop
        session = prompt_session()
        buffer = session.default_buffer
        buffer.text = "/st"
        assert buffer.complete_while_typing()
        buffer.text = "leggi il file"
        assert not buffer.complete_while_typing()

    # No terminal needed, on any OS (Windows has no console under CI).
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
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


def test_short_paths_only_replaces_whole_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A home that does not contain tmp_path (on Windows the temp folder is in it).
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "a"
    text = f"{root}b/x and {root}/y and /x{root}/z and {root}"
    assert render.short_paths(text, root) == f"{root}b/x and y and /x{root}/z and ."
    assert render.short_paths("/etc/hosts /usr/bin", Path("/")) == "/etc/hosts /usr/bin"


def test_context_is_the_last_request_not_the_sum_of_steps() -> None:
    from types import SimpleNamespace

    repl = _repl(ReplState(model="m", n_ctx=8192), io.StringIO())
    step_sum = {"prompt_tokens": 8000, "completion_tokens": 400}
    last = {"prompt_tokens": 2100, "completion_tokens": 120}
    result = SimpleNamespace(
        stopped="done", usage=step_sum, last_usage=last, model="m", messages=[], new_messages=[]
    )
    repl.runtime.note_context(result.last_usage)
    assert repl.context_tokens() == (2220, True)
    repl.context_reported = None  # e.g. after /compact or a turn that stopped early
    assert repl.context_tokens()[1] is False


def test_agent_result_carries_the_last_request_usage(tmp_path: Path) -> None:
    import json as _json

    import httpx
    import respx
    from tests.conftest import BASE_URL

    from xllama_remote.api.client import XllamaClient
    from xllama_remote.harness.agent import Agent
    from xllama_remote.harness.permissions import Permissions
    from xllama_remote.harness.tools import get_tools

    call = {"id": "c", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
    replies = [
        {
            "message": {"role": "assistant", "content": None, "tool_calls": [call]},
            "usage": {"prompt_tokens": 1000, "completion_tokens": 10},
        },
        {
            "message": {"role": "assistant", "content": "done"},
            "usage": {"prompt_tokens": 1100, "completion_tokens": 5},
        },
    ]
    with respx.mock:
        respx.post(f"{BASE_URL}/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    200, json={"choices": [{**r, "finish_reason": "stop"}], "usage": r["usage"]}
                )
                for r in replies
            ]
        )
        with XllamaClient(BASE_URL) as client:
            agent = Agent(client, tools=get_tools("read"), permissions=Permissions(cwd=tmp_path))
            result = agent.run("files?")
    assert result.usage["prompt_tokens"] == 2100  # summed: what the turn cost
    assert result.last_usage == {"prompt_tokens": 1100, "completion_tokens": 5}
    assert _json.dumps(result.last_usage)


def test_footer_after_a_model_switch_says_why_nothing_was_reused() -> None:
    err = io.StringIO()
    repl = _repl(ReplState(model="m"), err)
    repl.last_seconds, repl.fresh_model = 3.8, True
    repl._footer({"prompt_tokens": 900, "completion_tokens": 22, "cached_tokens": 0})
    repl._footer({"prompt_tokens": 950, "completion_tokens": 10, "cached_tokens": 0})
    first, second = err.getvalue().splitlines()
    assert first.endswith("new model, nothing cached yet")
    assert second.endswith("0% of the prompt reused")  # only the first reply after it


def test_session_write_consent_is_scoped_revocable_and_keeps_policy_checks(tmp_path: Path) -> None:
    from unittest.mock import Mock

    from xllama_remote.harness.permissions import Permissions

    repl = _repl(ReplState(model="m", cwd=tmp_path, tools="edit"), io.StringIO())
    choose = Mock(side_effect=["session", "deny"])
    repl.ask_write = choose
    repl.modal_approve = lambda _: False
    perms = Permissions(tmp_path, approve=repl._approve_tool, deny=["write_file:blocked.txt"])
    for name in ("a", "b", "c"):
        assert perms.check("write_file", "write", {"path": name}).allowed
    assert choose.call_count == 1
    for denied in (".git/config", "../outside", "blocked.txt"):
        assert not perms.check("write_file", "write", {"path": denied}).allowed
    assert not perms.check("run_shell", "exec", {"command": "pwd"}).allowed
    assert not perms.check("server.write_file", "mcp", {}).allowed
    other = _repl(ReplState(model="m", cwd=tmp_path, tools="edit"), io.StringIO())
    assert not other.writes_allowed
    assert repl.process_line("/tools ask") and not repl.writes_allowed
    assert not perms.check("write_file", "write", {"path": "d"}).allowed
    assert choose.call_count == 2

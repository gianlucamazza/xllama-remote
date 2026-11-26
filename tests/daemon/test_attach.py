# SPDX-License-Identifier: MIT
"""#43: the CLI attaches to a running daemon (REPL, xlr run, attach, --no-daemon)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.conftest import BASE_URL, cli_output  # noqa: E402
from tests.daemon.test_approvals import _propose  # noqa: E402
from tests.daemon.test_sessions import Console, _reply, _setup  # noqa: E402
from xllama_remote.cli import app  # noqa: E402
from xllama_remote.daemon import state as daemon_state  # noqa: E402
from xllama_remote.daemon.client import DaemonClient  # noqa: E402
from xllama_remote.daemon.service import Service  # noqa: E402
from xllama_remote.harness.sessions import SessionStore  # noqa: E402

ORIGIN = "http://xbox.invalid:11434"


@pytest.fixture
def console_api(configured_env: str) -> Any:
    """What the CLI itself asks the console: the model list and /health."""
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m"}]})
        )
        mock.get(f"{ORIGIN}/health").mock(
            return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
        )
        chat = mock.post(f"{BASE_URL}/chat/completions")
        yield chat


def _attach(
    tmp_path: Path, console: Console, monkeypatch: pytest.MonkeyPatch
) -> tuple[Service, SessionStore]:
    http, service, _, _ = _setup(tmp_path, console)
    # The CLI's own session store is the daemon's (conftest points both at tmp).
    store = SessionStore(tmp_path / "sessions")
    http.headers["x-xlr-client"] = "cli-test"
    monkeypatch.setattr(DaemonClient, "discover", classmethod(lambda cls, d=None: cls.over(http)))
    return service, store


def test_the_repl_attaches_and_chats_through_the_daemon(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, store = _attach(tmp_path, Console(lambda _r: _reply("ciao dal daemon")), monkeypatch)
    result = runner.invoke(app, ["--plain-repl", "-t", "none"], input="ciao\n/status\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "attached to the local daemon" in result.stderr
    assert "ciao dal daemon" in result.stdout
    assert not console_api.called  # the CLI never sent a chat request itself
    [info] = store.list()
    assert info.messages == 3  # environment, question, answer: saved by the daemon
    assert f"session {info.id}" in result.stderr
    assert service.sessions[info.id].runtime.state.tools == "none"


def test_an_attached_agent_turn_asks_here_and_runs_there(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typer

    from xllama_remote.ui import output

    work = tmp_path / "work"
    work.mkdir()
    replies = iter([_propose("write_file", {"path": "x.txt", "content": "hi"}), _reply("scritto")])
    _attach(tmp_path, Console(lambda _r: next(replies)), monkeypatch)
    monkeypatch.setattr(output, "can_ask", lambda: True)
    asked: list[str] = []

    def confirm(label: str, **_kw: Any) -> bool:
        asked.append(label)
        return True

    monkeypatch.setattr(typer, "confirm", confirm)
    monkeypatch.setattr("xllama_remote.cli.daemon.trust_mod.is_trusted", lambda *_a: True)
    result = runner.invoke(
        app, ["--plain-repl", "-t", "edit", "--cwd", str(work)], input="scrivi x.txt\n/exit\n"
    )
    assert result.exit_code == 0, cli_output(result)
    assert asked and "Allow write_file" in result.stderr
    assert (work / "x.txt").read_text() == "hi"
    assert "scritto" in result.stdout


def test_slash_commands_go_to_the_daemon(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, store = _attach(tmp_path, Console(lambda _r: _reply("ok")), monkeypatch)
    result = runner.invoke(
        app, ["--plain-repl", "-t", "none"], input="uno\n/clear\n/history\n/lang it\n/exit\n"
    )
    assert result.exit_code == 0, cli_output(result)
    assert "history cleared" in result.stderr and "No conversation history." in result.stdout
    [info] = store.list()
    assert store.load(info.id).messages == []
    assert service.sessions[info.id].runtime.state.language == "it"


def test_xlr_run_with_tools_goes_through_the_daemon_and_cleans_up(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("42\n")
    replies = iter([_propose("read_file", {"path": "notes.txt"}), _reply("dice 42")])
    _, store = _attach(tmp_path, Console(lambda _r: next(replies)), monkeypatch)
    result = runner.invoke(app, ["run", "--cwd", str(work), "-o", "json", "cosa dice notes.txt?"])
    assert result.exit_code == 0, cli_output(result)
    out = json.loads(result.stdout)
    assert out["final"] == "dice 42" and out["session"] is None
    assert store.list() == []  # no --save: the daemon's session was deleted
    assert not console_api.called


def test_no_daemon_refuses_a_session_the_daemon_has_open(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.create(model="lfm25-350m")
    running = daemon_state.DaemonState(
        pid=1, bind="127.0.0.1", port=8434, token_path="t", version="0", sessions=[session.id]
    )
    monkeypatch.setattr(daemon_state, "read", lambda directory=None: running)
    result = runner.invoke(
        app, ["sessions", "resume", session.id, "-t", "none", "--plain-repl", "--no-daemon"]
    )
    assert result.exit_code == 2
    assert "open in the running daemon" in cli_output(result)


def test_attach_needs_a_running_daemon(runner: CliRunner, configured_env: str) -> None:
    result = runner.invoke(app, ["attach"])
    assert result.exit_code == 2 and "No daemon is running" in cli_output(result)


def test_without_a_daemon_nothing_changes(
    tmp_path: Path, runner: CliRunner, console_api: Any
) -> None:
    console_api.mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "lfm25-350m",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "in-process"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )
    )
    result = runner.invoke(app, ["--plain-repl", "-t", "none"], input="ciao\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "attached" not in result.stderr and console_api.called


def test_without_a_terminal_an_attached_run_declines_with_that_reason(
    tmp_path: Path, runner: CliRunner, console_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    replies = iter([_propose("write_file", {"path": "x.txt", "content": "hi"}), _reply("no")])
    _attach(tmp_path, Console(lambda _r: next(replies)), monkeypatch)
    result = runner.invoke(app, ["run", "-t", "edit", "--cwd", str(work), "-o", "json", "w"])
    assert result.exit_code == 0, cli_output(result)
    tool = [m for m in json.loads(result.stdout)["messages"] if m["role"] == "tool"][0]
    assert "no interactive terminal" in tool["content"] and not (work / "x.txt").exists()

"""CLI help must state the LAN trust boundary and the Microsoft disclaimer."""

from __future__ import annotations

import click
from typer.testing import CliRunner

from tests.conftest import cli_output
from xllama_remote.cli import HELP_SECURITY, MICROSOFT_DISCLAIMER, app


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_help_states_unauthenticated_lan_and_microsoft_disclaimer(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    text = _flat(cli_output(result))
    assert HELP_SECURITY in text
    assert MICROSOFT_DISCLAIMER in text


def test_root_help_mentions_shell_completion(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    # Rich colours the help under GitHub Actions, splitting the option name with ANSI codes.
    text = _flat(click.unstyle(cli_output(result)))
    assert "--install-completion" in text
    assert "Shell completion: xlr --install-completion." in text

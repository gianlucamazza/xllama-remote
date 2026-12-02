# SPDX-License-Identifier: MIT
"""Shell completion answers for every shell the README names (#175):
``xlr --install-completion`` installs Typer's script, which calls ``xlr``
back with these variables; this is that call, on every OS CI runs."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from xllama_remote.cli import app

LINE = "xlr con"  # the command line so far: "config" is the only match


@pytest.mark.parametrize(
    ("shell", "env", "expected"),
    [
        ("bash", {"COMP_WORDS": LINE, "COMP_CWORD": "1"}, "config"),
        ("zsh", {"_TYPER_COMPLETE_ARGS": LINE}, '"config":"Console address and profiles."'),
        (
            "fish",
            {"_TYPER_COMPLETE_ARGS": LINE, "_TYPER_COMPLETE_FISH_ACTION": "get-args"},
            "config\tConsole address and profiles.",
        ),
        (
            "powershell",
            {"_TYPER_COMPLETE_ARGS": LINE, "_TYPER_COMPLETE_WORD_TO_COMPLETE": "con"},
            "config:::Console address and profiles.",
        ),
    ],
)
def test_each_documented_shell_gets_completions(
    runner: CliRunner, shell: str, env: dict[str, str], expected: str
) -> None:
    result = runner.invoke(
        app, [], prog_name="xlr", env={"_XLR_COMPLETE": f"complete_{shell}", **env}
    )
    assert result.exit_code == 0, result.output
    assert expected in result.stdout

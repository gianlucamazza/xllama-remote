# SPDX-License-Identifier: MIT
"""deny patterns reach walked files; allow_shell cannot be steered outside cwd."""

from __future__ import annotations

from pathlib import Path

import pytest

from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.permissions import Permissions, reaches_outside
from xllama_remote.harness.tools import ToolContext, get_tools


def _tool(name: str):  # type: ignore[no-untyped-def]
    return next(t for t in get_tools("read") if t.name == name)


def _fixture(root: Path) -> None:
    (root / "secrets").mkdir()
    (root / "secrets" / "key.pem").write_text("BEGIN PRIVATE KEY\n")
    (root / "notes.txt").write_text("BEGIN of the notes\n")


@pytest.mark.parametrize("pattern", ["secrets/*", "grep:secrets/*"])
def test_grep_skips_denied_files(tmp_path: Path, pattern: str) -> None:
    _fixture(tmp_path)
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, deny=[pattern]))
    out = _tool("grep").run({"pattern": "BEGIN", "path": "."}, ctx)
    assert "notes.txt" in out and "key.pem" not in out


def test_list_dir_withholds_denied_entries(tmp_path: Path) -> None:
    _fixture(tmp_path)
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, deny=["notes.txt"]))
    out = _tool("list_dir").run({"path": "."}, ctx)
    assert "notes.txt" not in out and "withheld" in out


def test_grep_stops_on_a_cancel(tmp_path: Path) -> None:
    _fixture(tmp_path)
    cancel = CancelToken()
    cancel.cancel()
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path), cancel=cancel)
    with pytest.raises(TurnCancelled):
        _tool("grep").run({"pattern": "BEGIN", "path": "."}, ctx)


@pytest.mark.parametrize(
    "command",
    [
        'cat "/etc/passwd"',
        "cat '/root/x'",
        "cat \\/etc/passwd",
        "git diff --output=/tmp/x",
        "grep -f/etc/passwd notes.txt",
        "cat ~/.bashrc",
        "cat ../outside.txt",
        "cat $HOME/x",
        'cat "unterminated',
    ],
)
def test_commands_that_reach_outside_are_never_auto_approved(tmp_path: Path, command: str) -> None:
    assert reaches_outside(command)
    asked: list[str] = []

    def ask(request: object) -> bool:
        asked.append(str(request))
        return False

    perms = Permissions(cwd=tmp_path, allow_shell=["cat *", "git *", "grep *"], ask=ask)
    assert not perms.check("run_shell", "exec", {"command": command}).allowed or asked
    assert asked  # it went to the user instead of the allow list


@pytest.mark.parametrize(
    "command", ["git status", "cat notes.txt", "cat src/app.py", "grep -n x src/app.py"]
)
def test_commands_inside_cwd_still_match_allow_shell(tmp_path: Path, command: str) -> None:
    assert not reaches_outside(command)
    perms = Permissions(cwd=tmp_path, allow_shell=["cat *", "git *", "grep *"])
    decision = perms.check("run_shell", "exec", {"command": command})
    assert decision.allowed and decision.reason == "matches allow_shell"

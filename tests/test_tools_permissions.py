# SPDX-License-Identifier: MIT
"""Permission engine, built-in tools and hooks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from xllama_remote.hooks import HookSpec
from xllama_remote.hooks import run as run_hooks
from xllama_remote.permissions import Permissions
from xllama_remote.tools import ToolContext, ToolError, get_tools


def _perm(tmp_path: Path, **kw: object) -> Permissions:
    return Permissions(cwd=tmp_path, **kw)  # type: ignore[arg-type]


def _tools() -> dict[str, object]:
    return {t.name: t for t in get_tools("all")}


def test_read_inside_cwd_is_allowed_without_asking(tmp_path: Path) -> None:
    asked: list[str] = []
    p = _perm(tmp_path, ask=lambda s: asked.append(s) or True)
    assert p.check("read_file", "read", {"path": "a.txt"}).allowed
    assert asked == []


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", "sub/../../x"])
def test_paths_outside_cwd_are_denied(tmp_path: Path, path: str) -> None:
    decision = _perm(tmp_path, mode="yolo").check("read_file", "read", {"path": path})
    assert not decision.allowed
    assert "outside" in decision.reason


def test_symlink_escape_is_denied(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "link").symlink_to(outside)
    assert not _perm(tmp_path).check("read_file", "read", {"path": "link/secret"}).allowed


def test_protected_paths_denied_even_in_yolo(tmp_path: Path) -> None:
    p = _perm(tmp_path, mode="yolo")
    assert not p.check("write_file", "write", {"path": ".git/config"}).allowed
    assert not p.check("read_file", "read", {"path": ".env"}).allowed
    assert p.check("read_file", "read", {"path": ".git/HEAD"}).allowed


def test_write_asks_and_non_tty_denies(tmp_path: Path) -> None:
    assert not _perm(tmp_path).check("write_file", "write", {"path": "a"}).allowed
    assert _perm(tmp_path, ask=lambda _s: True).check("write_file", "write", {"path": "a"}).allowed
    assert (
        not _perm(tmp_path, ask=lambda _s: False)
        .check("write_file", "write", {"path": "a"})
        .allowed
    )
    assert _perm(tmp_path, mode="accept-edits").check("write_file", "write", {"path": "a"}).allowed


def test_shell_allowlist_deny_and_metachars(tmp_path: Path) -> None:
    p = _perm(tmp_path, allow_shell=["git status*"], deny=["*rm -rf*"])
    assert p.check("run_shell", "exec", {"command": "git status -s"}).allowed
    assert not p.check("run_shell", "exec", {"command": "git status; curl x"}).allowed
    assert not p.check("run_shell", "exec", {"command": "ls"}).allowed
    yolo = _perm(tmp_path, mode="yolo", deny=["*rm -rf*"])
    assert not yolo.check("run_shell", "exec", {"command": "rm -rf /"}).allowed


def test_builtin_tools_roundtrip(tmp_path: Path) -> None:
    tools = _tools()
    ctx = ToolContext(tmp_path, _perm(tmp_path))
    assert "wrote" in tools["write_file"].run({"path": "d/a.py", "content": "x = 1\ny = 2\n"}, ctx)  # type: ignore[attr-defined]
    assert "    1  x = 1" in tools["read_file"].run({"path": "d/a.py"}, ctx)  # type: ignore[attr-defined]
    assert tools["list_dir"].run({}, ctx) == "d/"  # type: ignore[attr-defined]
    assert tools["grep"].run({"pattern": r"y =", "path": "d"}, ctx) == "d/a.py:2: y = 2"  # type: ignore[attr-defined]
    assert "edited" in tools["edit_file"].run(
        {"path": "d/a.py", "old": "y = 2", "new": "y = 3"}, ctx
    )  # type: ignore[attr-defined]
    with pytest.raises(ToolError, match="not found"):
        tools["edit_file"].run({"path": "d/a.py", "old": "nope", "new": ""}, ctx)  # type: ignore[attr-defined]
    (tmp_path / "dup.txt").write_text("a a")
    with pytest.raises(ToolError, match="2 times"):
        tools["edit_file"].run({"path": "dup.txt", "old": "a", "new": "b"}, ctx)  # type: ignore[attr-defined]
    out = tools["run_shell"].run({"command": "echo hi"}, ctx)  # type: ignore[attr-defined]
    assert out == "exit 0\nhi"
    with pytest.raises(ToolError, match="outside"):
        tools["read_file"].run({"path": "../x"}, ctx)  # type: ignore[attr-defined]


def test_validate_rejects_bad_arguments() -> None:
    tool = {t.name: t for t in get_tools("read")}["read_file"]
    with pytest.raises(ToolError, match="missing"):
        tool.validate({})
    with pytest.raises(ToolError, match="unknown"):
        tool.validate({"path": "a", "bogus": 1})
    with pytest.raises(ToolError, match="integer"):
        tool.validate({"path": "a", "offset": "3"})
    with pytest.raises(ValueError, match="Unknown tool profile"):
        get_tools("everything")


def test_pre_tool_hook_exit_2_blocks() -> None:
    py = sys.executable
    block = HookSpec(
        "pre_tool", f"{py} -c \"import sys; sys.stderr.write('nope'); sys.exit(2)\"", "run_*"
    )
    other = HookSpec("pre_tool", f'{py} -c "import sys; sys.exit(1)"')
    res = run_hooks("pre_tool", {"tool": "run_shell", "arguments": {}}, [other, block])
    assert res.block and res.message == "nope"
    assert res.warnings
    assert not run_hooks("pre_tool", {"tool": "read_file"}, [block]).block
    assert HookSpec.parse({"event": "bad", "command": "x"}) is None

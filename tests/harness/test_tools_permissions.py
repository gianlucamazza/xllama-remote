# SPDX-License-Identifier: MIT
"""Permission engine, built-in tools and hooks."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.hooks import run as run_hooks
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import ToolContext, ToolError, get_tools


def _perm(tmp_path: Path, **kw: object) -> Permissions:
    return Permissions(cwd=tmp_path, **kw)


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
    assert "wrote" in tools["write_file"].run({"path": "d/a.py", "content": "x = 1\ny = 2\n"}, ctx)
    assert "    1  x = 1" in tools["read_file"].run({"path": "d/a.py"}, ctx)
    listing = tools["list_dir"].run({}, ctx)
    assert listing == f"Directory: {tmp_path.resolve()}\nd/"
    assert tools["grep"].run({"pattern": r"y =", "path": "d"}, ctx) == "d/a.py:2: y = 2"
    assert "edited" in tools["edit_file"].run(
        {"path": "d/a.py", "old": "y = 2", "new": "y = 3"}, ctx
    )
    with pytest.raises(ToolError, match="not found"):
        tools["edit_file"].run({"path": "d/a.py", "old": "nope", "new": ""}, ctx)
    (tmp_path / "dup.txt").write_text("a a")
    with pytest.raises(ToolError, match="2 times"):
        tools["edit_file"].run({"path": "dup.txt", "old": "a", "new": "b"}, ctx)
    out = tools["run_shell"].run({"command": "echo hi"}, ctx)
    assert out == "exit 0\nhi"
    with pytest.raises(ToolError, match="outside"):
        tools["read_file"].run({"path": "../x"}, ctx)


def test_validate_rejects_bad_arguments() -> None:
    tool = {t.name: t for t in get_tools("read")}["read_file"]
    with pytest.raises(ToolError, match="missing required argument 'path': do not guess"):
        tool.validate({})
    with pytest.raises(ToolError, match="unknown argument 'bogus'; valid arguments: path"):
        tool.validate({"path": "a", "bogus": 1})
    with pytest.raises(ToolError, match="integer"):
        tool.validate({"path": "a", "offset": "3"})
    with pytest.raises(ValueError, match="Unknown tool profile"):
        get_tools("everything")


def test_builtin_schemas_are_closed() -> None:
    """lfm25-350m called get_current_time with {location, time} (suite v1): the
    schema now says it takes nothing, for the server's grammar and for validate."""
    tools = {t.name: t for t in get_tools("all", web=True)}
    assert all(t.parameters["additionalProperties"] is False for t in tools.values())
    clock = tools["get_current_time"]
    assert clock.validate({}) == {}
    with pytest.raises(ToolError, match="unknown argument 'location'; it takes none"):
        clock.validate({"location": "Europe/Rome", "time": "15:00"})


def test_a_schema_without_properties_stays_open_unless_it_says_so() -> None:
    """An MCP server's schema is taken as given: no properties and no
    additionalProperties means any argument."""
    from xllama_remote.harness.tools import Tool

    def run(args: dict[str, object], ctx: ToolContext) -> str:
        return ""

    open_tool = Tool("t", "d", {"type": "object"}, "read", run)
    assert open_tool.validate({"anything": 1}) == {"anything": 1}
    loose = Tool(
        "t",
        "d",
        {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": True},
        "read",
        run,
    )
    assert loose.validate({"b": 1}) == {"b": 1}


def test_a_hook_runs_in_the_folder_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #67: the agent's folder, not the process's (the daemon's start folder).
    py = sys.executable
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # a regression writes here, never in the repo
    hook = HookSpec("post_tool", f"{py} -c \"import os; open('seen', 'w').write(os.getcwd())\"")
    res = run_hooks("post_tool", {"tool": "read_file"}, [hook], cwd=work)
    assert not res.warnings and (work / "seen").read_text() == str(work.resolve())
    assert not (elsewhere / "seen").exists()


def test_a_hook_that_cannot_start_blocks_before_and_warns_after(tmp_path: Path) -> None:
    gone = tmp_path / "gone"
    pre = run_hooks("pre_tool", {"tool": "read_file"}, [HookSpec("pre_tool", "true")], cwd=gone)
    assert pre.block and "could not start" in pre.message
    post = run_hooks("post_tool", {"tool": "read_file"}, [HookSpec("post_tool", "true")], cwd=gone)
    assert not post.block and len(post.warnings) == 1 and "could not start" in post.warnings[0]


def test_pre_tool_hook_exit_2_blocks(tmp_path: Path) -> None:
    py = sys.executable
    block = HookSpec(
        "pre_tool", f"{py} -c \"import sys; sys.stderr.write('nope'); sys.exit(2)\"", "run_*"
    )
    other = HookSpec("pre_tool", f'{py} -c "import sys; sys.exit(1)"')
    res = run_hooks(
        "pre_tool", {"tool": "run_shell", "arguments": {}}, [other, block], cwd=tmp_path
    )
    assert res.block and res.message == "nope"
    assert res.warnings
    assert not run_hooks("pre_tool", {"tool": "read_file"}, [block], cwd=tmp_path).block
    assert HookSpec.parse({"event": "bad", "command": "x"}) is None


@pytest.mark.parametrize("name", [".env.local", ".env.production", ".envrc", ".ENV", ".SSH/id_rsa"])
def test_protected_name_variants(tmp_path: Path, name: str) -> None:
    p = _perm(tmp_path, mode="yolo")
    assert not p.check("read_file", "read", {"path": name}).allowed
    assert not p.check("write_file", "write", {"path": name}).allowed
    assert not p.check("write_file", "write", {"path": ".Git/hooks/pre-commit"}).allowed


def test_xlr_config_dir_is_protected(tmp_path: Path) -> None:
    conf = tmp_path / "home" / ".config" / "xlr"
    p = Permissions(cwd=tmp_path, mode="yolo", protected_dirs=[conf.resolve()])
    decision = p.check("write_file", "write", {"path": "home/.config/xlr/config.toml"})
    assert not decision.allowed and "xlr's own" in decision.reason


def test_deny_matches_resolved_path(tmp_path: Path) -> None:
    p = _perm(tmp_path, mode="yolo", deny=["secrets/*"])
    for raw in ["secrets/a", "./secrets/a", str(tmp_path / "secrets" / "a"), "x/../secrets/a"]:
        assert not p.check("read_file", "read", {"path": raw}).allowed, raw


@pytest.mark.parametrize(
    "cmd",
    ["ls -la ~/.ssh", "ls $HOME", "ls /etc", "git status ../.."],
)
def test_allowlist_rejects_pathlike_args(tmp_path: Path, cmd: str) -> None:
    p = _perm(tmp_path, allow_shell=["ls*", "git status*"])
    assert not p.check("run_shell", "exec", {"command": cmd}).allowed
    assert p.check("run_shell", "exec", {"command": "git status -s"}).allowed


def test_grep_skips_secrets_and_symlinks_out_of_cwd(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-out"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOPSECRET=1\n")
    (tmp_path / ".env").write_text("API_KEY=hunter2\n")
    (tmp_path / ".env.local").write_text("DB_PASS=xyz\n")
    (tmp_path / "link.txt").symlink_to(outside / "secret.txt")
    (tmp_path / "ok.py").write_text("X=1\n")
    grep = {t.name: t for t in get_tools("read")}["grep"]
    out = grep.run({"pattern": "="}, ToolContext(tmp_path, _perm(tmp_path)))
    assert out == "ok.py:1: X=1"


def test_empty_path_means_cwd(tmp_path: Path) -> None:
    p = _perm(tmp_path)
    assert p.resolve_path("") == tmp_path.resolve()
    assert p.check("list_dir", "read", {"path": ""}).allowed


def test_read_file_errors_say_what_to_do(tmp_path: Path) -> None:
    tools = {t.name: t for t in get_tools("edit")}
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path))
    (tmp_path / "d").mkdir()
    with pytest.raises(ToolError, match="d is a directory, not a file: list_dir shows"):
        tools["read_file"].run({"path": "d"}, ctx)
    with pytest.raises(
        ToolError, match=re.escape("nope.txt does not exist: check the name with list_dir")
    ):
        tools["read_file"].run({"path": "nope.txt"}, ctx)
    with pytest.raises(ToolError, match="does not exist"):
        tools["edit_file"].run({"path": "nope.txt", "old": "a", "new": "b"}, ctx)


def test_home_dotfiles_are_hidden_entries_not_protected_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a home workspace the dotfiles are protected, but list_dir without
    all=true reports them as what they are first: hidden."""
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    (home / ".ssh").mkdir(parents=True)
    (home / ".config").mkdir()
    (home / ".bashrc").write_text("export X=1\n")
    (home / "Documents").mkdir()
    list_dir = {t.name: t for t in get_tools("read")}["list_dir"]
    ctx = ToolContext(home, _perm(home))
    shown = list_dir.run({}, ctx)
    assert shown == (
        f"Directory: {home.resolve()} (2 hidden entries not shown (all=true to include); "
        "1 protected entries withheld)\nDocuments/"
    )  # .ssh holds secrets wherever it is: still counted as protected
    everything = list_dir.run({"all": True}, ctx)
    assert everything == f"Directory: {home.resolve()} (3 protected entries withheld)\nDocuments/"

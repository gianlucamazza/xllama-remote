# SPDX-License-Identifier: MIT
"""OS sandbox for run_shell: the bwrap argv everywhere, real behaviour where bwrap works."""

from __future__ import annotations

from pathlib import Path

import pytest

from xllama_remote.harness import sandbox
from xllama_remote.harness.permissions import NO_READ_NAMES, NO_WRITE_NAMES, Permissions
from xllama_remote.harness.tools import ToolContext, ToolError
from xllama_remote.harness.tools.builtin import run_shell


def _argv(cwd: Path, home: Path, **kw: object) -> list[str]:
    return sandbox.command(
        "echo hi",
        cwd,
        no_write=NO_WRITE_NAMES,
        no_read=NO_READ_NAMES,
        home=home,
        uid=99999,  # no /run/user/99999
        environ={"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-secret", "LANG": "C.UTF-8"},
        **kw,  # type: ignore[arg-type]
    )


def _pairs(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_argv_confines_to_cwd_without_network_or_secrets(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = home / "proj"
    (cwd / ".git").mkdir(parents=True)
    (cwd / "app" / ".env.local").parent.mkdir()
    (cwd / "app" / ".env.local").write_text("TOKEN=x")
    (cwd / ".ssh").mkdir()
    (cwd / "node_modules" / ".env").parent.mkdir()
    (cwd / "node_modules" / ".env").write_text("skipped dir")
    argv = _argv(cwd, home)
    assert argv[:4] == ["bwrap", "--ro-bind", "/", "/"]
    assert str(home) in _pairs(argv, "--tmpfs") and "/tmp" in _pairs(argv, "--tmpfs")
    bind = argv.index("--bind")
    assert argv[bind + 1 : bind + 3] == [str(cwd), str(cwd)]
    assert argv.index("--tmpfs", argv.index("/tmp")) < bind  # home hidden, then cwd back
    assert str(cwd / ".git") in _pairs(argv, "--ro-bind")
    assert str(cwd / ".ssh") in _pairs(argv, "--tmpfs")
    i = argv.index(str(cwd / "app" / ".env.local"))
    assert argv[i - 2 : i] == ["--ro-bind", "/dev/null"]
    assert str(cwd / "node_modules" / ".env") not in argv
    assert "--unshare-all" in argv and "--die-with-parent" in argv and "--new-session" in argv
    assert "--clearenv" in argv and "sk-secret" not in argv
    assert _pairs(argv, "--setenv")[:2] == ["PATH", "LANG"]
    assert argv[-3:] == ["/bin/sh", "-c", "echo hi"]


def test_home_inside_cwd_stays_hidden(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    argv = _argv(tmp_path, home)
    assert argv.index("--tmpfs", argv.index("--bind")) > argv.index("--bind")
    assert _pairs(argv, "--tmpfs").count(str(home)) == 2


def test_protected_dirs_inside_cwd_are_hidden(tmp_path: Path) -> None:
    cfg = tmp_path / "xlr-config"
    cfg.mkdir()
    argv = _argv(tmp_path, tmp_path / "elsewhere", protected_dirs=[cfg])
    assert str(cfg) in _pairs(argv, "--tmpfs")


def test_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    assert sandbox.active("off") is False
    assert sandbox.active("auto") is False
    with pytest.raises(sandbox.SandboxUnavailable, match="no bwrap"):
        sandbox.active("bwrap")
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    assert sandbox.active("auto") and sandbox.active("bwrap")
    assert sandbox.active("off") is False


def test_required_sandbox_refuses_to_run_unconfined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="bwrap"))
    with pytest.raises(ToolError, match="no bwrap"):
        run_shell({"command": "echo hi"}, ctx)
    off = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="off"))
    assert run_shell({"command": "echo hi"}, off) == "exit 0\nhi"


live = pytest.mark.skipif(not sandbox.probe().available, reason=sandbox.probe().reason)


@live
def test_live_sandbox_blocks_network_home_and_protected_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".env").write_text("SECRET=1")
    monkeypatch.setenv("XLR_TEST_SECRET", "leak")
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="bwrap"))

    def sh(cmd: str) -> str:
        return run_shell({"command": cmd}, ctx)

    assert sh("echo ok > made.txt && cat made.txt") == "exit 0\nok"
    assert (tmp_path / "made.txt").read_text() == "ok\n"
    assert "SECRET" not in sh("cat .env")  # masked by /dev/null
    assert not sh("touch .git/x").startswith("exit 0")
    assert not sh("touch /usr/xlr-test").startswith("exit 0")
    assert sh("ls -A ~ | wc -l") == "exit 0\n0"
    assert sh("echo ${XLR_TEST_SECRET:-none}") == "exit 0\nnone"
    # Own network namespace: only loopback, nothing to route through.
    ifaces = sh("tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' '")
    assert ifaces == "exit 0\nlo"

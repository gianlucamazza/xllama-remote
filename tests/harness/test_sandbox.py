# SPDX-License-Identifier: MIT
"""OS sandbox for run_shell: the bwrap argv everywhere, real behaviour where bwrap works."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import needs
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
        environ={"PATH": "/usr/bin", "OPENAI_API_KEY": "sk-secret", "LANG": "C.UTF-8"},
        **kw,
    )


def _pairs(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def _fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    for name in ("usr/bin", "etc", "var/tmp", "run", "srv/other-project"):
        (root / name).mkdir(parents=True)
    (root / "bin").symlink_to("usr/bin")
    return root


def test_argv_shows_only_system_dirs_cwd_and_extra_reads(tmp_path: Path) -> None:
    root = _fake_root(tmp_path)
    home = tmp_path / "home"
    cwd = home / "proj"
    (cwd / ".git").mkdir(parents=True)
    (cwd / "app" / ".env.local").parent.mkdir()
    (cwd / "app" / ".env.local").write_text("TOKEN=x")
    (cwd / ".ssh").mkdir()
    (cwd / "node_modules" / ".env").parent.mkdir()
    (cwd / "node_modules" / ".env").write_text("skipped dir")
    uv = home / ".local" / "share" / "uv"
    uv.mkdir(parents=True)
    argv = _argv(cwd, home, root=root, read_paths=[uv])
    assert argv[0] == "bwrap" and "/" not in _pairs(argv, "--ro-bind")
    assert _pairs(argv, "--ro-bind")[:3] == [
        str(root / "usr"),
        str(root / "etc"),
        str(root / "var"),
    ]
    assert argv[argv.index("--symlink") : argv.index("--symlink") + 3] == [
        "--symlink",
        "usr/bin",
        "/bin",
    ]
    assert str(root / "srv") not in argv  # other projects are not mounted at all
    tmpfs = _pairs(argv, "--tmpfs")
    assert {"/tmp", "/var/tmp", "/run", str(home)} <= set(tmpfs)  # no host sockets
    assert str(uv) in _pairs(argv, "--ro-bind")
    bind = argv.index("--bind")
    assert argv[bind + 1 : bind + 3] == [str(cwd), str(cwd)]
    assert argv.index(str(home)) < bind  # empty home first, then cwd on top
    assert str(cwd / ".git") in _pairs(argv, "--ro-bind")
    assert str(cwd / ".ssh") in tmpfs
    i = argv.index(str(cwd / "app" / ".env.local"))
    assert argv[i - 2 : i] == ["--ro-bind", "/dev/null"]
    assert str(cwd / "node_modules" / ".env") not in argv
    assert "--unshare-all" in argv and "--die-with-parent" in argv and "--new-session" in argv
    assert "--clearenv" in argv and "sk-secret" not in argv
    assert _pairs(argv, "--setenv")[:2] == ["PATH", "LANG"]
    assert argv[-3:] == ["/bin/sh", "-c", "echo hi"]


def test_symlinked_protected_entries_mask_their_target(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir()
    (cwd / "secrets.txt").write_text("TOKEN=x")
    (cwd / ".env").symlink_to("secrets.txt")
    (cwd / ".aws").symlink_to(home / "nowhere")  # dangling: nothing to mask
    argv = _argv(cwd, home, root=_fake_root(tmp_path))
    assert str(cwd / ".env") not in argv  # bwrap can't mount onto a symlink
    i = argv.index(str(cwd / "secrets.txt"))
    assert argv[i - 2 : i] == ["--ro-bind", "/dev/null"]
    assert str(cwd / ".aws") not in argv


def test_refuses_a_cwd_that_is_or_contains_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    # The root of home's drive (on Windows "/" is the current drive's root).
    for cwd in (home, tmp_path, Path(home.anchor)):
        with pytest.raises(sandbox.SandboxRefused, match="home"):
            _argv(cwd, home)


def test_protected_dirs_inside_cwd_are_hidden(tmp_path: Path) -> None:
    cwd = tmp_path / "proj"
    cfg = cwd / "xlr-config"
    cfg.mkdir(parents=True)
    argv = _argv(cwd, tmp_path / "elsewhere", protected_dirs=[cfg])
    assert str(cfg) in _pairs(argv, "--tmpfs")


def test_read_paths_that_expose_home_or_secrets_are_refused(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".local" / "share" / "uv").mkdir(parents=True)
    for bad in (home, tmp_path, Path(home.anchor), home / ".ssh", home / "proj" / ".env"):
        with pytest.raises(sandbox.SandboxRefused):
            sandbox.check_read_paths([bad], no_read=NO_READ_NAMES, home=home)
    ok = sandbox.check_read_paths(
        [home / ".local" / "share" / "uv"], no_read=NO_READ_NAMES, home=home
    )
    assert ok == [(home / ".local" / "share" / "uv").resolve()]
    with pytest.raises(sandbox.SandboxRefused, match="home"):
        _argv(home / "proj", home, read_paths=[home])


def test_secrets_inside_read_paths_are_masked(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir()
    tool = home / ".local" / "tool"
    (tool / "conf").mkdir(parents=True)
    (tool / "conf" / ".netrc").write_text("password x")
    (tool / ".aws").mkdir()
    argv = _argv(cwd, home, read_paths=[tool])
    i = argv.index(str(tool / "conf" / ".netrc"))
    assert argv[i - 2 : i] == ["--ro-bind", "/dev/null"]
    assert str(tool / ".aws") in _pairs(argv, "--tmpfs")


def test_a_cwd_too_large_to_check_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "proj"
    for i in range(12):
        (cwd / f"d{i}").mkdir(parents=True)
    (cwd / "target" / "big").mkdir(parents=True)  # skipped, never counted
    monkeypatch.setattr(sandbox, "WALK_LIMIT", 20)
    assert _argv(cwd, tmp_path / "home")[0] == "bwrap"
    monkeypatch.setattr(sandbox, "WALK_LIMIT", 10)
    with pytest.raises(sandbox.SandboxRefused, match="narrower"):
        _argv(cwd, tmp_path / "home")


def test_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    assert sandbox.active("off") is False
    assert sandbox.active("auto") is False
    with pytest.raises(sandbox.SandboxUnavailable, match="no bwrap"):
        sandbox.active("bwrap")
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    assert sandbox.active("auto") and sandbox.active("bwrap")
    assert sandbox.active("off") is False


def test_unconfined_notice_follows_auto_and_the_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients (TUI, xlr run, the daemon event stream) share this wording."""
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    notice = sandbox.unconfined_notice("auto")
    assert notice is not None and "without an OS sandbox" in notice and "no bwrap" in notice
    assert sandbox.unconfined_notice("off") is None
    assert sandbox.unconfined_notice("bwrap") is None
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    assert sandbox.unconfined_notice("auto") is None


def test_confinement_says_how_the_shell_runs_and_why(monkeypatch: pytest.MonkeyPatch) -> None:
    """The daemon's ``shell`` state field (#170): confined, or not with the
    probe's reason; ``bwrap`` without one refuses rather than runs unconfined."""
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    assert sandbox.confinement("auto") == sandbox.Confinement(False, "no bwrap")
    assert sandbox.confinement("off") == sandbox.Confinement(False, 'sandbox = "off"')
    refused = sandbox.confinement("bwrap")
    assert refused.refused and not refused.confined and refused.reason is not None
    assert "no bwrap" in refused.reason
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(True, "/usr/bin/bwrap"))
    assert sandbox.confinement("auto") == sandbox.Confinement(True)
    assert sandbox.confinement("bwrap") == sandbox.Confinement(True)


def test_confinement_round_trips_through_json() -> None:
    for state in (
        sandbox.Confinement(True),
        sandbox.Confinement(False, "no bwrap"),
        sandbox.Confinement(False, "why", refused=True),
    ):
        assert sandbox.Confinement.from_json(state.as_json()) == state
    assert sandbox.Confinement.from_json(None) is None
    assert sandbox.Confinement.from_json({"reason": "no confined field"}) is None


def test_required_sandbox_refuses_to_run_unconfined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="bwrap"))
    with pytest.raises(ToolError, match="no bwrap"):
        run_shell({"command": "echo hi"}, ctx)
    off = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="off"))
    assert run_shell({"command": "echo hi"}, off) == "exit 0\nhi"


live = needs(sandbox.probe().available, sandbox.probe().reason, required_by="XLR_REQUIRE_SANDBOX")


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
    assert (
        sh("test -e /srv && echo shown || echo absent; ls -A /run | wc -l") == "exit 0\nabsent\n0"
    )
    assert not sh("cat /run/docker.sock").startswith("exit 0")
    assert sh("echo ${XLR_TEST_SECRET:-none}") == "exit 0\nnone"
    # Own network namespace: only loopback, nothing to route through.
    ifaces = sh("tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' '")
    assert ifaces == "exit 0\nlo"


@live
def test_live_symlinked_env_does_not_break_commands(tmp_path: Path) -> None:
    (tmp_path / "secrets.txt").write_text("SECRET=1")
    (tmp_path / ".env").symlink_to("secrets.txt")
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="bwrap"))
    assert run_shell({"command": "echo ok"}, ctx) == "exit 0\nok"
    assert "SECRET" not in run_shell({"command": "cat .env secrets.txt"}, ctx)


@live
def test_live_cwd_in_home_is_refused_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path, sandbox="bwrap"))
    with pytest.raises(ToolError, match="home"):
        run_shell({"command": "echo hi"}, ctx)


@live
def test_live_secret_inside_a_read_path_is_unreadable(tmp_path: Path) -> None:
    cwd, tool = tmp_path / "proj", tmp_path / "tool"
    cwd.mkdir()
    tool.mkdir()
    (tool / "bin.txt").write_text("visible")
    (tool / ".env").write_text("SECRET=1")
    perms = Permissions(cwd=cwd, sandbox="bwrap", sandbox_read=[tool])
    out = run_shell({"command": f"cat {tool}/bin.txt {tool}/.env"}, ToolContext(cwd, perms))
    assert "visible" in out and "SECRET" not in out


def test_config_sandbox_read_is_checked_at_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.api.errors import ConfigError
    from xllama_remote.cli import agent

    monkeypatch.setenv("HOME", str(tmp_path))  # what Path.home and ~ read on POSIX
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # and on Windows
    (tmp_path / "uv").mkdir()
    assert agent.sandbox_read(["~/uv"]) == [(tmp_path / "uv").resolve()]
    for bad in (["~"], ["~/.aws"], "~/uv", [3]):
        with pytest.raises(ConfigError):  # the command turns it into an exit
            agent.sandbox_read(bad)


NO_BWRAP = sandbox.Status(False, "no bwrap")
BWRAP = sandbox.Status(True, "/usr/bin/bwrap")


def test_allow_shell_needs_the_sandbox_under_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "probe", lambda: NO_BWRAP)
    refusal = sandbox.allow_shell_refusal("auto", ["ls*"])
    assert refusal is not None
    assert "allow_shell" in refusal and 'sandbox = "auto"' in refusal and "no bwrap" in refusal
    assert sandbox.allow_shell_refusal("auto", []) is None  # nothing runs unasked
    assert sandbox.allow_shell_refusal("off", ["ls*"]) is None  # unconfined on purpose
    assert sandbox.allow_shell_refusal("bwrap", ["ls*"]) is None  # refuses every command
    monkeypatch.setattr(sandbox, "probe", lambda: BWRAP)
    assert sandbox.allow_shell_refusal("auto", ["ls*"]) is None


def _agent_config(path: Path, mode: str) -> None:
    path.write_text(f'[agent]\nallow_shell = ["ls*"]\nsandbox = "{mode}"\n')


def test_config_with_allow_shell_and_no_sandbox_is_refused_at_load(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.api.errors import ConfigError
    from xllama_remote.cli import agent

    monkeypatch.setattr(sandbox, "probe", lambda: NO_BWRAP)
    _agent_config(isolated_config, "auto")
    with pytest.raises(ConfigError, match=r"\[agent\] allow_shell .*sandbox = \"auto\""):
        agent.permissions(tmp_path, "default")


@pytest.mark.parametrize(("mode", "status"), [("auto", BWRAP), ("off", NO_BWRAP)])
def test_config_with_allow_shell_loads_with_a_sandbox_or_off(
    tmp_path: Path,
    isolated_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    status: sandbox.Status,
) -> None:
    from xllama_remote.cli import agent

    monkeypatch.setattr(sandbox, "probe", lambda: status)
    _agent_config(isolated_config, mode)
    perms = agent.permissions(tmp_path, "default")
    assert perms.sandbox == mode
    assert perms.check("run_shell", "exec", {"command": "ls -la"}).reason == "matches allow_shell"


def test_config_with_allow_shell_and_bwrap_still_refuses_to_run(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.cli import agent

    monkeypatch.setattr(sandbox, "probe", lambda: NO_BWRAP)
    _agent_config(isolated_config, "bwrap")
    perms = agent.permissions(tmp_path, "default")
    with pytest.raises(ToolError, match='sandbox = "bwrap" but no bwrap'):
        run_shell({"command": "ls"}, ToolContext(tmp_path, perms))


def test_doctor_fails_the_sandbox_check_for_allow_shell_without_a_sandbox() -> None:
    from xllama_remote.ui import doctor

    check = doctor.sandbox_check("auto", NO_BWRAP, allow_shell=["ls*"])
    assert not check.ok and "allow_shell" in check.detail
    assert doctor.sandbox_check("auto", NO_BWRAP).ok
    assert doctor.sandbox_check("auto", BWRAP, allow_shell=["ls*"]).ok
    assert doctor.sandbox_check("off", allow_shell=["ls*"]).ok

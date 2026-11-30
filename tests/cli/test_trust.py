# SPDX-License-Identifier: MIT
"""Workspace trust and list_dir visibility."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import cli_output
from xllama_remote.api.config import trust_dir, trusted_dirs
from xllama_remote.cli import app
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import ToolContext, get_tools
from xllama_remote.harness.trust import is_trusted


def test_trust_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    proj = home / "proj"
    (proj / "sub").mkdir(parents=True)
    assert is_trusted(proj / "sub", [proj]) and not is_trusted(tmp_path, [proj])
    assert is_trusted(proj, [home])
    assert not is_trusted(home / ".ssh" / "keys", [home])
    (home / "outside").symlink_to(tmp_path, target_is_directory=True)
    assert not is_trusted(home / "outside", [home])


def test_home_trust_leaves_its_hidden_entries_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    (home / ".config" / "gh").mkdir(parents=True)
    (home / ".kube").mkdir()
    (home / "projects" / "x").mkdir(parents=True)
    assert is_trusted(home / "projects" / "x", [home])
    assert not is_trusted(home / ".config", [home])
    assert not is_trusted(home / ".config" / "gh", [home])
    assert not is_trusted(home / ".kube", [home])
    assert is_trusted(home / ".config" / "gh", [home / ".config" / "gh"])

    p = Permissions(cwd=home.resolve(), mode="yolo", protected_dirs=[])
    for tool, risk, path in [
        ("read_file", "read", ".config/gh/hosts.yml"),
        ("read_file", "read", ".kube/config"),
        ("write_file", "write", ".bashrc"),
        ("write_file", "write", ".config/systemd/user/x.service"),
    ]:
        decision = p.check(tool, risk, {"path": path})
        assert not decision.allowed and "hidden file in your home" in decision.reason, path
    assert p.check("write_file", "write", {"path": "projects/x/notes.md"}).allowed
    assert p.check("read_file", "read", {"path": "projects/x/.gitignore"}).allowed

    own = Permissions(cwd=(home / ".config" / "gh").resolve(), mode="yolo", protected_dirs=[])
    assert own.check("read_file", "read", {"path": "config.yml"}).allowed


def test_untrusted_run_without_tty_refuses_tools(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_config: Path
) -> None:
    monkeypatch.delenv("XLR_TRUST")
    monkeypatch.setenv("XLR_BASE_URL", "http://xbox.invalid:11434/v1")
    r = runner.invoke(app, ["run", "--cwd", str(tmp_path), "hi"])
    assert r.exit_code == 2 and "not a trusted folder" in " ".join(cli_output(r).split())
    assert runner.invoke(app, ["trust", str(tmp_path)]).exit_code == 0
    assert tmp_path.resolve() in [p.resolve() for p in trusted_dirs()]
    assert runner.invoke(app, ["trust", str(Path.home())]).exit_code == 0
    assert Path.home().resolve() in trusted_dirs()


def test_trust_dir_roundtrip(tmp_path: Path) -> None:
    cfg = tmp_path / "c.toml"
    trust_dir(tmp_path / "a", config_path=cfg)
    trust_dir(tmp_path / "a", config_path=cfg)
    assert trusted_dirs(config_path=cfg) == [tmp_path / "a"]


def test_list_dir_hides_dotfiles_and_withholds_secrets(tmp_path: Path) -> None:
    for name in (".env", ".ssh", ".config", "src"):
        (tmp_path / name).mkdir()
    (tmp_path / "README.md").write_text("x")
    tool = {t.name: t for t in get_tools("read")}["list_dir"]
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path))
    out = tool.run({}, ctx)
    assert "src/" in out and "README.md" in out and ".config" not in out
    assert "1 hidden entries not shown" in out and "2 protected entries withheld" in out
    out_all = tool.run({"all": True}, ctx)
    assert ".config/" in out_all and ".env" not in out_all and ".ssh" not in out_all


def _prompted(monkeypatch: pytest.MonkeyPatch, answers: list[str]) -> list[str]:
    from xllama_remote.cli import trust

    monkeypatch.delenv("XLR_TRUST", raising=False)
    monkeypatch.setattr(trust.output, "is_tty", lambda stream=None: True)
    labels: list[str] = []
    replies = iter(answers)

    def fake_prompt(label: str, **_: object) -> str:
        labels.append(label)
        return next(replies)

    monkeypatch.setattr(trust.typer, "prompt", fake_prompt)
    return labels


def test_home_can_be_trusted_persistently_from_the_prompt(
    monkeypatch: pytest.MonkeyPatch, isolated_config: Path
) -> None:
    from xllama_remote.cli.trust import ensure_trust

    labels = _prompted(monkeypatch, ["always"])
    assert ensure_trust(Path.home(), "read") == "read"
    assert "[a]lways" in labels[0] and len(labels) == 1
    assert trusted_dirs() == [Path.home().resolve()]
    assert ensure_trust(Path.home(), "read") == "read" and len(labels) == 1


def test_project_always_saves_and_no_turns_tools_off(
    monkeypatch: pytest.MonkeyPatch, isolated_config: Path, tmp_path: Path
) -> None:
    from xllama_remote.cli.trust import ensure_trust

    labels = _prompted(monkeypatch, ["a"])
    proj = tmp_path / "proj"
    proj.mkdir()
    assert ensure_trust(proj, "read") == "read" and "[a]lways" in labels[0]
    assert proj.resolve() in [p.resolve() for p in trusted_dirs()]
    assert ensure_trust(proj / ".", "read") == "read"  # now trusted: no prompt
    assert len(labels) == 1

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr("xllama_remote.cli.trust.typer.prompt", lambda *a, **k: "n")
    assert ensure_trust(other, "read") == "none"


def _answers(monkeypatch: pytest.MonkeyPatch, *typed: str) -> list[dict[str, object]]:
    from xllama_remote.cli import trust

    asked: list[dict[str, object]] = []
    replies = iter(typed)

    def prompt(label: str, **kw: object) -> str:
        asked.append({"label": label, **kw})
        return next(replies) or str(kw["default"])  # typer returns the default on Enter

    monkeypatch.delenv("XLR_TRUST", raising=False)
    monkeypatch.setattr(trust.output, "is_tty", lambda _stream: True)
    monkeypatch.setattr(trust.typer, "prompt", prompt)
    return asked


def test_trust_prompt_takes_keys_or_words_not_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.cli.trust import ensure_trust

    project = tmp_path / "proj"
    project.mkdir()
    asked = _answers(monkeypatch, "oa", "once")
    assert ensure_trust(project, "read") == "read"  # "oa" was rejected, then "once"
    assert len(asked) == 2 and asked[0]["show_default"] is False
    _answers(monkeypatch, "no")
    assert ensure_trust(project, "read") == "none"
    _answers(monkeypatch, "")  # Enter: the default, no
    assert ensure_trust(project, "read") == "none"


@pytest.mark.parametrize("answer", ["n", "o"])
def test_repl_enabling_tools_checks_trust_before_starting_mcp(
    runner: CliRunner,
    configured_env: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager
    from types import SimpleNamespace

    import httpx
    import respx

    labels = _prompted(monkeypatch, [answer])
    started: list[str] = []

    @contextmanager
    def fake_hub(tools: str, cwd: Path) -> Iterator[SimpleNamespace]:
        assert labels and cwd == tmp_path
        started.append(tools)
        yield SimpleNamespace(tools=[])

    monkeypatch.setattr("xllama_remote.cli.repl_launch.mcp_hub", fake_hub)
    with respx.mock:
        respx.get(f"{configured_env}/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        respx.get("http://xbox.invalid:11434/health").mock(
            return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
        )
        result = runner.invoke(
            app,
            ["--plain-repl", "--no-save", "-t", "none", "--cwd", str(tmp_path)],
            input="/tools read\n/tools none\n"
            + ("/tools read\n" if answer == "o" else "")
            + "/exit\n",
        )

    assert result.exit_code == 0, (result.output, result.exception)
    assert len(labels) == 1
    assert started == (["read"] if answer == "o" else [])
    assert "tools: none" in result.stderr
    assert ("tools: read" in result.stderr) == (answer == "o")
    assert not (tmp_path / "sessions").exists()


def test_fullscreen_trust_separates_this_session_from_future_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from xllama_remote.api import config
    from xllama_remote.cli.trust import ensure_trust

    monkeypatch.delenv("XLR_TRUST", raising=False)
    monkeypatch.setattr(config, "trusted_dirs", lambda: [])
    saved: list[Path] = []
    monkeypatch.setattr(config, "trust_dir", saved.append)
    once: list[Path] = []
    for answer, expected in [("deny", "none"), ("once", "read"), ("always", "read")]:
        choice = Mock(return_value=answer)
        assert ensure_trust(tmp_path, "read", choose=choice, on_once=once.append) == expected
        choice.assert_called_once_with(tmp_path, "read")
    assert once == [tmp_path]
    assert saved == [tmp_path]

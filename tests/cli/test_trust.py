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


def test_trust_rules(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    (proj / "sub").mkdir(parents=True)
    assert is_trusted(proj / "sub", [proj]) and not is_trusted(tmp_path, [proj])
    assert not is_trusted(Path.home() / "anything", [Path.home()])


def test_untrusted_run_without_tty_refuses_tools(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_config: Path
) -> None:
    monkeypatch.delenv("XLR_TRUST")
    monkeypatch.setenv("XLR_BASE_URL", "http://xbox.invalid:11434/v1")
    r = runner.invoke(app, ["run", "--cwd", str(tmp_path), "hi"])
    assert r.exit_code == 2 and "not a trusted folder" in " ".join(cli_output(r).split())
    assert runner.invoke(app, ["trust", str(tmp_path)]).exit_code == 0
    assert tmp_path.resolve() in [p.resolve() for p in trusted_dirs()]
    assert runner.invoke(app, ["trust", str(Path.home())]).exit_code == 1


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

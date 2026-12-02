# SPDX-License-Identifier: MIT
from __future__ import annotations

import stat
from pathlib import Path

import pytest

from xllama_remote.api.atomic import POSIX_MODES, replace_file


def test_replace_keeps_permissions_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "config.toml"
    replace_file(target, b"a = 1\n")
    assert target.read_bytes() == b"a = 1\n"
    if POSIX_MODES:
        assert stat.S_IMODE(target.stat().st_mode) == 0o600  # a new file is private
        target.chmod(0o640)
    replace_file(target, b"a = 2\n", mode=0o600)
    assert target.read_bytes() == b"a = 2\n"
    if POSIX_MODES:
        assert stat.S_IMODE(target.stat().st_mode) == 0o640  # an existing one keeps its bits
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_a_failed_replace_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "cache.json"
    replace_file(target, b"old", mode=0o644)

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("xllama_remote.api.atomic.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        replace_file(target, b"new")
    assert target.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache.json"]

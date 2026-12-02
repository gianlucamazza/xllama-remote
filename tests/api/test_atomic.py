# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from xllama_remote.api.atomic import DIR_HANDLES, POSIX_MODES, replace_file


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

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("xllama_remote.api.atomic.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        replace_file(target, b"new")
    assert target.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache.json"]


def test_verify_runs_before_writing_and_before_the_rename(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    calls: list[list[str]] = []

    def verify() -> None:
        calls.append(sorted(p.name for p in tmp_path.iterdir()))
        if len(calls) == 2:
            raise PermissionError("moved")

    with pytest.raises(PermissionError, match="moved"):
        replace_file(target, b"new", verify=verify)
    assert calls[0] == ["a.txt"] and len(calls[1]) == 2  # the temporary file, written
    assert target.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt"]


@pytest.mark.skipif(not DIR_HANDLES, reason="writes through paths here, not a folder handle")
def test_a_folder_moved_during_the_write_is_not_renamed_into(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, elsewhere = tmp_path / "d", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    real_fsync = os.fsync

    def fsync_then_move(fd: int) -> None:
        real_fsync(fd)
        folder.rename(tmp_path / "moved")
        folder.symlink_to(elsewhere, target_is_directory=True)

    monkeypatch.setattr("xllama_remote.api.atomic.os.fsync", fsync_then_move)
    with pytest.raises(FileNotFoundError, match="was moved"):
        replace_file(folder / "a.txt", b"new")
    assert list(elsewhere.iterdir()) == [] and list((tmp_path / "moved").iterdir()) == []

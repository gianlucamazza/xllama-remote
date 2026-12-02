# SPDX-License-Identifier: MIT
"""write_file and edit_file replace a file in one rename, only where they checked."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from xllama_remote.api import atomic
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import ToolContext, ToolError
from xllama_remote.harness.tools.builtin import edit_file, write_file

OLD = "old line\n" * 2000
NEW = "new line\n" * 2000


def _ctx(cwd: Path) -> ToolContext:
    return ToolContext(cwd, Permissions(cwd=cwd, mode="yolo"))


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_a_write_that_fails_half_way_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    target.write_text(OLD)
    real_fdopen = os.fdopen

    class HalfWritten:
        """A disk that fills up after half the new contents."""

        def __init__(self, fd: int, mode: str) -> None:
            self.stream = real_fdopen(fd, mode)

        def __enter__(self) -> HalfWritten:
            return self

        def __exit__(self, *exc: object) -> None:
            self.stream.close()

        def write(self, data: bytes) -> int:
            self.stream.write(data[: len(data) // 2])
            self.stream.flush()
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(atomic.os, "fdopen", HalfWritten)
    with pytest.raises(OSError, match="No space"):
        write_file({"path": "a.txt", "content": NEW}, _ctx(tmp_path))
    assert target.read_text() == OLD
    assert _names(tmp_path) == ["a.txt"]  # no temporary file left either


def test_an_edit_interrupted_before_the_rename_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    target.write_text(OLD + "tail\n")

    def interrupt(fd: int) -> None:
        raise KeyboardInterrupt  # Ctrl+C while the new contents reach the disk

    monkeypatch.setattr(atomic.os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt):
        edit_file({"path": "a.txt", "old": "tail", "new": "TAIL"}, _ctx(tmp_path))
    assert target.read_text() == OLD + "tail\n"
    assert _names(tmp_path) == ["a.txt"]


def test_the_new_contents_appear_in_full(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    write_file({"path": "d/a.txt", "content": NEW}, ctx)
    assert (tmp_path / "d" / "a.txt").read_text() == NEW
    edit_file({"path": "d/a.txt", "old": NEW, "new": OLD}, ctx)
    assert (tmp_path / "d" / "a.txt").read_text() == OLD
    assert _names(tmp_path / "d") == ["a.txt"]


def _swap_after_check(ctx: ToolContext, swap: Callable[[], None], mp: pytest.MonkeyPatch) -> None:
    """Run ``swap`` right after the tool resolved and checked its path."""
    resolve = ctx.permissions.resolve_path

    def resolve_then_swap(raw: object) -> Path:
        path = resolve(raw)
        swap()
        return path

    mp.setattr(ctx.permissions, "resolve_path", resolve_then_swap)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "a.txt").write_text("outside\n")
    return folder


def test_a_folder_swapped_for_a_symlink_out_of_cwd_is_refused(
    tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "proj"
    (cwd / "sub").mkdir(parents=True)
    ctx = _ctx(cwd)

    def swap() -> None:
        (cwd / "sub").rename(cwd / "was-sub")
        (cwd / "sub").symlink_to(outside, target_is_directory=True)

    _swap_after_check(ctx, swap, monkeypatch)
    with pytest.raises(ToolError, match="changed after the permission check"):
        write_file({"path": "sub/a.txt", "content": "pwned\n"}, ctx)
    assert (outside / "a.txt").read_text() == "outside\n"
    assert _names(outside) == ["a.txt"]  # not even a temporary file


def test_a_file_swapped_for_a_symlink_out_of_cwd_is_refused(
    tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "proj"
    cwd.mkdir()
    (cwd / "a.txt").write_text("inside\n")
    for tool, args in (
        (write_file, {"path": "a.txt", "content": "pwned\n"}),
        (edit_file, {"path": "a.txt", "old": "inside", "new": "pwned"}),
    ):
        ctx = _ctx(cwd)

        def swap() -> None:
            (cwd / "a.txt").unlink()
            (cwd / "a.txt").symlink_to(outside / "a.txt")

        _swap_after_check(ctx, swap, monkeypatch)
        with pytest.raises(ToolError, match="changed after the permission check"):
            tool(args, ctx)
        assert (outside / "a.txt").read_text() == "outside\n"
        (cwd / "a.txt").unlink()
        (cwd / "a.txt").write_text("inside\n")


@pytest.mark.skipif(not atomic.DIR_HANDLES, reason="writes through paths here, not a folder handle")
def test_a_swap_between_the_last_checks_is_refused_before_the_rename(
    tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second check runs after the slow part (writing, fsync), just before
    the rename, which is where a swap is most likely to land."""
    cwd = tmp_path / "proj"
    (cwd / "sub").mkdir(parents=True)
    real_fsync = os.fsync

    def fsync_then_swap(fd: int) -> None:
        real_fsync(fd)
        (cwd / "sub").rename(cwd / "was-sub")
        (cwd / "sub").symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(atomic.os, "fsync", fsync_then_swap)
    with pytest.raises(ToolError, match="changed after the permission check"):
        write_file({"path": "sub/a.txt", "content": "pwned\n"}, _ctx(cwd))
    assert (outside / "a.txt").read_text() == "outside\n"
    assert _names(outside) == ["a.txt"]
    assert _names(cwd / "was-sub") == []  # the temporary file was removed


def test_a_symlink_inside_cwd_is_still_written_through(tmp_path: Path) -> None:
    (tmp_path / "real.txt").write_text("a\n")
    (tmp_path / "link.txt").symlink_to("real.txt")
    edit_file({"path": "link.txt", "old": "a", "new": "b"}, _ctx(tmp_path))
    assert (tmp_path / "real.txt").read_text() == "b\n"
    assert (tmp_path / "link.txt").is_symlink()


@pytest.mark.skipif(not atomic.POSIX_MODES, reason="permission bits are not enforced here")
def test_an_existing_files_mode_is_kept_and_a_new_one_follows_the_umask(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    script = tmp_path / "run.sh"
    script.write_text("echo hi\n")
    script.chmod(0o750)
    write_file({"path": "run.sh", "content": "echo bye\n"}, ctx)
    assert stat.S_IMODE(script.stat().st_mode) == 0o750
    edit_file({"path": "run.sh", "old": "bye", "new": "ciao"}, ctx)
    assert stat.S_IMODE(script.stat().st_mode) == 0o750
    umask = os.umask(0o022)
    os.umask(umask)
    write_file({"path": "new.txt", "content": "x"}, ctx)
    assert stat.S_IMODE((tmp_path / "new.txt").stat().st_mode) == 0o666 & ~umask

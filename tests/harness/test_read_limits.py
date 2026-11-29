# SPDX-License-Identifier: MIT
"""File tools read a bounded amount: a huge file or line cannot exhaust memory."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import pytest

from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import ToolContext, ToolError, get_tools
from xllama_remote.harness.tools.builtin import MAX_LINE_CHARS, MAX_READ_LINES

BIG = 8 * 1024 * 1024  # 8 MiB


def _ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(tmp_path, Permissions(cwd=tmp_path))


def _tool(name: str) -> object:
    return {t.name: t for t in get_tools("all")}[name]


def _peak(fn: object) -> tuple[str, int]:
    tracemalloc.start()
    try:
        out = fn()  # type: ignore[operator]
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_read_file_of_one_huge_line_stays_small(tmp_path: Path) -> None:
    (tmp_path / "dump.bin").write_bytes(b"x" * BIG)
    out, peak = _peak(lambda: _tool("read_file").run({"path": "dump.bin"}, _ctx(tmp_path)))  # type: ignore[attr-defined]
    assert peak < BIG // 4
    assert out.startswith("    1  " + "x" * MAX_LINE_CHARS)
    assert f"[line cut at {MAX_LINE_CHARS} characters]" in out
    assert len(out) < MAX_LINE_CHARS + 200


def test_read_file_of_many_lines_counts_the_rest_without_keeping_it(tmp_path: Path) -> None:
    n = BIG // 10
    (tmp_path / "log.txt").write_bytes(b"line 1234\n" * n)
    out, peak = _peak(lambda: _tool("read_file").run({"path": "log.txt"}, _ctx(tmp_path)))  # type: ignore[attr-defined]
    assert peak < BIG // 4
    assert out.count("\n") == MAX_READ_LINES  # 200 lines, then the note
    more = n - MAX_READ_LINES
    assert out.endswith(f"[{more} more lines; call read_file with offset={MAX_READ_LINES + 1}]")


def test_read_file_offset_and_short_lines_are_unchanged(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\r\nthree")
    out = _tool("read_file").run({"path": "a.txt", "offset": 2}, _ctx(tmp_path))  # type: ignore[attr-defined]
    assert out == "    2  two\n    3  three"


def test_grep_streams_a_huge_file(tmp_path: Path) -> None:
    (tmp_path / "big.log").write_bytes(b"noise\n" * (BIG // 6) + b"needle here\n")
    out, peak = _peak(lambda: _tool("grep").run({"pattern": "needle"}, _ctx(tmp_path)))  # type: ignore[attr-defined]
    assert peak < BIG // 4
    assert out == f"big.log:{BIG // 6 + 1}: needle here"


def test_grep_skips_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"needle\n\xff\xfe\n")
    (tmp_path / "b.txt").write_text("needle\n")
    out = _tool("grep").run({"pattern": "needle"}, _ctx(tmp_path))  # type: ignore[attr-defined]
    assert out == "b.txt:1: needle"


def test_edit_file_on_binary_says_it_edits_text_only(tmp_path: Path) -> None:
    (tmp_path / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    with pytest.raises(ToolError, match="img.png is not UTF-8 text"):
        _tool("edit_file").run({"path": "img.png", "old": "a", "new": "b"}, _ctx(tmp_path))  # type: ignore[attr-defined]

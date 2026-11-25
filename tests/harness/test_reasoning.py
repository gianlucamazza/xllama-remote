# SPDX-License-Identifier: MIT
from __future__ import annotations

from xllama_remote.harness.reasoning import ThinkSplitter, strip


def test_strip_closed_and_unclosed() -> None:
    assert strip("<think>\nhmm\n</think>\nCiao!") == "Ciao!"
    assert strip("<think>still thinking") == ""
    assert strip("plain") == "plain"


def test_splitter_handles_tags_split_across_pieces() -> None:
    s = ThinkSplitter()
    parts: list[tuple[bool, str]] = []
    for piece in ["<thi", "nk>The user", " says</th", "ink>\nCiao", "!"]:
        parts += s.feed(piece)
    parts += s.flush()
    thinking = "".join(t for inside, t in parts if inside)
    answer = "".join(t for inside, t in parts if not inside)
    assert thinking == "The user says" and answer == "Ciao!"

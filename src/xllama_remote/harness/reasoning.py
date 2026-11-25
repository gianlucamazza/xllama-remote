# SPDX-License-Identifier: MIT
"""Reasoning blocks (``<think>…</think>``) emitted inline by thinking models.

Qwen3, DeepSeek-R1, LFM2.5 thinking and gpt-oss-style models put their
reasoning in the reply text. The harness shows it dimmed (or hides it) and
never feeds it back into the history: it is long, and small context windows
need the room for the conversation.
"""

from __future__ import annotations

import re

OPEN, CLOSE = "<think>", "</think>"
BLOCK = re.compile(r"<think>.*?(</think>|$)\s*", re.DOTALL)


def strip(text: str) -> str:
    """Remove reasoning blocks (an unclosed one runs to the end)."""
    return BLOCK.sub("", text).strip() if OPEN in text else text


class ThinkSplitter:
    """Split streamed pieces into (thinking, answer) parts across chunk borders."""

    def __init__(self) -> None:
        self.inside = False
        self._buf = ""

    def feed(self, piece: str) -> list[tuple[bool, str]]:
        self._buf += piece
        out: list[tuple[bool, str]] = []
        while self._buf:
            tag = CLOSE if self.inside else OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                if idx:
                    out.append((self.inside, self._buf[:idx]))
                self._buf = self._buf[idx + len(tag) :]
                self.inside = not self.inside
                if not self.inside:
                    self._buf = self._buf.lstrip("\n")
                continue
            # Keep a possible partial tag for the next piece.
            keep = next((n for n in range(len(tag) - 1, 0, -1) if self._buf.endswith(tag[:n])), 0)
            emit = self._buf[: len(self._buf) - keep]
            if emit:
                out.append((self.inside, emit))
            self._buf = self._buf[len(emit) :]
            break
        return out

    def flush(self) -> list[tuple[bool, str]]:
        rest, self._buf = self._buf, ""
        return [(self.inside, rest)] if rest else []

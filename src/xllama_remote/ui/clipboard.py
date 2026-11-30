# SPDX-License-Identifier: MIT
"""Copy to the clipboard through the terminal (OSC 52).

The terminal sets its clipboard, so it also works over SSH and needs no
helper program; terminals that do not support OSC 52 (or have it off) ignore
the sequence. Inside tmux, ``set -g set-clipboard on`` passes it through."""

from __future__ import annotations

import base64

LIMIT = 100_000  # characters; some terminals drop longer sequences


def osc52(text: str) -> str:
    data = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"\x1b]52;c;{data}\x07"

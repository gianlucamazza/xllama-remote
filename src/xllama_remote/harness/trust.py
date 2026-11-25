# SPDX-License-Identifier: MIT
"""Workspace trust: tools act only in folders the user has trusted.

Same idea as Claude Code's "Do you trust the files in this folder?" and
Codex's trusted projects. A folder is trusted when it, or a parent, is in
``[trust] dirs``. The home directory itself is never trusted implicitly:
an agent with file tools there sees every dotfile and project at once.
"""

from __future__ import annotations

from pathlib import Path


def is_home(cwd: Path) -> bool:
    return cwd.resolve() == Path.home().resolve()


def is_trusted(cwd: Path, trusted: list[Path]) -> bool:
    here = cwd.resolve()
    for root in trusted:
        root = root.resolve()
        if root == Path.home().resolve() and here != root:
            continue  # trusting ~ itself must not trust every folder under it
        if here == root or root in here.parents:
            return True
    return False

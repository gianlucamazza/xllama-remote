# SPDX-License-Identifier: MIT
"""Workspace trust: tools act only in folders the user has trusted.

A trusted folder includes its descendants. A home grant covers ordinary
workspaces below it while respecting the file tools' protected paths.
"""

from __future__ import annotations

from pathlib import Path

from xllama_remote.harness.permissions import Permissions


def is_trusted(cwd: Path, trusted: list[Path]) -> bool:
    here = cwd.resolve()
    home = Path.home().resolve()
    for entry in trusted:
        root = entry.resolve()
        if here == root:
            return True
        if root in here.parents:
            if root == home and Permissions(root).check_path(here, "write") is not None:
                continue
            return True
    return False

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Print the CHANGELOG section of one version: the GitHub Release notes.

Usage: release_notes.py VERSION [CHANGELOG]. Exit 1 when the version has no
section, so a release is never published with empty or wrong notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def section(changelog: str, version: str) -> str | None:
    """The body under ``## [VERSION]`` (and its date or label) up to the next ``## [``."""
    head = re.compile(rf"^## \[{re.escape(version)}\](?:\s.*)?$", re.M)
    found = head.search(changelog)
    if found is None:
        return None
    rest = changelog[found.end() :]
    nxt = re.search(r"^## \[", rest, re.M)
    body = (rest[: nxt.start()] if nxt else rest).strip()
    return body or None


def main(argv: list[str]) -> int:
    if not 2 <= len(argv) <= 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    version = argv[1].removeprefix("v")
    path = Path(argv[2]) if len(argv) == 3 else Path(__file__).resolve().parents[1] / "CHANGELOG.md"
    body = section(path.read_text(encoding="utf-8"), version)
    if body is None:
        print(f"CHANGELOG has no section for {version}", file=sys.stderr)
        return 1
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

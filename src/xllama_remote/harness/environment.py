# SPDX-License-Identifier: MIT
"""The environment block sent with every request, built fresh each turn.

Same idea as Codex's ``<environment_context>`` (cwd, shell, current_date,
timezone) and Claude Code's env block: facts the model cannot know, in a
fixed machine-readable shape, never stored in the session. Dates are ISO
8601 with offset plus an IANA zone, so models do not have to translate or
guess (the user asked "che ore sono?" and got "Sono 24 ore").
"""

from __future__ import annotations

import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Literal

Placement = Literal["user", "system", "off"]
PLACEMENTS: tuple[Placement, ...] = ("user", "system", "off")
# Chosen by `xlr model eval` (suite v1, Series S, 2026-11-25), not by hand:
#   env-user   lfm25-350m 45 · lfm25-1.2b 50 · llama32-3b 40 · lfm25-8b-a1b 55 (/57)
#   env-system lfm25-350m 51 · lfm25-1.2b 50 · llama32-3b 29 (irrelevance 5/14)
# The effect is model-dependent; "user" (Codex style) wins on the total.
DEFAULT_PLACEMENT: Placement = "user"


def iana_timezone() -> str | None:
    """The IANA zone name (``Europe/Rome``) from ``TZ`` or ``/etc/localtime``."""
    tz = os.environ.get("TZ", "").lstrip(":")
    if "/" in tz:
        return tz
    try:
        target = Path("/etc/localtime").resolve()
    except OSError:
        return None
    parts = target.parts
    if "zoneinfo" in parts:
        return "/".join(parts[parts.index("zoneinfo") + 1 :]) or None
    return None


def _git_repo(cwd: Path) -> bool:
    return any((p / ".git").exists() for p in (cwd, *cwd.parents))


def block(cwd: Path | None, *, now: datetime | None = None) -> str:
    # Local time with its offset; an aware ``now`` is kept as given.
    moment = (
        now if now is not None and now.tzinfo is not None else (now or datetime.now()).astimezone()
    )
    lines = ["<environment_context>"]
    if cwd is not None:
        lines.append(f"  <cwd>{cwd}</cwd>")
        lines.append(f"  <git_repo>{'yes' if _git_repo(cwd) else 'no'}</git_repo>")
    lines.append(f"  <current_date>{moment.isoformat(timespec='minutes')}</current_date>")
    zone = iana_timezone()
    if zone:
        lines.append(f"  <timezone>{zone}</timezone>")
    lines.append(f"  <os>{platform.system()} {platform.release()}</os>")
    lines.append("</environment_context>")
    return "\n".join(lines)

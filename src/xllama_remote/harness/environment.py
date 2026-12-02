# SPDX-License-Identifier: MIT
"""The environment block: built once per turn and kept in the conversation.

Same idea as Codex's ``<environment_context>`` (cwd, shell, current_date,
timezone) and Claude Code's env block: facts the model cannot know, in a
fixed machine-readable shape. Dates are ISO 8601 with offset plus an IANA
zone, so models do not have to translate or guess (the user asked "che ore
sono?" and got "Sono 24 ore").

With the default placement the block is a user message just before the
turn's own message, stored with the turn as Codex stores its context items.
The conversation is then append-only: each request starts with the previous
one byte for byte, so a server that reuses the cached prompt prefix
(llama.cpp, xllama) evaluates only the new turn. Re-inserting a fresh block
before the latest message moved the point where requests differ back to the
previous turn; on hybrid models (LFM2), which can only restore saved
checkpoints, that cost 500-700 re-evaluated tokens per turn instead of ~125
(local LFM2.5-1.2B, llama.cpp, 2026-11-26).

The working folder and whether it is in a git repository are facts for the
agent path only, whose tools act in that folder. Plain chat has no tools, so
its block carries what the model can use without them (date, zone, OS): given
the folder, lfm25-350m answered "what files are here?" with the path, and
read ``<git_repo>no</git_repo>`` as a file named "no" (suite v1, Series S,
2026-12-02). The git fact is a sentence for the same reason: a bare yes/no
next to a path reads as a name.
"""

from __future__ import annotations

import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Literal

# "user": a stored user message just before each turn's own message.
# "system": in the system message (it changes every minute, so the server
#           re-evaluates the whole prompt each turn).
Placement = Literal["user", "system", "off"]
PLACEMENTS: tuple[Placement, ...] = ("user", "system", "off")
TAG = "<environment_context>"
# Chosen by `xlr model eval` (suite v1, Series S, 2026-11-25), not by hand:
#   env-user   lfm25-350m 45 · lfm25-1.2b 50 · llama32-3b 40 · lfm25-8b-a1b 55 (/57)
#   env-system lfm25-350m 51 · lfm25-1.2b 50 · llama32-3b 29 (irrelevance 5/14)
# The effect is model-dependent; "user" (Codex style) wins on the total.
# Remeasured on Series S (1.12.0.3509, 2026-12-02), suite v1:
#   lfm25-350m  env-user 181/320 · env-system 215/320 (2 trials; abstention
#               6/42 against 24/42): its catalogue entry chooses "system"
#   lfm25-1.2b  env-user 119/160 · env-system 118/160 (irrelevance 14 against
#               22/26, retrieval 26 against 15/37): no gain, it keeps the default
# A model's own choice lives in its profile (ModelProfile.environment).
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


GIT_INSIDE = "cwd is inside a git repository"
GIT_OUTSIDE = "cwd is not inside a git repository"


def block(cwd: Path | None, *, now: datetime | None = None) -> str:
    """The block; ``cwd`` (the agent's folder) adds it and its git fact, and
    plain chat passes ``None``."""
    # Local time with its offset; an aware ``now`` is kept as given.
    moment = (
        now if now is not None and now.tzinfo is not None else (now or datetime.now()).astimezone()
    )
    lines = [TAG]
    if cwd is not None:
        lines.append(f"  <cwd>{cwd}</cwd>")
        lines.append(f"  <git>{GIT_INSIDE if _git_repo(cwd) else GIT_OUTSIDE}</git>")
    lines.append(f"  <current_date>{moment.isoformat(timespec='minutes')}</current_date>")
    zone = iana_timezone()
    if zone:
        lines.append(f"  <timezone>{zone}</timezone>")
    lines.append(f"  <os>{platform.system()} {platform.release()}</os>")
    lines.append("</environment_context>")
    return "\n".join(lines)


def message(cwd: Path | None) -> dict[str, str]:
    """The block as the user message stored before a turn (``cwd`` as in
    :func:`block`)."""
    return {"role": "user", "content": block(cwd)}


def is_block(entry: dict[str, object]) -> bool:
    """A stored environment block (a user message that starts with the tag)."""
    content = entry.get("content")
    return entry.get("role") == "user" and isinstance(content, str) and content.startswith(TAG)

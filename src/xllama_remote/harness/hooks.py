# SPDX-License-Identifier: MIT
"""User hooks around tool calls.

A hook is a shell command from ``[[hooks]]`` in config.toml. It receives a
JSON payload on stdin (``event``, ``tool``, ``arguments`` and, for
``post_tool``, ``result``). Exit code 2 from a ``pre_tool`` hook blocks the
call, and its stderr is shown to the model; other non-zero exits are logged
and ignored.
"""

from __future__ import annotations

import fnmatch
import json
import subprocess
from dataclasses import dataclass
from typing import Any, Literal

Event = Literal["pre_tool", "post_tool"]
HOOK_TIMEOUT_S = 30
BLOCK_EXIT = 2


@dataclass(frozen=True)
class HookSpec:
    event: Event
    command: str
    matcher: str = "*"

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> HookSpec | None:
        event, command = raw.get("event"), raw.get("command")
        if event not in ("pre_tool", "post_tool") or not isinstance(command, str):
            return None
        matcher = raw.get("matcher")
        return cls(event, command, matcher if isinstance(matcher, str) else "*")


@dataclass(frozen=True)
class HookResult:
    block: bool = False
    message: str = ""
    warnings: tuple[str, ...] = ()


def run(event: Event, payload: dict[str, Any], hooks: list[HookSpec]) -> HookResult:
    tool = str(payload.get("tool", ""))
    data = json.dumps({"event": event, **payload})
    warnings: list[str] = []
    for hook in hooks:
        if hook.event != event or not fnmatch.fnmatchcase(tool, hook.matcher):
            continue
        try:
            proc = subprocess.run(
                hook.command,
                shell=True,
                input=data,
                capture_output=True,
                text=True,
                timeout=HOOK_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            warnings.append(f"hook {hook.command!r} timed out")
            continue
        if proc.returncode == BLOCK_EXIT and event == "pre_tool":
            reason = proc.stderr.strip() or f"blocked by hook {hook.command!r}"
            return HookResult(True, reason, tuple(warnings))
        if proc.returncode != 0:
            warnings.append(f"hook {hook.command!r} exited {proc.returncode}")
    return HookResult(False, "", tuple(warnings))

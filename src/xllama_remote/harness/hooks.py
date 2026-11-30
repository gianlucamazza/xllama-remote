# SPDX-License-Identifier: MIT
"""User hooks around tool calls.

A hook is a shell command from ``[[hooks]]`` in config.toml. It receives a
JSON payload on stdin (``event``, ``tool``, ``arguments``, ``cwd`` and, for
``post_tool``, ``result``) and runs in the agent's working folder: the
session's folder in the daemon, not the folder the daemon started in. Exit
code 2 from a ``pre_tool`` hook blocks the call, and its stderr is shown to the
model, as does a ``pre_tool`` hook that cannot start (a guard that cannot run
lets nothing through); other non-zero exits are logged and ignored. A hook
runs in a process group of its own, killed when it is done, when it times
out and when the turn is cancelled (:mod:`xllama_remote.harness.procs`).
"""

from __future__ import annotations

import fnmatch
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from xllama_remote.harness import procs
from xllama_remote.harness.cancel import CancelToken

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


def run(
    event: Event,
    payload: dict[str, Any],
    hooks: list[HookSpec],
    *,
    cwd: Path,
    cancel: CancelToken | None = None,
) -> HookResult:
    tool = str(payload.get("tool", ""))
    data = json.dumps({"event": event, **payload})
    warnings: list[str] = []
    for hook in hooks:
        if hook.event != event or not fnmatch.fnmatchcase(tool, hook.matcher):
            continue
        try:
            proc = procs.run(
                hook.command, shell=True, input=data, cwd=cwd, timeout=HOOK_TIMEOUT_S, cancel=cancel
            )
        except subprocess.TimeoutExpired:
            reason = f"hook {hook.command!r} timed out"
            if event == "pre_tool":  # a guard that did not answer lets nothing through
                return HookResult(True, reason, tuple(warnings))
            warnings.append(reason)
            continue
        except OSError as exc:  # the folder is gone, or no shell to start
            reason = f"hook {hook.command!r} could not start: {exc}"
            if event == "pre_tool":  # a guard that cannot run does not let the call through
                return HookResult(True, reason, tuple(warnings))
            warnings.append(reason)
            continue
        if proc.returncode == BLOCK_EXIT and event == "pre_tool":
            reason = proc.stderr.strip() or f"blocked by hook {hook.command!r}"
            return HookResult(True, reason, tuple(warnings))
        if proc.returncode != 0:
            warnings.append(f"hook {hook.command!r} exited {proc.returncode}")
    return HookResult(False, "", tuple(warnings))

# SPDX-License-Identifier: MIT
"""Permission engine for tool calls proposed by the model.

Rules are enforced here, in code, never in the prompt: a 350M–3B model is
easily steered by text inside a tool result. Evaluation order:

1. ``deny`` patterns always win, in every mode;
2. paths must resolve inside the working directory (symlinks included);
3. protected paths (``.git``, ``.ssh``, ``.aws``, ``.gnupg``, ``.env``…) are
   never written, and secret stores are never read, in every mode;
4. ``read`` tools are allowed;
5. ``write`` tools ask, unless mode is ``accept-edits`` or ``yolo``;
6. ``exec`` tools ask, unless the command matches ``allow_shell`` (and has no
   shell metacharacters) or mode is ``yolo``.

With no interactive approver (``ask=None``: piped stdin, CI) anything that
would ask is denied, so a non-TTY run can never block or escalate.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Mode = Literal["default", "accept-edits", "yolo"]
Risk = Literal["read", "write", "exec"]

NO_WRITE_PARTS = frozenset({".git", ".ssh", ".aws", ".gnupg", ".xlr", ".env", ".netrc"})
NO_READ_PARTS = frozenset({".ssh", ".aws", ".gnupg", ".env", ".netrc"})
SHELL_META = re.compile(r"[;&|`<>]|\$\(|\n")


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


class PathEscape(ValueError):
    """A tool path resolved outside the working directory."""


@dataclass
class Permissions:
    cwd: Path
    mode: Mode = "default"
    allow_shell: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    ask: Callable[[str], bool] | None = None

    def __post_init__(self) -> None:
        self.cwd = self.cwd.resolve()

    def resolve_path(self, raw: object) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise PathEscape("path must be a non-empty string")
        candidate = (self.cwd / raw.strip()).resolve()
        if candidate != self.cwd and self.cwd not in candidate.parents:
            raise PathEscape(f"{raw!r} is outside the working directory")
        return candidate

    def _relative_parts(self, path: Path) -> set[str]:
        return set(path.relative_to(self.cwd).parts)

    def _denied_by_pattern(self, tool: str, target: str) -> str | None:
        for pattern in self.deny:
            if fnmatch.fnmatchcase(target, pattern) or fnmatch.fnmatchcase(
                f"{tool}:{target}", pattern
            ):
                return f"matches deny rule {pattern!r}"
        return None

    def check(self, tool: str, risk: Risk, args: dict[str, Any], summary: str = "") -> Decision:
        target = str(args.get("command") if risk == "exec" else args.get("path", "."))
        denied = self._denied_by_pattern(tool, target)
        if denied:
            return Decision(False, denied)

        if risk != "exec":
            try:
                path = self.resolve_path(args.get("path", "."))
            except PathEscape as exc:
                return Decision(False, str(exc))
            parts = self._relative_parts(path)
            if risk == "write" and parts & NO_WRITE_PARTS:
                return Decision(False, f"{target!r} is a protected path")
            if parts & NO_READ_PARTS:
                return Decision(False, f"{target!r} may hold secrets")

        if risk == "read":
            return Decision(True, "read inside the working directory")
        if risk == "write" and self.mode in ("accept-edits", "yolo"):
            return Decision(True, f"mode {self.mode}")
        if risk == "exec":
            if self.mode == "yolo":
                return Decision(True, "mode yolo")
            if not SHELL_META.search(target) and any(
                fnmatch.fnmatchcase(target, p) for p in self.allow_shell
            ):
                return Decision(True, "matches allow_shell")

        if self.ask is None:
            return Decision(False, "needs approval, but there is no interactive terminal")
        prompt = summary or f"{tool} {target}"
        if self.ask(prompt):
            return Decision(True, "approved by user")
        return Decision(False, "declined by user")

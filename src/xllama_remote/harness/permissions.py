# SPDX-License-Identifier: MIT
"""Permission engine for tool calls proposed by the model.

Rules are enforced here, in code, never in the prompt: a 350M–3B model is
easily steered by text inside a tool result. Evaluation order:

1. ``deny`` patterns always win, in every mode. They match the raw argument
   and, for paths, the resolved cwd-relative path (so ``./x`` and ``/abs/x``
   cannot dodge a rule written as ``x``);
2. paths must resolve inside the working directory (symlinks included);
3. protected paths are never written, and secret stores never read, in every
   mode. Names match case-insensitively and by prefix (``.env.local``,
   ``.envrc``, ``.GIT``), and xlr's own config and data directories are
   protected so the model cannot grant itself shell access through
   ``allow_shell`` or ``[[hooks]]``;
4. ``read`` tools are allowed;
5. ``write`` tools ask, unless mode is ``accept-edits`` or ``yolo``;
6. ``exec`` tools ask, unless the command matches ``allow_shell`` with no
   shell metacharacters and no path-like argument (``/``, ``~``, ``..``,
   ``$``), or mode is ``yolo``. An allowed command then runs in the OS
   sandbox (``sandbox``, see :mod:`xllama_remote.harness.sandbox`);
7. ``mcp`` tools (named ``server.tool``) ask, unless listed in their
   server's ``allow`` or mode is ``yolo``. Paths mean nothing to them: the
   server decides what its tools touch.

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

from xllama_remote.harness.sandbox import SandboxMode

Mode = Literal["default", "accept-edits", "yolo"]
# "mcp": the call runs on an MCP server, outside this process and outside cwd.
Risk = Literal["read", "write", "exec", "mcp"]

# Matched case-insensitively against each path component, exactly or as a
# prefix followed by "." (".env" also covers ".envrc", see protected_part).
NO_WRITE_NAMES = (".git", ".ssh", ".aws", ".gnupg", ".env", ".netrc", ".xlr", ".direnv")
NO_READ_NAMES = (".ssh", ".aws", ".gnupg", ".env", ".netrc")
SHELL_META = re.compile(r"[;&|`<>]|\$\(|\n")
PATHLIKE_ARG = re.compile(r"(^|\s)(/|~)|\.\.|\$")


def protected_part(parts: tuple[str, ...], names: tuple[str, ...]) -> str | None:
    for part in parts:
        low = part.lower()
        for name in names:
            if (
                low == name
                or low.startswith(name + ".")
                or (name == ".env" and low.startswith(name))
            ):
                return part
    return None


def _app_dirs() -> list[Path]:
    from platformdirs import user_config_dir, user_data_dir

    return [
        Path(user_config_dir("xlr", "gianlucamazza")).resolve(),
        Path(user_data_dir("xlr", "gianlucamazza")).resolve(),
    ]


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
    allow_mcp: set[str] = field(default_factory=set)  # "server.tool" that run without asking
    deny: list[str] = field(default_factory=list)
    ask: Callable[[str], bool] | None = None
    protected_dirs: list[Path] = field(default_factory=_app_dirs)
    sandbox: SandboxMode = "auto"  # how run_shell is confined, see harness/sandbox.py
    sandbox_read: list[Path] = field(default_factory=list)  # extra read-only paths in it

    def __post_init__(self) -> None:
        self.cwd = self.cwd.resolve()

    def resolve_path(self, raw: object) -> Path:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            raw = "."  # models often send "" for "here" (seen with lfm25-8b-a1b)
        if not isinstance(raw, str):
            raise PathEscape("path must be a string")
        candidate = (self.cwd / raw.strip()).resolve()
        if candidate != self.cwd and self.cwd not in candidate.parents:
            raise PathEscape(f"{raw!r} is outside the working directory")
        return candidate

    def relative(self, path: Path) -> str:
        return path.relative_to(self.cwd).as_posix() or "."

    def _denied_by_pattern(self, tool: str, *targets: str) -> str | None:
        for pattern in self.deny:
            for target in targets:
                if fnmatch.fnmatchcase(target, pattern) or fnmatch.fnmatchcase(
                    f"{tool}:{target}", pattern
                ):
                    return f"matches deny rule {pattern!r}"
        return None

    def check_path(self, path: Path, risk: Risk) -> str | None:
        """Reason a resolved path inside cwd is off-limits, or None."""
        for root in self.protected_dirs:
            if path == root or root in path.parents:
                return "is xlr's own config or data"
        parts = path.relative_to(self.cwd).parts
        if risk == "write" and (hit := protected_part(parts, NO_WRITE_NAMES)):
            return f"is a protected path ({hit})"
        if hit := protected_part(parts, NO_READ_NAMES):
            return f"may hold secrets ({hit})"
        return None

    def readable(self, path: Path) -> bool:
        """For tools that walk directories: may this file be read?"""
        try:
            resolved = path.resolve()
            if resolved != self.cwd and self.cwd not in resolved.parents:
                return False
        except OSError:
            return False
        return self.check_path(resolved, "read") is None

    def check(self, tool: str, risk: Risk, args: dict[str, Any], summary: str = "") -> Decision:
        if risk == "mcp":
            return self._check_mcp(tool, summary)
        raw = str(args.get("command") if risk == "exec" else args.get("path", "."))
        targets = [raw]
        if risk != "exec":
            try:
                path = self.resolve_path(args.get("path", "."))
            except PathEscape as exc:
                return Decision(False, str(exc))
            targets.append(self.relative(path))
        denied = self._denied_by_pattern(tool, *targets)
        if denied:
            return Decision(False, denied)
        if risk != "exec":
            reason = self.check_path(path, risk)
            if reason:
                return Decision(False, f"{raw!r} {reason}")

        if risk == "read":
            return Decision(True, "read inside the working directory")
        if risk == "write" and self.mode in ("accept-edits", "yolo"):
            return Decision(True, f"mode {self.mode}")
        if risk == "exec":
            if self.mode == "yolo":
                return Decision(True, "mode yolo")
            if (
                not SHELL_META.search(raw)
                and not PATHLIKE_ARG.search(raw)
                and any(fnmatch.fnmatchcase(raw, p) for p in self.allow_shell)
            ):
                return Decision(True, "matches allow_shell")

        return self._ask(summary or f"{tool} {raw}")

    def _check_mcp(self, tool: str, summary: str) -> Decision:
        denied = self._denied_by_pattern(tool, tool)
        if denied:
            return Decision(False, denied)
        if tool in self.allow_mcp:
            return Decision(True, "listed in the server's allow")
        if self.mode == "yolo":
            return Decision(True, "mode yolo")
        return self._ask(summary or tool)

    def _ask(self, summary: str) -> Decision:
        if self.ask is None:
            return Decision(False, "needs approval, but there is no interactive terminal")
        if self.ask(summary):
            return Decision(True, "approved by user")
        return Decision(False, "declined by user")

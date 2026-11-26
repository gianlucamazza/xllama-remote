# SPDX-License-Identifier: MIT
"""Built-in tools: files and shell, confined to the working directory."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

from xllama_remote.harness import sandbox
from xllama_remote.harness.context import truncate_text
from xllama_remote.harness.permissions import NO_READ_NAMES, NO_WRITE_NAMES, PathEscape
from xllama_remote.harness.tools.registry import Tool, ToolContext, ToolError

MAX_READ_LINES = 200
MAX_ENTRIES = 200
MAX_MATCHES = 50
SHELL_TIMEOUT_S = 60
SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache"}


def _path(args: dict[str, Any], ctx: ToolContext, key: str = "path") -> Path:
    try:
        return ctx.permissions.resolve_path(args.get(key, "."))
    except PathEscape as exc:
        raise ToolError(str(exc)) from exc


def _rel(path: Path, ctx: ToolContext) -> str:
    rel = path.relative_to(ctx.permissions.cwd).as_posix()
    return rel or "."


def _not_a_file(path: Path, given: str) -> ToolError:
    """Actionable: small models answer "read the file" with path="." or a made-up name."""
    if path.is_dir():
        return ToolError(
            f"{given} is a directory, not a file: list_dir shows its files; "
            "if the user did not say which file, ask them"
        )
    return ToolError(
        f"{given} does not exist: check the name with list_dir; do not guess a file name"
    )


def read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    if not path.is_file():
        raise _not_a_file(path, args["path"])
    offset = max(int(args.get("offset", 1)), 1)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    chunk = lines[offset - 1 : offset - 1 + MAX_READ_LINES]
    body = "\n".join(f"{n:>5}  {line}" for n, line in enumerate(chunk, start=offset))
    more = len(lines) - (offset - 1 + len(chunk))
    if more > 0:
        body += f"\n[{more} more lines; call read_file with offset={offset + len(chunk)}]"
    return body or "(empty file)"


def list_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    """Like ``ls``: hidden entries only with ``all``; secret stores never."""
    path = _path(args, ctx)
    if not path.is_dir():
        raise ToolError(f"{args.get('path', '.')} is not a directory")
    show_hidden = bool(args.get("all"))
    entries, hidden, withheld = [], 0, 0
    for p in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
        if not ctx.permissions.readable(p):
            withheld += 1  # secret stores, symlinks out of cwd: not even the name
        elif p.name.startswith(".") and not show_hidden:
            hidden += 1
        else:
            entries.append(p)
    names = [p.name + ("/" if p.is_dir() else "") for p in entries[:MAX_ENTRIES]]
    if len(entries) > MAX_ENTRIES:
        names.append(f"[{len(entries) - MAX_ENTRIES} more]")
    notes = []
    if hidden:
        notes.append(f"{hidden} hidden entries not shown (all=true to include)")
    if withheld:
        notes.append(f"{withheld} protected entries withheld")
    header = f"Directory: {path}" + (f" ({'; '.join(notes)})" if notes else "")
    return header + "\n" + ("\n".join(names) or "(no visible entries)")


def grep(args: dict[str, Any], ctx: ToolContext) -> str:
    try:
        regex = re.compile(args["pattern"])
    except re.error as exc:
        raise ToolError(f"bad regex: {exc}") from exc
    root = _path(args, ctx)
    files = [root] if root.is_file() else []
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            files.extend(Path(dirpath) / f for f in filenames)
    hits: list[str] = []
    for file in sorted(files):
        # Each file is checked on its own: the walk must not reach secrets or
        # follow a symlink out of cwd that the root-path check never saw.
        if not ctx.permissions.readable(file):
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for n, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{_rel(file, ctx)}:{n}: {line.strip()[:200]}")
                if len(hits) >= MAX_MATCHES:
                    return "\n".join(hits) + "\n[match limit reached]"
    return "\n".join(hits) or "no matches"


def write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = args["content"]
    path.write_text(data, encoding="utf-8")
    return f"wrote {len(data.encode('utf-8'))} bytes to {_rel(path, ctx)}"


def edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    if not path.is_file():
        raise _not_a_file(path, args["path"])
    text = path.read_text(encoding="utf-8")
    count = text.count(args["old"])
    if count == 0:
        raise ToolError("old text not found; read_file first and copy it exactly")
    if count > 1:
        raise ToolError(f"old text occurs {count} times; include more context to make it unique")
    path.write_text(text.replace(args["old"], args["new"], 1), encoding="utf-8")
    return f"edited {_rel(path, ctx)}"


def run_shell(args: dict[str, Any], ctx: ToolContext) -> str:
    perms = ctx.permissions
    try:
        confined = sandbox.active(perms.sandbox)
    except sandbox.SandboxUnavailable as exc:
        raise ToolError(str(exc)) from exc
    cmd: str | list[str] = args["command"]
    if confined:
        try:
            cmd = sandbox.command(
                args["command"],
                perms.cwd,
                protected_dirs=perms.protected_dirs,
                no_write=NO_WRITE_NAMES,
                no_read=NO_READ_NAMES,
                read_paths=perms.sandbox_read,
                exe=sandbox.probe().reason,
            )
        except sandbox.SandboxRefused as exc:
            raise ToolError(str(exc)) from exc
    try:
        proc = subprocess.run(
            cmd,
            shell=not confined,
            cwd=perms.cwd,
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"timed out after {SHELL_TIMEOUT_S}s") from exc
    out = (proc.stdout + proc.stderr).strip()
    return f"exit {proc.returncode}\n{truncate_text(out)}" if out else f"exit {proc.returncode}"


def get_current_time(args: dict[str, Any], ctx: ToolContext) -> str:
    """Same facts as the environment block, on demand (pattern of the MCP
    reference ``time`` server)."""
    from datetime import datetime

    from xllama_remote.harness.environment import iana_timezone

    now = datetime.now().astimezone()
    zone = iana_timezone() or now.tzname() or ""
    return f"{now.isoformat(timespec='seconds')} {zone}".strip() + f" ({now:%A})"


def _s(desc: str) -> dict[str, str]:
    return {"type": "string", "description": desc}


def _obj(required: list[str], **props: dict[str, str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


def _preview(args: dict[str, Any], key: str, limit: int = 400) -> str:
    text = str(args.get(key, ""))
    return text if len(text) <= limit else text[:limit] + f"… (+{len(text) - limit} chars)"


ALL: list[Tool] = [
    Tool(
        "get_current_time",
        "Get the current local date and time (ISO 8601 with timezone).",
        _obj([]),
        "read",
        get_current_time,
    ),
    Tool(
        "read_file",
        "Read a text file in the current directory. Pass just the file name or a relative path, "
        "e.g. notes.txt. Returns numbered lines.",
        _obj(
            ["path"],
            path=_s("file name or relative path, e.g. notes.txt"),
            offset={"type": "integer", "description": "first line to read, default 1"},
        ),
        "read",
        read_file,
    ),
    Tool(
        "list_dir",
        "List the files in a directory (default: the current directory).",
        _obj(
            [],
            path=_s("relative directory, default ."),
            all={"type": "boolean", "description": "include hidden entries, default false"},
        ),
        "read",
        list_dir,
    ),
    Tool(
        "grep",
        "Find which files contain a word or regex, in the current directory. "
        "Returns path:line: text.",
        _obj(
            ["pattern"],
            pattern=_s("word or regex, e.g. banana"),
            path=_s("relative file or directory, default ."),
        ),
        "read",
        grep,
    ),
    Tool(
        "write_file",
        "Create a file, or replace a whole file, with the given content. "
        "Use a relative path, e.g. notes.txt.",
        _obj(
            ["path", "content"],
            path=_s("relative path, e.g. notes.txt"),
            content=_s("the complete file content"),
        ),
        "write",
        write_file,
        lambda a: f"write_file {a.get('path')}\n---\n{_preview(a, 'content')}",
    ),
    Tool(
        "edit_file",
        "Change a file by replacing one exact piece of its text. Read the file first and "
        "copy the text exactly.",
        _obj(
            ["path", "old", "new"],
            path=_s("relative path, e.g. notes.txt"),
            old=_s("exact text to replace"),
            new=_s("replacement"),
        ),
        "write",
        edit_file,
        lambda a: (
            f"edit_file {a.get('path')}\n--- old\n{_preview(a, 'old')}"
            f"\n+++ new\n{_preview(a, 'new')}"
        ),
    ),
    Tool(
        "run_shell",
        "Run a shell command in the current directory and return its output and exit code.",
        _obj(["command"], command=_s("the command, e.g. git status")),
        "exec",
        run_shell,
        lambda a: f"run_shell: {a.get('command')}",
    ),
]

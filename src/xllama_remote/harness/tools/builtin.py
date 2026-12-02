# SPDX-License-Identifier: MIT
"""Built-in tools: files and shell, confined to the working directory."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

from xllama_remote.api.atomic import replace_file
from xllama_remote.harness import procs, sandbox
from xllama_remote.harness.context import truncate_text
from xllama_remote.harness.permissions import (
    NO_READ_NAMES,
    NO_WRITE_NAMES,
    PathEscape,
    protected_part,
)
from xllama_remote.harness.tools.registry import Tool, ToolContext, ToolError

MAX_READ_LINES = 200
MAX_LINE_CHARS = 2000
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


def _lines(handle: TextIO) -> Iterator[tuple[str, bool]]:
    """Each line without its newline, and whether it was cut: at most
    ``MAX_LINE_CHARS`` of a line are ever held, so a file of one huge line
    (a dump, a minified bundle) cannot use up memory."""
    while line := handle.readline(MAX_LINE_CHARS):
        if line.endswith("\n"):
            yield line[:-1], False
            continue
        cut = len(line) == MAX_LINE_CHARS
        while cut and (rest := handle.readline(MAX_LINE_CHARS)):  # skip the rest
            if rest.endswith("\n"):
                break
        yield line, cut


def read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    if not path.is_file():
        raise _not_a_file(path, args["path"])
    offset = max(int(args.get("offset", 1)), 1)
    shown: list[str] = []
    total = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for total, (line, cut) in enumerate(_lines(handle), start=1):
                if offset <= total < offset + MAX_READ_LINES:
                    note = f" [line cut at {MAX_LINE_CHARS} characters]" if cut else ""
                    shown.append(f"{total:>5}  {line}{note}")
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    body = "\n".join(shown)
    more = total - (offset - 1 + len(shown))
    if more > 0:
        body += f"\n[{more} more lines; call read_file with offset={offset + len(shown)}]"
    return body or "(empty file)"


def list_dir(args: dict[str, Any], ctx: ToolContext) -> str:
    """Like ``ls``: hidden entries only with ``all``; secret stores never."""
    path = _path(args, ctx)
    if not path.is_dir():
        raise ToolError(f"{args.get('path', '.')} is not a directory")
    show_hidden = bool(args.get("all"))
    entries, hidden, withheld = [], 0, 0
    for p in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
        dot = p.name.startswith(".") and not show_hidden
        if not ctx.permissions.readable(p, "list_dir"):
            # Secret stores, symlinks out of cwd: not even the name. A home's
            # other dotfiles are off-limits too, but are reported as hidden.
            if dot and not protected_part((p.name,), NO_READ_NAMES):
                hidden += 1
            else:
                withheld += 1
        elif dot:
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
        if ctx.cancel is not None:
            ctx.cancel.check()  # a long walk stops on a cancel, between files
        # Each file is checked on its own: the walk must not reach secrets, a
        # denied path, or follow a symlink out of cwd the root check never saw.
        if not ctx.permissions.readable(file, "grep"):
            continue
        found: list[str] = []
        try:
            with file.open(encoding="utf-8") as handle:
                for n, (line, _cut) in enumerate(_lines(handle), start=1):
                    if regex.search(line):
                        found.append(f"{_rel(file, ctx)}:{n}: {line.strip()[:200]}")
                        if len(hits) + len(found) >= MAX_MATCHES:
                            return "\n".join(hits + found) + "\n[match limit reached]"
        except (OSError, UnicodeDecodeError):
            continue  # not text: none of its lines count
        hits.extend(found)
    return "\n".join(hits) or "no matches"


def _unchanged(path: Path, given: object) -> None:
    """Refuse a checked path that resolves elsewhere now: a symlink swapped in
    since the permission check, to outside cwd or to a protected entry."""
    if path.resolve() != path:
        raise ToolError(
            f"{given!r} changed after the permission check (a symlink on the way now "
            "leads elsewhere); nothing was written"
        )


def _replace(path: Path, text: str, given: object) -> None:
    """Write ``text`` to the checked ``path`` in one rename (never half a file),
    keeping an existing file's mode. The path is resolved again right before
    the temporary file is made and before the rename."""
    replace_file(path, text.encode("utf-8"), mode=None, verify=lambda: _unchanged(path, given))


def write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = args["content"]
    _replace(path, data, args.get("path"))
    return f"wrote {len(data.encode('utf-8'))} bytes to {_rel(path, ctx)}"


def edit_file(args: dict[str, Any], ctx: ToolContext) -> str:
    path = _path(args, ctx)
    if not path.is_file():
        raise _not_a_file(path, args["path"])
    _unchanged(path, args["path"])  # read only what was checked, too
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"{args['path']} is not UTF-8 text; edit_file only edits text files"
        ) from exc
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    count = text.count(args["old"])
    if count == 0:
        raise ToolError("old text not found; read_file first and copy it exactly")
    if count > 1:
        raise ToolError(f"old text occurs {count} times; include more context to make it unique")
    _replace(path, text.replace(args["old"], args["new"], 1), args["path"])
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
        proc = procs.run(
            cmd, shell=not confined, cwd=perms.cwd, timeout=SHELL_TIMEOUT_S, cancel=ctx.cancel
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"timed out after {SHELL_TIMEOUT_S}s") from exc
    out = (proc.stdout + proc.stderr).strip()
    return f"exit {proc.returncode}\n{truncate_text(out)}" if out else f"exit {proc.returncode}"


def get_current_time(args: dict[str, Any], ctx: ToolContext) -> str:
    """Same facts as the environment block, on demand (pattern of the MCP
    reference ``time`` server). Hence ``on_demand``: offered only to a request
    about the time, or greetings call it (suite v1, 2026-12-02)."""
    from datetime import datetime

    from xllama_remote.harness.environment import iana_timezone

    now = datetime.now().astimezone()
    zone = iana_timezone() or now.tzname() or ""
    return f"{now.isoformat(timespec='seconds')} {zone}".strip() + f" ({now:%A})"


def _s(desc: str) -> dict[str, str]:
    return {"type": "string", "description": desc}


def _obj(required: list[str], **props: dict[str, str]) -> dict[str, Any]:
    # Closed: a server that builds its grammar from the schema (llama.cpp) then cannot
    # produce an argument the tool does not take, and Tool.validate refuses one.
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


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
        on_demand=True,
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

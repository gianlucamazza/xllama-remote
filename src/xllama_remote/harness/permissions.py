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
   ``allow_shell`` or ``[[hooks]]``. When cwd contains the home directory,
   the home's hidden entries (``.bashrc``, ``.config``, ``.kube``…) are
   neither read nor written: trusting the home covers its ordinary folders;
4. ``read`` tools are allowed;
5. ``write`` tools ask, unless mode is ``accept-edits`` or ``yolo``;
6. ``exec`` tools ask, unless the command matches ``allow_shell`` with no
   shell metacharacters and no path-like argument (``/``, ``~``, ``..``,
   ``$``), or mode is ``yolo``. An allowed command then runs in the OS
   sandbox (``sandbox``, see :mod:`xllama_remote.harness.sandbox`);
7. ``mcp`` tools (named ``server.tool``) ask, unless listed in their
   server's ``allow`` or mode is ``yolo``. Paths mean nothing to them: the
   server decides what its tools touch;
8. ``web`` tools: ``web_search`` asks (the query leaves this machine and
   could carry what the model read) unless ``allow_search`` or ``yolo``;
   ``web_fetch`` runs without asking only for a URL that appeared in the
   conversation (typed by the user or returned by a web tool, see
   :mod:`~xllama_remote.harness.web.provenance`) on an ``allow_web`` domain,
   or in ``yolo``; else it asks, and says when the URL is new. A redirect to
   another host outside ``allow_web`` asks too (:meth:`check_redirect`). ``deny``
   matches ``web_fetch:<host>`` and ``web_search:<query>``. What a fetch
   can reach (public addresses only) is enforced by the fetcher in every
   mode.

With no interactive approver (``ask=None``: piped stdin, CI) anything that
would ask is denied, so a non-TTY run can never block or escalate.
"""

from __future__ import annotations

import fnmatch
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from xllama_remote.harness.sandbox import SandboxMode

if TYPE_CHECKING:
    from xllama_remote.harness.web.provenance import UrlLedger

Mode = Literal["default", "accept-edits", "yolo"]
# "mcp": the call runs on an MCP server, outside this process and outside cwd.
# "web": the call reaches the internet (a search provider or a page).
Risk = Literal["read", "write", "exec", "mcp", "web"]

# Matched case-insensitively against each path component, exactly or as a
# prefix followed by "." (".env" also covers ".envrc", see protected_part).
NO_WRITE_NAMES = (".git", ".ssh", ".aws", ".gnupg", ".env", ".netrc", ".xlr", ".direnv")
NO_READ_NAMES = (".ssh", ".aws", ".gnupg", ".env", ".netrc")
SHELL_META = re.compile(r"[;&|`<>]|\$\(|\n")
# A word that names a path outside cwd: absolute or home, also after "=" or a
# short option (--output=/x, -f/etc/x). Words are split as the shell would,
# so quotes and backslashes ("/etc", \/etc) do not hide the slash.
OUTSIDE_WORD = re.compile(r"(?:^|=|^-+\w+)[/~]")


def reaches_outside(command: str) -> bool:
    """True when an ``allow_shell`` command may name something outside cwd:
    an absolute or home path, ``..``, a variable, or words the shell would
    split differently than :func:`shlex.split` (then it is not judged here)."""
    if "$" in command or ".." in command:
        return True
    try:
        words = shlex.split(command)
    except ValueError:
        return True
    return any(OUTSIDE_WORD.search(word) for word in words)


def _web_host(url: str) -> str | None:
    """The host key of an http(s) URL (see provenance.host_key), or None."""
    from xllama_remote.harness.web.provenance import host_key

    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    return host_key(host)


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
class ApprovalRequest:
    tool: str
    target: str
    summary: str
    write_workspace: str | None = None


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
    allow_web: tuple[str, ...] = ()  # domain patterns web_fetch reaches without asking
    allow_search: bool = False  # web_search without asking
    # A richer answer than ``ask``: True/False, or a Decision with its own reason
    # (the daemon says why: no answer in time, no client connected).
    approve: Callable[[ApprovalRequest], bool | Decision] | None = None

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
        if hit := self._home_dotfile(path):
            return f"is a hidden file in your home ({hit})"
        if risk == "write" and (hit := protected_part(parts, NO_WRITE_NAMES)):
            return f"is a protected path ({hit})"
        if hit := protected_part(parts, NO_READ_NAMES):
            return f"may hold secrets ({hit})"
        return None

    def _home_dotfile(self, path: Path) -> str | None:
        """The hidden entry of the home directory that ``path`` is in, when cwd
        contains the home: dotfiles and dot-folders there hold shell start-up
        files, credentials and app settings (``.bashrc``, ``.config/gh``,
        ``.kube``), so a home workspace never reaches them. A folder below them
        trusted on its own (``xlr trust ~/.config/x``) is its own cwd and unaffected."""
        home = Path.home().resolve()
        if home != self.cwd and self.cwd not in home.parents:
            return None
        if home not in path.parents:
            return None
        first = path.relative_to(home).parts[0]
        return first if first.startswith(".") else None

    def readable(self, path: Path, tool: str = "") -> bool:
        """For tools that walk directories (``grep``, ``list_dir``): may this
        file be read? The same rules as a direct read, ``deny`` patterns
        included (matched on the path relative to cwd, and as ``tool:path``)."""
        try:
            resolved = path.resolve()
            if resolved != self.cwd and self.cwd not in resolved.parents:
                return False
        except OSError:
            return False
        if self._denied_by_pattern(tool, self.relative(resolved)):
            return False
        return self.check_path(resolved, "read") is None

    def check(
        self,
        tool: str,
        risk: Risk,
        args: dict[str, Any],
        summary: str = "",
        *,
        urls: UrlLedger | None = None,
    ) -> Decision:
        if risk == "mcp":
            return self._check_mcp(tool, summary)
        if risk == "web":
            return self._check_web(tool, args, summary, urls)
        raw = str(args.get("command") if risk == "exec" else args.get("path", "."))
        targets = [raw]
        target = str(self.cwd)
        if risk != "exec":
            try:
                path = self.resolve_path(args.get("path", "."))
            except PathEscape as exc:
                return Decision(False, str(exc))
            targets.append(self.relative(path))
            target = str(path)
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
                and not reaches_outside(raw)
                and any(fnmatch.fnmatchcase(raw, p) for p in self.allow_shell)
            ):
                return Decision(True, "matches allow_shell")

        return self._ask(
            ApprovalRequest(
                tool,
                target,
                summary or f"{tool} {raw}",
                write_workspace=str(self.cwd) if risk == "write" else None,
            )
        )

    def _check_mcp(self, tool: str, summary: str) -> Decision:
        denied = self._denied_by_pattern(tool, tool)
        if denied:
            return Decision(False, denied)
        if tool in self.allow_mcp:
            return Decision(True, "listed in the server's allow")
        if self.mode == "yolo":
            return Decision(True, "mode yolo")
        return self._ask(ApprovalRequest(tool, tool, summary or tool))

    def _check_web(
        self, tool: str, args: dict[str, Any], summary: str, urls: UrlLedger | None
    ) -> Decision:
        if tool == "web_search":
            query = str(args.get("query", ""))
            denied = self._denied_by_pattern(tool, query)
            if denied:
                return Decision(False, denied)
            if self.allow_search:
                return Decision(True, "allow_search")
            if self.mode == "yolo":
                return Decision(True, "mode yolo")
            return self._ask(ApprovalRequest(tool, query, summary or f"web_search: {query}"))
        url = str(args.get("url", "")).strip()
        host = _web_host(url)
        if host is None:
            return Decision(False, f"not an http(s) URL: {url!r}")
        denied = self._denied_by_pattern(tool, host)
        if denied:
            return Decision(False, denied)
        seen = urls is not None and urls.source(url) is not None
        if seen and self._allowed_host(host):
            return Decision(True, "domain in allow_domains, URL from the conversation")
        if self.mode == "yolo":
            return Decision(True, "mode yolo")
        note = "" if seen else "\n  (new URL: not typed by you nor returned by a web tool)"
        return self._ask(ApprovalRequest(tool, url, (summary or f"{tool}: {url}") + note))

    def _allowed_host(self, host: str) -> bool:
        from xllama_remote.harness.web.provenance import host_key

        return any(fnmatch.fnmatchcase(host, host_key(p)) for p in self.allow_web)

    def check_redirect(self, tool: str, from_url: str, to_url: str) -> Decision:
        """A redirect inside one web_fetch: same host, or a host the user allowed.

        Otherwise it asks, because an open redirect on an allowed site would
        carry the URL (and anything the model put in it) to any host."""
        host, before = _web_host(to_url), _web_host(from_url)
        if host is None:
            return Decision(False, f"redirect to a non-http(s) URL: {to_url!r}")
        denied = self._denied_by_pattern(tool, host)
        if denied:
            return Decision(False, denied)
        if host == before or self._allowed_host(host):
            return Decision(True, "same host or in allow_domains")
        if self.mode == "yolo":
            return Decision(True, "mode yolo")
        return self._ask(ApprovalRequest(tool, to_url, f"{tool}: {before} redirects to {to_url}"))

    def _ask(self, request: ApprovalRequest) -> Decision:
        if self.approve is not None:
            answer = self.approve(request)
            if isinstance(answer, Decision):
                return answer
            allowed = answer
        elif self.ask is not None:
            allowed = self.ask(request.summary)
        else:
            return Decision(False, "needs approval, but there is no interactive terminal")
        if allowed:
            return Decision(True, "approved by the user")
        return Decision(False, "declined by the user")

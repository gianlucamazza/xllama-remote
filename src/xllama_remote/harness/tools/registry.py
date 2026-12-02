# SPDX-License-Identifier: MIT
"""Tool registry and profiles.

Small models do best with few tools, conventional names (``read_file``,
``path``) and one-line descriptions. Each request offers one profile; when
it has more tools than the model's ``max_tools`` (``all``, MCP tools, the web
tools), BM25 retrieval keeps the most relevant ones for that turn.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xllama_remote.harness.permissions import Permissions, Risk

if TYPE_CHECKING:
    from xllama_remote.harness.cancel import CancelToken
    from xllama_remote.harness.web import Web


class ToolError(Exception):
    """A tool failed in a way the model should see and may repair."""


@dataclass(frozen=True)
class ToolContext:
    cwd: Path
    permissions: Permissions
    web: Web | None = None  # what web_search/web_fetch share for the session
    cancel: CancelToken | None = None  # the turn's: a long command stops on a cancel


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: Risk
    run: Callable[[dict[str, Any], ToolContext], str]
    summarize: Callable[[dict[str, Any]], str] | None = None
    server: str | None = None  # MCP server that provides it; None = built-in
    remote_name: str | None = None  # the server's own name, if it had to be changed
    doc: str = ""  # extra text tool retrieval matches against (e.g. a long MCP description)
    # Offered only to a request that retrieval matches (tool_retrieval.select), even when
    # the profile fits max_tools: for a tool that repeats what the prompt already says.
    on_demand: bool = False

    @property
    def qualified(self) -> str:
        """Name used by permission rules: ``server.tool`` for MCP tools."""
        if self.server is None:
            return self.name
        return f"{self.server}.{self.remote_name or self.name}"

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, args: object) -> dict[str, Any]:
        """Check required keys and primitive types against the JSON schema."""
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        props: dict[str, Any] = self.parameters.get("properties", {})
        for key in self.parameters.get("required", []):
            if key not in args:
                raise ToolError(f"missing required argument {key!r}: {MISSING_HINT}")
        types = {"string": str, "integer": int, "boolean": bool}
        # Closed when the schema says so, or when it declares properties and does not
        # allow others; an MCP schema with neither is taken as the server gives it (open).
        extra = self.parameters.get("additionalProperties")
        closed = extra is False or (bool(props) and extra is not True)
        for key, value in args.items():
            if key not in props:
                if closed:
                    valid = f"valid arguments: {', '.join(props)}" if props else "it takes none"
                    raise ToolError(f"unknown argument {key!r}; {valid}")
                continue
            want = types.get(props[key].get("type", ""))
            if want and (not isinstance(value, want) or (want is int and isinstance(value, bool))):
                raise ToolError(f"argument {key!r} must be {props[key]['type']}")
            least = props[key].get("minLength")
            if isinstance(value, str) and isinstance(least, int) and len(value) < least:
                raise ToolError(f"argument {key!r} must be at least {least} characters")
        return args


# Actionable, as tool errors should be: a small model that is told only
# "missing argument" tends to retry with an invented value.
MISSING_HINT = "do not guess a value; if the user did not give it, ask them for it"


def _builtin() -> dict[str, Tool]:
    """Built-in tools, each with its multilingual retrieval words (``keywords``)."""
    from dataclasses import replace

    from xllama_remote.harness.tools import builtin
    from xllama_remote.harness.tools.keywords import SEARCH_TERMS
    from xllama_remote.harness.web import tools as web_tools

    tools = [*builtin.ALL, *web_tools.ALL]

    def words(name: str, fallback: str) -> str:
        # Once each: a repeated word would weigh more in BM25 by accident.
        return (
            " ".join(dict.fromkeys(SEARCH_TERMS[name].split()))
            if name in SEARCH_TERMS
            else fallback
        )

    return {t.name: replace(t, doc=words(t.name, t.doc)) for t in tools}


PROFILES: dict[str, tuple[str, ...]] = {
    "none": (),
    # Order matters to small models: with read_file before list_dir,
    # lfm25-1.2b stopped calling list_dir for "which files are here?".
    "read": ("list_dir", "read_file", "grep", "get_current_time"),
    "edit": ("list_dir", "read_file", "grep", "write_file", "edit_file", "get_current_time"),
    "shell": ("list_dir", "read_file", "run_shell", "get_current_time"),
    # Without a [web] section the network is on request only; with one,
    # get_tools(..., web=True) adds the web tools to WEB_JOINS.
    "web": ("list_dir", "read_file", "web_search", "web_fetch", "get_current_time"),
    "all": (
        "list_dir",
        "read_file",
        "grep",
        "write_file",
        "edit_file",
        "run_shell",
        "web_search",
        "web_fetch",
        "get_current_time",
    ),
}
WEB_TOOLS = ("web_search", "web_fetch")  # their results may vouch for a URL (provenance)
WEB_JOINS = ("read", "edit", "shell")  # profiles the web tools join when [web] is set up
ALIASES = {"auto": "all"}  # kept from the old keyword router; retrieval does the picking


def known_profile(name: str) -> bool:
    return name in PROFILES or name in ALIASES


def profile_names(profile: str, *, web: bool = False, search: bool = True) -> tuple[str, ...]:
    """The tools of ``profile``; ``web`` adds the web tools to the WEB_JOINS profiles."""
    profile = ALIASES.get(profile, profile)
    if profile not in PROFILES:
        known = ", ".join([*PROFILES, *ALIASES])
        raise ValueError(f"Unknown tool profile {profile!r} (known: {known}).")
    names = list(PROFILES[profile])
    if web and profile in WEB_JOINS:
        # Before get_current_time, as in the "web" profile: small models are order-sensitive.
        at = names.index("get_current_time")
        names[at:at] = WEB_TOOLS
    return tuple(name for name in names if search or name != "web_search")


def profile_has(profile: str, name: str) -> bool:
    """Whether the ``profile`` offers the built-in tool ``name`` (False for an unknown one)."""
    return name in PROFILES.get(ALIASES.get(profile, profile), ())


def get_tools(profile: str, *, web: bool = False, search: bool = True) -> list[Tool]:
    names = profile_names(profile, web=web, search=search)
    table = _builtin()
    return [table[name] for name in names]

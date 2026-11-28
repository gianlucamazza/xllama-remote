# SPDX-License-Identifier: MIT
"""Folder trust for tools: unchanged if trusted, else ask once or refuse."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer
from rich.markup import escape

from xllama_remote.api import config as cfgmod
from xllama_remote.api.errors import ConfigError
from xllama_remote.cli.state import fail
from xllama_remote.harness import trust as trust_mod
from xllama_remote.ui import output


def ensure_trust(
    cwd: Path,
    tools: str,
    *,
    assume: bool = False,
    allow_chat_fallback: bool = False,
    confirm: Callable[[str], bool] | None = None,
) -> str:
    """The tool profile to use in ``cwd``: unchanged if trusted, else ask or refuse."""
    import os

    if tools == "none" or assume or os.environ.get("XLR_TRUST") == "1":
        return tools
    here = cwd.resolve()
    if trust_mod.is_trusted(here, cfgmod.trusted_dirs()):
        return tools
    home = trust_mod.is_home(here)
    if confirm is not None:
        if not confirm(f"Allow {tools} tools in {here} for this session?"):
            return "none"
        if not home and confirm(f"Always trust {here} for tools in future sessions?"):
            cfgmod.trust_dir(here)
        return tools
    if not output.can_ask():
        hint = "pass --trust, or run `xlr trust` in that folder once"
        error = ConfigError(f"{here} is not a trusted folder for tools; {hint} (or use -t none).")
        if allow_chat_fallback:
            output.err().print(str(error), markup=False)
            return "none"
        fail(error)
    con = output.err()
    from xllama_remote.ui.render import short_paths

    shown = escape(output.literal(short_paths(str(here), None) if not home else "~"))
    con.print(
        f"[bold yellow]?[/] [bold]Use tools ({escape(tools)}) in {shown}"
        + (" for this session?[/] [dim](home is never trusted for good)[/]" if home else "?[/]"),
        highlight=False,
        soft_wrap=True,
    )
    choices = {"o": "once", "n": "no"} if home else {"a": "always", "o": "once", "n": "no"}
    label = " / ".join(f"[{k}]{v[1:]}" if k != "n" else "[N]o" for k, v in choices.items())
    words = {word: key for key, word in choices.items()}
    while True:
        # The label marks the default ([N]o), so typer's "[n]" is not repeated.
        typed = typer.prompt(label, default="n", show_default=False, err=True).strip().lower()
        answer = typed if typed in choices else words.get(typed, "")
        if answer:
            break
        con.print(f"please answer {', '.join(choices)} (or {', '.join(words)})")
    if answer == "a":
        cfgmod.trust_dir(here)
        con.print(f"[dim]  trusted from now on: {shown}[/]", highlight=False)
        return tools
    if answer == "o":
        return tools  # the status bar shows the tools
    con.print("[dim]  plain chat this session (xlr trust to allow tools here)[/]")
    return "none"

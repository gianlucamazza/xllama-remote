# SPDX-License-Identifier: MIT
"""Typer CLI for ``xlr``. With no command, ``xlr`` opens the REPL."""

from __future__ import annotations

from typing import Annotated

import typer

from xllama_remote import __version__
from xllama_remote.cli import daemon, mcp, media, model, repl_launch, run, sessions, system
from xllama_remote.cli.model import format_model_lines
from xllama_remote.cli.state import State
from xllama_remote.ui import output

HELP_SECURITY = (
    "The xllama LAN API is plain HTTP with no authentication, "
    "to be used only on a trusted LAN or through a private tunnel."
)
MICROSOFT_DISCLAIMER = "Independent project, not affiliated with or endorsed by Microsoft."

app = typer.Typer(
    name="xlr",
    help=(
        "Remote CLI and agent harness for the xllama LAN API on Xbox Series X|S. "
        "Run `xlr` alone for the interactive REPL. " + MICROSOFT_DISCLAIMER
    ),
    epilog=HELP_SECURITY + " Shell completion: xlr --install-completion.",
    invoke_without_command=True,
    add_completion=True,
    pretty_exceptions_enable=False,
)


def _version_callback(value: bool) -> None:
    if value:
        print(f"xlr {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="LAN API root, e.g. http://<console-ip>:11434/v1"),
    ] = None,
    profile: Annotated[
        str | None, typer.Option("--profile", "-p", help="Named profile from config.toml.")
    ] = None,
    wait: Annotated[
        float,
        typer.Option(
            "--wait",
            envvar="XLR_WAIT",
            min=0,
            help="Seconds to keep retrying while the console is busy (503). 0 disables.",
        ),
    ] = 30.0,
    no_retry: Annotated[bool, typer.Option("--no-retry", help="Same as --wait 0.")] = False,
    repl_model: Annotated[str | None, typer.Option("--model", "-m", help="REPL: model id.")] = None,
    repl_tools: run.ReplToolsOpt = None,
    repl_cwd: run.SessionCwdOpt = None,
    accept_edits: Annotated[
        bool, typer.Option("--accept-edits", help="REPL: allow writes in cwd without asking.")
    ] = False,
    cont: Annotated[
        bool, typer.Option("--continue", "-c", help="REPL: continue the last session.")
    ] = False,
    no_save: Annotated[bool, typer.Option("--no-save", help="REPL: do not keep it.")] = False,
    plain_repl: run.PlainReplOpt = False,
    no_agent_stream: run.NoAgentStreamOpt = False,
    no_alt_screen: run.NoAltScreenOpt = False,
    no_daemon: run.NoDaemonOpt = False,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Inference stays on the console; tools run here, only with your permission."""
    output.utf8_streams()
    ctx.obj = State(base_url=base_url, profile=profile, wait_s=0.0 if no_retry else wait)
    if ctx.invoked_subcommand is None:
        repl_launch.launch_repl(
            ctx.obj,
            model=repl_model,
            tools=repl_tools,
            cwd=repl_cwd,
            accept_edits=accept_edits,
            cont=cont,
            save=not no_save,
            plain=plain_repl,
            no_agent_stream=no_agent_stream,
            no_alt_screen=no_alt_screen,
            no_daemon=no_daemon,
        )


run.register(app)
repl_launch.register(app)
sessions.register(app)
model.register(app)
media.register(app)
system.register(app)
mcp.register(app)
daemon.register(app)

__all__ = ["HELP_SECURITY", "MICROSOFT_DISCLAIMER", "app", "format_model_lines"]

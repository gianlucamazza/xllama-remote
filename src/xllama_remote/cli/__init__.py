# SPDX-License-Identifier: MIT
"""Typer CLI for ``xlr``."""

from __future__ import annotations

from typing import Annotated

import typer

from xllama_remote import __version__
from xllama_remote.cli import core, harness, media
from xllama_remote.cli.common import State
from xllama_remote.cli.core import format_model_line

HELP_SECURITY = (
    "The xllama LAN API is plain HTTP with no authentication, "
    "to be used only on a trusted LAN or through a private tunnel."
)
MICROSOFT_DISCLAIMER = "Independent project, not affiliated with or endorsed by Microsoft."

app = typer.Typer(
    name="xlr",
    help=(
        "Remote CLI and agent harness for the xllama LAN API on Xbox Series X|S. "
        + MICROSOFT_DISCLAIMER
    ),
    epilog=HELP_SECURITY,
    no_args_is_help=True,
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
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Inference stays on the console; tools run here, only with your permission."""
    ctx.obj = State(base_url=base_url, profile=profile, wait_s=0.0 if no_retry else wait)


core.register(app)
media.register(app)
harness.register(app)

__all__ = ["HELP_SECURITY", "MICROSOFT_DISCLAIMER", "app", "format_model_line"]

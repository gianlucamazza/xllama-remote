# SPDX-License-Identifier: MIT
"""``xlr daemon start|status|token``: the local runtime daemon (ADR 0001)."""

from __future__ import annotations

from typing import Annotated

import typer

from xllama_remote.api import config as cfgmod
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.common import JsonOpt, fail
from xllama_remote.daemon import DEFAULT_PORT, auth
from xllama_remote.daemon import state as state_mod
from xllama_remote.ui import output

daemon_app = typer.Typer(
    help="Local runtime daemon on 127.0.0.1 (HTTP, bearer token).", no_args_is_help=True
)


def register(app: typer.Typer) -> None:
    app.add_typer(daemon_app, name="daemon")


def _port() -> int:
    raw = cfgmod.section("daemon").get("port", DEFAULT_PORT)
    if not isinstance(raw, int) or isinstance(raw, bool) or not 1 <= raw <= 65535:
        fail(ConfigError(f"[daemon] port must be an integer 1–65535, not {raw!r}."))
    return raw


@daemon_app.command("start")
def start_cmd(
    host: Annotated[
        str, typer.Option("--host", help="Loopback address to bind (127.0.0.1 or ::1).")
    ] = "127.0.0.1",
    port: Annotated[
        int | None,
        typer.Option("--port", min=0, max=65535, help=f"Default: [daemon] port or {DEFAULT_PORT}."),
    ] = None,
) -> None:
    """Run the daemon in the foreground until Ctrl+C."""
    from xllama_remote.daemon.server import serve

    def ready(state: state_mod.DaemonState) -> None:
        output.err().print(
            f"xlr daemon on {state.url} · token in {state.token_path} · Ctrl+C stops it",
            markup=False,
            highlight=False,
        )

    try:
        serve(host, _port() if port is None else port, on_ready=ready)
    except XlrError as exc:
        fail(exc)
    except KeyboardInterrupt:
        pass  # Ctrl+C is the documented way to stop it
    output.err().print("xlr daemon stopped", highlight=False)


@daemon_app.command("status")
def status_cmd(as_json: JsonOpt = False) -> None:
    """Whether a daemon is running, and where."""
    running = state_mod.read()
    if as_json:
        output.emit_json(running.__dict__ if running else None)
    elif running is None:
        output.out().print("No daemon running.")
    else:
        output.out().print(
            f"running · pid {running.pid} · {running.url} · xlr {running.version}",
            markup=False,
        )
    if running is None:
        raise typer.Exit(1)


@daemon_app.command("token")
def token_cmd(
    rotate: Annotated[
        bool, typer.Option("--rotate", help="Replace the token; old clients get 401.")
    ] = False,
) -> None:
    """Print where the daemon token is kept (never the token itself)."""
    path = auth.default_path()
    try:
        if rotate:
            auth.rotate(path)
        else:
            auth.ensure(path)
    except XlrError as exc:
        fail(exc)
    output.out().print(str(path), markup=False)
    if rotate:
        output.err().print("token replaced; restart a running daemon to use it", highlight=False)

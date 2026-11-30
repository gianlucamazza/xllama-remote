# SPDX-License-Identifier: MIT
"""``xlr sessions …``: list, show, delete and reopen saved conversations."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Annotated

import typer

from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.repl_launch import launch_repl
from xllama_remote.cli.run import (
    NoAgentStreamOpt,
    NoAltScreenOpt,
    NoDaemonOpt,
    PlainReplOpt,
    ReplToolsOpt,
    SessionCwdOpt,
    remove_session,
)
from xllama_remote.cli.state import (
    JsonOpt,
    fail,
    state,
)
from xllama_remote.harness import environment
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui import output

if TYPE_CHECKING:
    pass

sessions_app = typer.Typer(help="Saved conversations.", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.add_typer(sessions_app, name="sessions")


@sessions_app.command("ls")
def sessions_ls(as_json: JsonOpt = False) -> None:
    """List saved sessions, newest first."""
    try:
        items = SessionStore().list()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json([i.__dict__ for i in items])
        return
    con = output.out()
    if not items:
        con.print("No saved sessions.")
    for i in items:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(i.updated))
        con.print(f"{i.id}  {when}  {i.messages:>3} msgs  {i.title}", markup=False)


@sessions_app.command("show")
def sessions_show(session_id: str, as_json: JsonOpt = False) -> None:
    """Print a session's messages."""
    try:
        session = SessionStore().load(session_id)
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json({**session.metadata(), "messages": session.messages})
        return
    con = output.out()
    for m in session.messages:
        if environment.is_block(m):
            continue  # --json keeps them
        body = m.get("content") or ""
        if m.get("tool_calls"):
            names = ", ".join(c["function"]["name"] for c in m["tool_calls"])
            body = f"{body}\n[tool calls: {names}]".strip()
        con.print(f"[bold]{m.get('role')}[/]: {body}", highlight=False)


@sessions_app.command("rm")
def sessions_rm(session_id: str) -> None:
    """Delete a saved session."""
    try:
        remove_session(session_id)
    except XlrError as exc:
        fail(exc)
    output.out().print(f"deleted {session_id}")


@sessions_app.command("resume")
def sessions_resume(
    ctx: typer.Context,
    session_id: Annotated[str | None, typer.Argument(help="Default: the latest session.")] = None,
    pick: Annotated[
        bool, typer.Option("--pick", help="Search and select a saved session.")
    ] = False,
    tools: ReplToolsOpt = None,
    cwd: SessionCwdOpt = None,
    plain: PlainReplOpt = False,
    no_agent_stream: NoAgentStreamOpt = False,
    no_alt_screen: NoAltScreenOpt = False,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override the saved model.")
    ] = None,
    no_daemon: NoDaemonOpt = False,
) -> None:
    """Reopen a saved session in the REPL (through the daemon if one is running)."""
    if pick:
        if session_id is not None:
            fail(ConfigError("--pick cannot be combined with a session ID."))
        if not output.interactive():
            fail(ConfigError("--pick requires an interactive terminal."))
        from xllama_remote.ui.session_picker import pick_session

        try:
            sessions = SessionStore().list()
        except XlrError as exc:
            fail(exc)
        if not sessions:
            output.out().print("No saved sessions.")
            return
        session_id = pick_session(sessions, color=output.use_color())
        if session_id is None:
            return
    launch_repl(
        state(ctx),
        tools=tools,
        cwd=cwd,
        cont=session_id is None,
        cid=session_id,
        plain=plain,
        no_agent_stream=no_agent_stream,
        no_alt_screen=no_alt_screen,
        model=model,
        no_daemon=no_daemon,
    )

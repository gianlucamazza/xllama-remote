# SPDX-License-Identifier: MIT
"""Agent, REPL and session commands."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from xllama_remote.api import catalog
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import XlrError
from xllama_remote.cli.common import (
    State,
    fail,
    hook_specs,
    open_session,
    permissions,
    read_prompt,
    state,
)
from xllama_remote.cli.core import JsonOpt
from xllama_remote.harness.agent import Agent, AgentEvent
from xllama_remote.harness.permissions import Mode
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.harness.tools import PROFILES, get_tools
from xllama_remote.ui import output
from xllama_remote.ui.repl import Repl, ReplState

sessions_app = typer.Typer(help="Saved conversations.", no_args_is_help=True)

ToolsOpt = Annotated[
    str, typer.Option("--tools", "-t", help=f"Tool profile: {', '.join(PROFILES)}.")
]
CwdOpt = Annotated[Path, typer.Option("--cwd", help="Working directory the tools are confined to.")]


def register(app: typer.Typer) -> None:
    app.command()(agent)
    app.command()(repl)
    app.add_typer(sessions_app, name="sessions")


def _mode(accept_edits: bool, yolo: bool) -> Mode:
    return "yolo" if yolo else "accept-edits" if accept_edits else "default"


def _print_event(event: AgentEvent) -> None:
    con = output.err()
    style = {
        "tool_call": "cyan",
        "tool_result": "dim",
        "denied": "red",
        "retry": "yellow",
        "warning": "yellow",
    }.get(event.kind)
    if event.kind == "final" or style is None:
        return
    text = event.message
    if event.kind == "tool_result":
        lines = text.splitlines()
        text = "\n".join(lines[:6]) + (
            f"\n… ({len(lines) - 6} more lines)" if len(lines) > 6 else ""
        )
    prefix = {"tool_call": "→", "tool_result": "  ", "denied": "✗", "retry": "↻", "warning": "!"}
    con.print(f"[{style}]{prefix[event.kind]} {text}[/]", markup=True, highlight=False)


def _make_agent(
    st: State,
    client: XllamaClient,
    *,
    model: str | None,
    tools: str,
    cwd: Path,
    mode: Mode,
    max_steps: int,
    max_tokens: int,
    quiet: bool,
) -> Agent:
    try:
        tool_list = get_tools(tools)
    except ValueError as exc:
        fail(XlrError(str(exc)))
    if model and tool_list and not catalog.tools_validated(model):
        output.err().print(
            f"[yellow]note:[/] {model} is not validated for tool calls; "
            f"try {catalog.DEFAULT_AGENT_MODEL}."
        )
    return Agent(
        client,
        tools=tool_list,
        permissions=permissions(cwd, mode),
        model=model,
        hooks=hook_specs(),
        max_steps=max_steps,
        max_tokens=max_tokens,
        on_event=None if quiet else _print_event,
    )


def agent(
    ctx: typer.Context,
    task: Annotated[list[str] | None, typer.Argument(help="Task words; - inserts stdin.")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Tool-capable GGUF id.")] = (
        None
    ),
    tools: ToolsOpt = "read",
    cwd: CwdOpt = Path("."),
    accept_edits: Annotated[
        bool, typer.Option("--accept-edits", help="Allow file writes inside cwd without asking.")
    ] = False,
    yolo: Annotated[
        bool,
        typer.Option("--yolo", help="Allow everything except deny rules and protected paths."),
    ] = False,
    max_steps: Annotated[int, typer.Option("--max-steps", min=1, max=50)] = 8,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1)] = 512,
    cont: Annotated[bool, typer.Option("--continue", "-c", help="Continue the last session.")] = (
        False
    ),
    cid: Annotated[str | None, typer.Option("--cid", help="Continue this session id.")] = None,
    save: Annotated[bool, typer.Option("--save", help="Save as a new session.")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Run a task with tools on this PC; the model runs on the console."""
    st = state(ctx)
    text = read_prompt(task)
    session = open_session(SessionStore(), cont=cont, cid=cid, save=save, model=model)
    model = st.model(model) or (session.model if session else None) or catalog.DEFAULT_AGENT_MODEL
    history = list(session.messages) if session else []
    try:
        with st.client() as client:
            runner = _make_agent(
                st,
                client,
                model=model,
                tools=tools,
                cwd=cwd,
                mode=_mode(accept_edits, yolo),
                max_steps=max_steps,
                max_tokens=max_tokens,
                quiet=as_json,
            )
            result = runner.run(text, history=history)
    except XlrError as exc:
        fail(exc)
    if session:
        session.extend(result.new_messages)
    if as_json:
        output.emit_json(
            {
                "final": result.final,
                "stopped": result.stopped,
                "steps": result.steps,
                "model": model,
                "session": session.id if session else None,
                "messages": result.messages,
            }
        )
    else:
        output.out().print(result.final, markup=False)
    if result.stopped != "done":
        raise typer.Exit(1)


def repl(
    ctx: typer.Context,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    tools: ToolsOpt = "read",
    agent_mode: Annotated[bool, typer.Option("--agent", help="Start in agent mode.")] = False,
    cwd: CwdOpt = Path("."),
    accept_edits: Annotated[bool, typer.Option("--accept-edits")] = False,
    cont: Annotated[bool, typer.Option("--continue", "-c")] = False,
    cid: Annotated[str | None, typer.Option("--cid")] = None,
    save: Annotated[bool, typer.Option("--save/--no-save", help="Keep the conversation.")] = True,
) -> None:
    """Interactive chat; /agent on runs tools on this PC."""
    st = state(ctx)
    session = open_session(SessionStore(), cont=cont, cid=cid, save=save, model=model)
    rs = ReplState(model=st.model(model) or (session.model if session else None), tools=tools)
    rs.agent = agent_mode
    mode = _mode(accept_edits, False)
    try:
        import readline  # noqa: F401  (line editing and history for input())
    except ImportError:  # pragma: no cover - Windows without pyreadline
        pass
    with st.client() as client:

        def factory(s: ReplState) -> Agent:
            return _make_agent(
                st,
                client,
                model=s.model or catalog.DEFAULT_AGENT_MODEL,
                tools=s.tools,
                cwd=cwd,
                mode=mode,
                max_steps=8,
                max_tokens=s.max_tokens,
                quiet=False,
            )

        Repl(
            client, rs, session=session, agent_factory=factory, out=sys.stdout, err=sys.stderr
        ).run()
    if session:
        output.err().print(f"[dim]session {session.id} (resume: xlr repl --cid {session.id})[/]")


@sessions_app.command("ls")
def sessions_ls(as_json: JsonOpt = False) -> None:
    """List saved sessions, newest first."""
    items = SessionStore().list()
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
        output.emit_json({"id": session.id, "model": session.model, "messages": session.messages})
        return
    con = output.out()
    for m in session.messages:
        body = m.get("content") or ""
        if m.get("tool_calls"):
            names = ", ".join(c["function"]["name"] for c in m["tool_calls"])
            body = f"{body}\n[tool calls: {names}]".strip()
        con.print(f"[bold]{m.get('role')}[/]: {body}", highlight=False)


@sessions_app.command("rm")
def sessions_rm(session_id: str) -> None:
    """Delete a saved session."""
    try:
        SessionStore().delete(session_id)
    except XlrError as exc:
        fail(exc)
    output.out().print(f"deleted {session_id}")

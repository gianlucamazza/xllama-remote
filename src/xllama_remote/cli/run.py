# SPDX-License-Identifier: MIT
"""``xlr run`` (one-shot, chat or agent), the REPL launcher and ``xlr sessions``."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

import typer

from xllama_remote.api.errors import ConfigError, StreamTruncatedError, XlrError
from xllama_remote.cli.agent import (
    language_note,
    make_agent,
    mcp_hub,
    mode_for,
    repl_approver,
    warn_language,
)
from xllama_remote.cli.state import (
    CwdOpt,
    JsonOpt,
    State,
    ToolsOpt,
    fail,
    open_session,
    read_prompt,
    state,
)
from xllama_remote.cli.trust import ensure_trust
from xllama_remote.harness import environment
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.language import normalize
from xllama_remote.harness.models import (
    ModelProfile,
    empty_reply_note,
    reply_budget,
)
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.turn import chat_turn, fit_chat
from xllama_remote.ui import output, render
from xllama_remote.ui.render import OutputFormat
from xllama_remote.ui.repl import Repl, ReplState

sessions_app = typer.Typer(help="Saved conversations.", no_args_is_help=True)

FormatOpt = Annotated[
    str,
    typer.Option("--output-format", "-o", help="text, json, or stream-json (one event per line)."),
]


PlainReplOpt = Annotated[
    bool, typer.Option("--plain-repl", help="Use the basic REPL without terminal editing.")
]


NoAgentStreamOpt = Annotated[
    bool, typer.Option("--no-agent-stream", help="Wait for complete replies in agent mode.")
]


NoAltScreenOpt = Annotated[
    bool,
    typer.Option(
        "--no-alt-screen",
        help="Keep the conversation in the terminal's scrollback (no separate screen).",
    ),
]


def register(app: typer.Typer) -> None:
    app.command()(run)
    app.command(name="trust")(trust_cmd)
    app.add_typer(sessions_app, name="sessions")


def _format(raw: str) -> OutputFormat:
    if raw not in ("text", "json", "stream-json"):
        fail(XlrError("--output-format must be text, json or stream-json."))
    return raw  # type: ignore[return-value]


def run(
    ctx: typer.Context,
    task: Annotated[list[str] | None, typer.Argument(help="Words; - inserts stdin.")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Catalogue id.")] = None,
    tools: ToolsOpt = "read",
    cwd: CwdOpt = Path("."),
    accept_edits: Annotated[
        bool, typer.Option("--accept-edits", help="Allow file writes inside cwd without asking.")
    ] = False,
    yolo: Annotated[
        bool, typer.Option("--yolo", help="Allow all but deny rules and protected paths.")
    ] = False,
    system: Annotated[
        str | None, typer.Option("--system", help="System message (-t none).")
    ] = None,
    stream: Annotated[
        bool | None,
        typer.Option("--stream/--no-stream", help="Stream tokens (-t none; default on a TTY)."),
    ] = None,
    temperature: Annotated[float | None, typer.Option(help="0–2.")] = None,
    max_steps: Annotated[int, typer.Option("--max-steps", min=1, max=50)] = 8,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1)] = 512,
    cont: Annotated[bool, typer.Option("--continue", "-c", help="Continue the last session.")] = (
        False
    ),
    cid: Annotated[str | None, typer.Option("--cid", help="Continue this session id.")] = None,
    save: Annotated[bool, typer.Option("--save", help="Save as a new session.")] = False,
    output_format: FormatOpt = "text",
    lang: Annotated[
        str | None, typer.Option("--lang", help="Reply language (it, en…); default: config.")
    ] = None,
    trust: Annotated[
        bool, typer.Option("--trust", help="Use tools in --cwd for this run without asking.")
    ] = False,
) -> None:
    """Do one task. -t none is plain chat; other profiles let the model use tools here."""
    st = state(ctx)
    fmt = _format(output_format)
    tools = ensure_trust(cwd, tools, assume=trust)
    text = read_prompt(task)
    session = open_session(SessionStore(), cont=cont, cid=cid, save=save, model=model)
    language = normalize(lang) or st.cfg().language
    try:
        with st.client() as probe:
            model = st.pick_model(probe, model, session_model=session.model if session else None)
            prof = st.model_profile(probe, model)
    except XlrError as exc:
        fail(exc)
    warn_language(model, prof, language)
    if tools == "none":
        temp = temperature if temperature is not None else prof.temperature
        max_tokens = reply_budget(max_tokens, prof)
        _chat(
            st,
            text,
            session,
            fmt,
            model,
            system,
            stream,
            temp,
            max_tokens,
            prof.n_ctx,
            language=language,
            cwd=cwd.resolve(),
            reasoning=prof.reasoning,
        )
        return
    conversation = ConversationState(
        model=model,
        tools=tools,
        max_tokens=max_tokens,
        language=language,
        cwd=cwd.resolve(),
        max_tools=prof.max_tools,
    )
    try:
        with st.client() as client, mcp_hub(tools, cwd) as hub:

            def factory(s: ConversationState) -> Agent:
                return make_agent(
                    client,
                    model=s.model,
                    tools=s.tools,
                    cwd=cwd,
                    mode=mode_for(accept_edits, yolo),
                    profile=prof,
                    max_steps=max_steps,
                    max_tokens=s.max_tokens,
                    on_event=render.event_printer(fmt, cwd=cwd),
                    extra_tools=hub.tools,
                )

            runtime = SessionRuntime(
                client,
                conversation,
                session=session,
                # No approve: the permission engine's own terminal y/N
                # (permissions(): ask=tty_approver()) answers, as before.
                agent_factory=factory,
            )
            result = runtime.agent_turn(text)
    except XlrError as exc:
        fail(exc)
    fields: dict[str, Any] = {
        "final": result.final,
        "stopped": result.stopped,
        "steps": result.steps,
        "model": model,
        "usage": result.usage,
        "session": session.id if session else None,
        "messages": result.new_messages,
    }
    _emit_result(fmt, fields)
    if result.stopped != "done":
        raise typer.Exit(1)


def _emit_result(fmt: OutputFormat, fields: dict[str, Any], *, printed: bool = False) -> None:
    if fmt == "json":
        output.emit_json(render.result_object(**fields))
    elif fmt == "stream-json":
        output.emit_jsonl({"type": "result", **render.result_object(**fields)})
    elif not printed:
        output.out().print(fields["final"] or "", markup=False)


def _chat(
    st: State,
    text: str,
    session: Session | None,
    fmt: OutputFormat,
    model: str | None,
    system: str | None,
    stream: bool | None,
    temperature: float | None,
    max_tokens: int,
    n_ctx: int,
    *,
    language: str | None,
    cwd: Path,
    reasoning: bool = False,
) -> None:
    # The system message is rebuilt per request; the environment block is
    # stored with the turn (append-only history, see harness/environment.py).
    built, added = chat_turn(
        session.messages if session else [],
        text,
        language=language,
        cwd=cwd,
        placement=environment.DEFAULT_PLACEMENT,
    )
    if system:
        built[0] = {"role": "system", "content": system}
    # max_tokens already went through reply_budget() in run().
    messages, max_tokens = fit_chat(built, n_ctx=n_ctx, max_tokens=max_tokens, reasoning=reasoning)
    opts: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": temperature}
    use_stream = fmt == "stream-json" or (
        fmt == "text" and (stream if stream is not None else output.is_tty())
    )
    try:
        with st.client() as client:
            if use_stream:
                on_text = (
                    (lambda t: output.emit_jsonl({"type": "text", "text": t}))
                    if fmt == "stream-json"
                    else None
                )
                done = render.stream_text(client.stream(messages, **opts), on_text=on_text)
                content, finish, usage, used_model = (
                    done.text,
                    done.finish_reason,
                    done.usage,
                    done.model,
                )
            else:
                reply = client.complete(messages, **opts)
                content, finish, usage, used_model = (
                    reply.content or "",
                    reply.finish_reason,
                    reply.usage,
                    reply.model,
                )
    except StreamTruncatedError as exc:
        if session:
            try:
                session.extend(added)
            except XlrError as save_error:
                output.err().print(str(save_error), markup=False)
        fail(exc)
    except XlrError as exc:
        fail(exc)
    assistant = {"role": "assistant", "content": content}
    if session:
        try:
            session.extend([*added, assistant])
        except XlrError as exc:
            fail(exc)
    fields: dict[str, Any] = {
        "final": content,
        "stopped": "done",
        "steps": 1,
        "model": used_model or model,
        "finish_reason": finish,
        "usage": usage,
        "session": session.id if session else None,
        "messages": [*added, assistant],
    }
    _emit_result(fmt, fields, printed=use_stream)
    if finish == "length":
        note = (
            f"reply stopped at max_tokens {max_tokens} (--max-tokens); it may be cut off."
            if content.strip()
            else empty_reply_note(max_tokens, reasoning=reasoning)
        )
        output.err().print(f"[yellow]note:[/] {note}", highlight=False)
    elif session and fmt == "text":
        output.err().print(f"[dim]session {session.id}[/]")


def launch_repl(
    st: State,
    *,
    model: str | None = None,
    tools: str = "read",
    cwd: Path = Path("."),
    accept_edits: bool = False,
    cont: bool = False,
    cid: str | None = None,
    save: bool = True,
    plain: bool = False,
    no_agent_stream: bool = False,
    no_alt_screen: bool = False,
) -> None:
    """Interactive session (``xlr`` with no command, or ``xlr sessions resume``)."""
    session = open_session(SessionStore(), cont=cont, cid=cid, save=save, model=model)
    mode = mode_for(accept_edits, False)
    tools = ensure_trust(cwd, tools)
    with st.client() as client, ExitStack() as stack:
        hub = stack.enter_context(mcp_hub(tools, cwd)) if tools != "none" else None

        def select_tools(profile: str) -> str:
            nonlocal hub
            if profile == "none" or hub is not None:
                return profile
            try:
                trusted_profile = ensure_trust(cwd, profile, allow_chat_fallback=True)
            except typer.Abort:
                return "none"
            if trusted_profile != "none":
                hub = stack.enter_context(mcp_hub(trusted_profile, cwd))
            return trusted_profile

        try:
            chosen = st.pick_model(client, model, session_model=session.model if session else None)
        except XlrError as exc:
            fail(exc)

        def profile_for(model_id: str | None) -> ModelProfile:
            return st.model_profile(client, model_id)

        rs = ReplState(model=chosen, tools=tools)
        rs.cwd = cwd.resolve()
        prof = profile_for(chosen)
        rs.language = st.cfg().language
        startup_notes = [n for n in (language_note(chosen, prof, rs.language),) if n]
        if session and save:  # -c --no-save reads the session without touching it
            try:
                session.set_model(chosen)  # the header holds the model actually used
            except XlrError as exc:
                fail(exc)

        def factory(s: ReplState) -> Agent:
            return make_agent(
                client,
                model=s.model,
                tools=s.tools,
                cwd=cwd,
                mode=mode,
                profile=profile_for(s.model),
                max_tokens=s.max_tokens,
                on_event=repl.agent_event,
                extra_tools=hub.tools if hub is not None else [],
            )

        enhanced = not plain and output.interactive()
        input_fn: Callable[[str], str] = input
        if enhanced:
            from xllama_remote.ui.prompt import prompt_session

            def model_ids() -> tuple[str, ...]:
                current = (rs.model,) if rs.model else ()
                return tuple(dict.fromkeys((*current, *st.cached_model_ids())))

            editor = prompt_session(
                models=model_ids,
                color=output.use_color(sys.stdout),
                toolbar=lambda: repl.status_line(),  # repl is built just below
            )
            input_fn = editor.prompt

        repl = Repl(
            client,
            rs,
            session=session,
            save=save,
            resumed=cont or cid is not None,
            agent_factory=factory,
            approve=repl_approver(cwd),
            input_fn=input_fn,
            out=sys.stdout,
            err=sys.stderr,
            enhanced=enhanced,
            stream_agent=enhanced and not no_agent_stream,
        )
        repl.apply_profile(prof)  # the same rule as /model
        repl.startup_notes = startup_notes
        cfg = st.cfg()  # the profile's name only if the URL really came from it
        repl.where = (
            cfg.profile
            if cfg.source == "profile" and cfg.profile
            else urlsplit(cfg.base_url).hostname or ""
        )
        repl.select_tools = select_tools
        repl.profile_for = profile_for
        repl.list_models = lambda: st.models_or_empty(client, refresh=True)
        repl.backend_kind = st.backend(client)
        if enhanced:
            from xllama_remote.ui.model_picker import pick_model

            repl.pick_model = lambda rows: pick_model(
                rows,
                current=rs.model,
                profile_for=profile_for,
                color=output.use_color(sys.stdout),
            )

        def on_language(code: str | None) -> None:
            note = language_note(rs.model, profile_for(rs.model), code)
            if note:
                repl.note(note)  # same look as the startup note

        repl.on_language = on_language
        from xllama_remote.ui.screen import alternate_screen

        # Only the REPL itself: trust, picker and startup errors stay on the
        # normal screen, and so does the "session … (resume: …)" line below.
        with alternate_screen(sys.stdout, enabled=enhanced and not no_alt_screen):
            repl.run()
    if session and save:
        output.err().print(
            f"[dim]session {session.id} (resume: xlr sessions resume {session.id})[/]"
        )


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
        output.emit_json({"id": session.id, "model": session.model, "messages": session.messages})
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
        SessionStore().delete(session_id)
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
    tools: ToolsOpt = "read",
    cwd: CwdOpt = Path("."),
    plain: PlainReplOpt = False,
    no_agent_stream: NoAgentStreamOpt = False,
    no_alt_screen: NoAltScreenOpt = False,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override the saved model.")
    ] = None,
) -> None:
    """Reopen a saved session in the REPL."""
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
    )


def trust_cmd(
    path: Annotated[Path, typer.Argument(help="Folder to trust for tools.")] = Path("."),
) -> None:
    """Let xlr use tools in this folder (and its subfolders) without asking."""
    from xllama_remote.api import config as cfgmod
    from xllama_remote.harness import trust as trust_mod

    here = path.resolve()
    if trust_mod.is_home(here):
        fail(XlrError("Refusing to trust your whole home directory; trust a project folder."))
    cfgmod.trust_dir(here)
    output.out().print(f"trusted: {here}", markup=False)

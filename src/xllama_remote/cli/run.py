# SPDX-License-Identifier: MIT
"""``xlr run`` (one-shot, chat or agent), the REPL launcher and ``xlr sessions``."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, closing, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from urllib.parse import urlsplit

import typer

from xllama_remote.api.errors import ConfigError, StreamTruncatedError, XlrError
from xllama_remote.api.sampling import Sampling
from xllama_remote.cli.agent import (
    interactive_tools,
    language_note,
    make_agent,
    mcp_hub,
    mode_for,
    repl_approver,
    warn_language,
    web_settings,
)
from xllama_remote.cli.state import (
    JsonOpt,
    State,
    ToolsOpt,
    fail,
    read_prompt,
    resume_session,
    state,
)
from xllama_remote.cli.trust import ensure_trust
from xllama_remote.harness import environment
from xllama_remote.harness.agent import (
    DEFAULT_MAX_STEPS,
    MAX_STEPS_LIMIT,
    SUCCEEDED,
    Agent,
    AgentResult,
    StepTrace,
    TurnLimits,
    is_blank,
)
from xllama_remote.harness.language import normalize
from xllama_remote.harness.models import (
    ModelProfile,
    empty_reply_note,
    reply_budget,
)
from xllama_remote.harness.permissions import ApprovalRequest, Mode
from xllama_remote.harness.runtime import (
    REPLY_TOKENS,
    ConversationState,
    Runtime,
    SessionRuntime,
)
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.tools.registry import PROFILES, known_profile, profile_names
from xllama_remote.harness.turn import chat_turn, fit_chat
from xllama_remote.ui import output, render
from xllama_remote.ui.render import OutputFormat
from xllama_remote.ui.repl import Relaunch, Repl, ReplState

if TYPE_CHECKING:
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.daemon.client import DaemonClient

sessions_app = typer.Typer(help="Saved conversations.", no_args_is_help=True)

FormatOpt = Annotated[
    str,
    typer.Option("--output-format", "-o", help="text, json, or stream-json (one event per line)."),
]


SessionCwdOpt = Annotated[
    Path | None,
    typer.Option("--cwd", help="Workspace (saved folder on resume, current folder otherwise)."),
]


def _workspace_settings(
    session: Session | None, cwd: Path | None, tools: str | None, *, interactive: bool
) -> tuple[Path, str]:
    folder = (cwd or Path(session.cwd if session and session.cwd else ".")).resolve()
    profile = tools if tools is not None else (session.tools if session else None)
    if profile is None:
        try:
            profile = interactive_tools() if interactive else "read"
        except XlrError as exc:
            fail(exc)
    if not known_profile(profile):
        fail(ConfigError(f"Unknown tool profile {profile!r}. Choose another with -t."))
    if profile != "none" and not folder.is_dir():
        fail(ConfigError(f"Workspace {folder} is unavailable. Choose a folder with --cwd."))
    return folder, profile


ReplToolsOpt = Annotated[
    str | None,
    typer.Option(
        "--tools",
        "-t",
        help="Interactive tool profile (none, read, edit, shell, web, all, auto). "
        "Defaults to [agent] interactive_tools or read.",
    ),
]


PlainReplOpt = Annotated[
    bool, typer.Option("--plain-repl", help="Use the basic REPL without terminal editing.")
]


NoAgentStreamOpt = Annotated[
    bool, typer.Option("--no-agent-stream", help="Wait for complete replies in agent mode.")
]


NoDaemonOpt = Annotated[
    bool, typer.Option("--no-daemon", help="Run in this process even if a daemon is up.")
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
    app.command(name="attach")(attach_cmd)
    app.add_typer(sessions_app, name="sessions")


def _format(raw: str) -> OutputFormat:
    if raw not in ("text", "json", "stream-json"):
        fail(XlrError("--output-format must be text, json or stream-json."))
    return raw  # type: ignore[return-value]


def run(
    ctx: typer.Context,
    task: Annotated[list[str] | None, typer.Argument(help="Words; - inserts stdin.")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Catalogue id.")] = None,
    tools: ToolsOpt = None,
    cwd: SessionCwdOpt = None,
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
    temperature: Annotated[
        float | None, typer.Option(min=0.0, max=2.0, help="0–2 (also through the daemon).")
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps", min=1, max=MAX_STEPS_LIMIT, help=f"Default {DEFAULT_MAX_STEPS}."
        ),
    ] = None,
    max_tokens: Annotated[
        int | None, typer.Option("--max-tokens", min=1, help=f"Default {REPLY_TOKENS}.")
    ] = None,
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
    no_daemon: NoDaemonOpt = False,
) -> None:
    """Do one task. -t none is plain chat; other profiles let the model use tools here."""
    st = state(ctx)
    fmt = _format(output_format)
    store = SessionStore()
    session = resume_session(store, cont=cont, cid=cid)
    target = session.id if session else None
    cwd, tools = _workspace_settings(session, cwd, tools, interactive=False)
    tools = ensure_trust(cwd, tools, assume=trust)
    text = read_prompt(task)
    language_choice = lang if lang is not None else (session.language if session else None)
    language = normalize(language_choice if language_choice is not None else st.cfg().language)
    # Through the daemon only what it can run as asked: tools in a folder
    # trusted for good and no --yolo (over HTTP everything asks). The limits
    # go with the turn (#69). Everything else stays here, and then a session
    # the daemon has open is refused (two writers).
    remote = tools != "none" and not yolo and _trusted_for_good(cwd)
    limits = TurnLimits(max_steps=max_steps, max_tokens=max_tokens, temperature=temperature)
    try:
        daemon = _daemon_for(no_daemon=no_daemon or not remote, save=True, session_id=target)
    except XlrError as exc:
        fail(exc)
    if daemon is not None:
        _attached_run(
            st,
            daemon,
            session,
            text,
            keep=save or cont or cid is not None,
            model=model,
            tools=tools,
            cwd=cwd,
            accept_edits=accept_edits,
            language=language,
            explicit_language=lang is not None,
            fmt=fmt,
            limits=limits,
        )
        return
    max_steps = DEFAULT_MAX_STEPS if max_steps is None else max_steps
    max_tokens = REPLY_TOKENS if max_tokens is None else max_tokens
    model, prof = _local_profile(st, model, session, temperature)
    session = _local_session(
        store, session, save=save, model=model, cwd=cwd, tools=tools, lang=lang
    )
    warn_language(model, prof, language)
    if tools == "none":
        sampling = prof.sampling
        max_tokens = reply_budget(max_tokens, prof)
        _chat(
            st,
            text,
            session,
            fmt,
            model,
            system,
            stream,
            sampling,
            max_tokens,
            prof.n_ctx,
            language=language,
            cwd=cwd.resolve(),
            reasoning=prof.reasoning,
        )
        return
    _local_agent_run(
        st,
        text,
        session,
        fmt,
        model=model,
        prof=prof,
        tools=tools,
        cwd=cwd,
        mode=mode_for(accept_edits, yolo),
        max_steps=max_steps,
        max_tokens=max_tokens,
        language=language,
    )


def _local_profile(
    st: State, model: str | None, session: Session | None, temperature: float | None
) -> tuple[str, ModelProfile]:
    """The model a run in this process uses and its profile, with
    ``--temperature`` as an override (as on the daemon path)."""
    try:
        with st.client() as probe:
            chosen = st.pick_model(probe, model, session_model=session.model if session else None)
            prof = st.model_profile(probe, chosen)
            if temperature is not None:  # --temperature is an override on both paths
                prof = prof.with_overrides(temperature=temperature)
    except XlrError as exc:
        fail(exc)
    return chosen, prof


def _local_session(
    store: SessionStore,
    session: Session | None,
    *,
    save: bool,
    model: str,
    cwd: Path,
    tools: str,
    lang: str | None,
) -> Session | None:
    """The session a run in this process writes to (a new one on --save), its
    header updated to this run's settings."""
    try:
        if session is None and save:
            session = store.create(model, cwd=str(cwd), tools=tools)
        if session:
            session.set_header(
                model=model,
                cwd=str(cwd),
                tools=tools,
                mode="default",
                language=(normalize(lang) or "auto") if lang is not None else None,
            )
    except XlrError as exc:
        fail(exc)
    return session


def _local_agent_run(
    st: State,
    text: str,
    session: Session | None,
    fmt: OutputFormat,
    *,
    model: str,
    prof: ModelProfile,
    tools: str,
    cwd: Path,
    mode: Mode,
    max_steps: int,
    max_tokens: int,
    language: str | None,
) -> None:
    """``xlr run`` with tools in this process: one agent turn of a
    :class:`SessionRuntime`, its result printed (exit 1 unless it succeeded)."""
    conversation = ConversationState(
        model=model,
        tools=tools,
        max_tokens=max_tokens,
        language=language,
        cwd=cwd.resolve(),
        max_tools=prof.max_tools,
    )
    warnings: list[str] = []  # -o json reports them in the result object
    try:
        with st.client() as client, mcp_hub(tools, cwd) as hub:

            def factory(s: ConversationState) -> Agent:
                return make_agent(
                    client,
                    model=s.model,
                    tools=s.tools,
                    cwd=cwd,
                    mode=mode,
                    profile=prof,
                    max_steps=max_steps,
                    max_tokens=s.max_tokens,
                    on_event=render.event_printer(fmt, cwd=cwd, warnings=warnings),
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
    fields = _result_fields(
        result,
        model=model,
        warnings=warnings,
        session=session.id if session else None,
        messages=result.new_messages,
    )
    _emit_result(fmt, fields)
    if result.stopped not in SUCCEEDED:  # a question back is a turn that worked
        raise typer.Exit(1)


def _attached_run(
    st: State,
    daemon: DaemonClient,
    loaded: Session | None,
    text: str,
    *,
    keep: bool,
    model: str | None,
    tools: str,
    cwd: Path,
    accept_edits: bool,
    language: str | None,
    explicit_language: bool,
    fmt: OutputFormat,
    limits: TurnLimits,
) -> None:
    """``xlr run`` with tools through the running daemon (#43). A run that
    keeps nothing (no --save, -c or --cid) uses a session deleted afterwards.
    ``limits`` (--max-steps, --max-tokens, --temperature) go with the turn."""
    from xllama_remote.daemon.remote import RemoteRuntime

    here = str(cwd.resolve())
    mode = "accept-edits" if accept_edits else "default"
    sid: str | None = None
    temporary = False
    warnings: list[str] = []  # -o json reports them in the result object
    try:
        with st.client() as probe, closing(daemon):
            chosen = st.pick_model(probe, model, session_model=loaded.model if loaded else None)
            warn_language(chosen, st.model_profile(probe, chosen), language)
            if loaded is None:
                sid = str(daemon.create(model=chosen, tools=tools, cwd=here, mode=mode)["id"])
                temporary = not keep
            else:
                sid = loaded.id
            try:
                if loaded is not None:
                    daemon.update(sid, tools=tools, cwd=here, mode=mode)
                    if chosen != loaded.model:
                        _switch_or_warn(daemon, sid, chosen)
                conversation = ConversationState(model=chosen, tools=tools, cwd=cwd.resolve())
                remote: RemoteRuntime[ConversationState] = RemoteRuntime(
                    daemon, conversation, sid, approve=repl_approver(cwd), console=probe
                )
                remote.sync()
                if explicit_language or normalize(conversation.language) != language:
                    remote.set_language(language)
                before = len(conversation.history)
                result = remote.agent_turn(
                    text,
                    on_event=render.event_printer(fmt, cwd=cwd, warnings=warnings),
                    limits=limits,
                )
            finally:
                # The turn has ended on the daemon (Ctrl+C waits for that), so
                # this cannot hit a running turn; a cleanup error never hides
                # the original one.
                with suppress(XlrError):
                    if temporary:
                        daemon.delete(sid)
                    else:
                        daemon.close_session(sid)
            if temporary:
                sid = None
    except XlrError as exc:
        fail(exc)
    fields = _result_fields(
        result,
        model=result.model,
        warnings=warnings,
        session=sid,
        messages=conversation.history[before:],
    )
    _emit_result(fmt, fields)
    if result.stopped not in SUCCEEDED:  # a question back is a turn that worked
        raise typer.Exit(1)


def _result_fields(
    result: AgentResult,
    *,
    model: str | None,
    warnings: list[str],
    session: str | None,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    """The result object of an agent run, the same in this process and through
    the daemon (``render.result_object``)."""
    return {
        "final": result.final,
        "stopped": result.stopped,
        "steps": result.steps,
        "model": model,
        "finish_reason": result.finish_reason,
        "usage": result.usage,
        "trace": [step.as_dict() for step in result.trace],
        "warnings": warnings,
        "session": session,
        "messages": messages,
    }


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
    sampling: Sampling,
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
    try:
        messages, max_tokens = fit_chat(
            built, n_ctx=n_ctx, max_tokens=max_tokens, reasoning=reasoning
        )
    except XlrError as exc:
        fail(exc)
    opts: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "sampling": sampling}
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
    note: str | None = None
    if finish == "length":
        note = (
            f"reply stopped at max_tokens {max_tokens} (--max-tokens); it may be cut off."
            if content.strip()
            else empty_reply_note(max_tokens, reasoning=reasoning)
        )
    step = StepTrace(1, finish, dict(usage or {}), 0, empty=is_blank(content))
    fields: dict[str, Any] = {
        "final": content,
        "stopped": "truncated" if finish == "length" else "done",
        "steps": 1,
        "model": used_model or model,
        "finish_reason": finish,
        "usage": usage,
        "trace": [step.as_dict()],
        "warnings": [note] if note else [],
        "session": session.id if session else None,
        "messages": [*added, assistant],
    }
    _emit_result(fmt, fields, printed=use_stream)
    if note and fmt == "text":  # json and stream-json carry it in warnings
        output.err().print(f"[yellow]note:[/] {note}", highlight=False)
    elif session and fmt == "text":
        output.err().print(f"[dim]session {session.id}[/]")
    if finish == "length":  # cut off: not a complete answer (exit 1, as every early stop)
        raise typer.Exit(1)


def launch_repl(
    st: State,
    *,
    model: str | None = None,
    tools: str | None = None,
    cwd: Path | None = None,
    accept_edits: bool = False,
    cont: bool = False,
    cid: str | None = None,
    save: bool = True,
    plain: bool = False,
    no_agent_stream: bool = False,
    no_alt_screen: bool = False,
    no_daemon: bool = False,
    require_daemon: bool = False,
) -> None:
    """Interactive session (``xlr`` with no command, ``xlr sessions resume``,
    ``xlr attach``): through the running local daemon if there is one (#43),
    otherwise in this process. ``/sessions`` and ``/new`` end the REPL with a
    :class:`Relaunch`; it opens again on that session."""
    while True:
        nxt = _launch_once(
            st,
            model=model,
            tools=tools,
            cwd=cwd,
            accept_edits=accept_edits,
            cont=cont,
            cid=cid,
            save=save,
            plain=plain,
            no_agent_stream=no_agent_stream,
            no_alt_screen=no_alt_screen,
            no_daemon=no_daemon,
            require_daemon=require_daemon,
        )
        if nxt is None:
            return
        # A saved session brings its own model, tools and folder; a new one
        # keeps the ones of the chat it leaves. Edits are approved again.
        cont, cid, accept_edits = False, nxt.session_id, False
        model, tools, cwd = nxt.model, nxt.tools, nxt.cwd


def _launch_once(
    st: State,
    *,
    model: str | None,
    tools: str | None,
    cwd: Path | None,
    accept_edits: bool,
    cont: bool,
    cid: str | None,
    save: bool,
    plain: bool,
    no_agent_stream: bool,
    no_alt_screen: bool,
    no_daemon: bool,
    require_daemon: bool,
) -> Relaunch | None:
    store = SessionStore()
    if require_daemon:
        from xllama_remote.daemon import state as daemon_state

        if daemon_state.read() is None:
            fail(ConfigError("No daemon is running: start one with `xlr daemon start`."))
    session = resume_session(store, cont=cont, cid=cid)
    target = session.id if session else None
    cwd, tools = _workspace_settings(session, cwd, tools, interactive=True)
    temporary_folders: set[Path] = set()
    tools = ensure_trust(cwd, tools, on_once=temporary_folders.add)
    try:
        daemon = _daemon_for(no_daemon=no_daemon, save=save, session_id=target)
        if daemon is not None and cwd in temporary_folders and not daemon.session_folder_grants:
            daemon.close()
            if require_daemon:
                raise ConfigError("Restart the local daemon to use temporary folder trust.")
            daemon = _daemon_for(no_daemon=True, save=save, session_id=target)
    except XlrError as exc:
        fail(exc)
    if daemon is None and require_daemon:
        fail(ConfigError("No daemon is running: start one with `xlr daemon start`."))
    if daemon is not None:
        return _attached_repl(
            st,
            daemon,
            session,
            temporary_folder=cwd in temporary_folders,
            model=model,
            tools=tools,
            cwd=cwd,
            accept_edits=accept_edits,
            plain=plain,
            no_agent_stream=no_agent_stream,
            no_alt_screen=no_alt_screen,
        )
    with st.client() as client, ExitStack() as stack:
        hub = stack.enter_context(mcp_hub(tools, cwd)) if tools != "none" else None

        def select_tools(profile: str) -> str:
            nonlocal hub
            if profile == "none" or hub is not None:
                return profile
            try:
                trusted_profile = ensure_trust(
                    cwd, profile, allow_chat_fallback=True, choose=repl.choose_trust
                )
            except typer.Abort:
                return "none"
            if trusted_profile != "none":
                hub = stack.enter_context(mcp_hub(trusted_profile, cwd))
            return trusted_profile

        try:
            chosen = st.pick_model(client, model, session_model=session.model if session else None)
        except XlrError as exc:
            fail(exc)
        rs = ReplState(model=chosen, tools=tools)
        rs.cwd = cwd.resolve()
        rs.language = st.cfg().language
        if save:
            try:
                if session is None:
                    session = store.create(chosen, cwd=str(cwd), tools=tools)
                else:
                    session.set_header(model=chosen, cwd=str(cwd), tools=tools, mode="default")
            except XlrError as exc:
                fail(exc)

        def factory(s: ReplState) -> Agent:
            return make_agent(
                client,
                model=s.model,
                tools=s.tools,
                cwd=cwd,
                mode=mode_for(repl.accept_edits, False),
                profile=st.model_profile(client, s.model),
                max_tokens=s.max_tokens,
                on_event=repl.agent_event,
                extra_tools=hub.tools if hub is not None else [],
            )

        repl = _build_repl(
            st,
            client,
            rs,
            session=session,
            save=save,
            resumed=cont or cid is not None,
            factory=factory,
            approve=repl_approver(cwd),
            select_tools=select_tools,
            plain=plain,
            no_agent_stream=no_agent_stream,
        )
        repl.accept_edits = accept_edits
        _run_repl(repl, no_alt_screen=no_alt_screen, cached_models=st.cached_model_ids)
    if session and save and repl.relaunch is None:
        output.err().print(
            f"[dim]session {session.id} (resume: xlr sessions resume {session.id})[/]"
        )
    return repl.relaunch


def _daemon_for(*, no_daemon: bool, save: bool, session_id: str | None) -> DaemonClient | None:
    """The running daemon to attach to, or None for the in-process path.

    ``--no-save`` stays in this process (it writes nothing). ``--no-daemon``
    refuses a session the daemon has open: two writers would fight over it."""
    from xllama_remote.daemon import state as daemon_state
    from xllama_remote.daemon.client import DaemonClient

    if not save:
        return None
    if no_daemon:
        running = daemon_state.read()
        if running is not None and session_id is not None and session_id in running.sessions:
            raise ConfigError(
                f"Session {session_id} is open in the running daemon: drop --no-daemon to "
                "attach to it, or close it there first."
            )
        return None
    try:
        return DaemonClient.discover()
    except XlrError as exc:
        raise ConfigError(
            f"A daemon is running but cannot be used: {exc} (or --no-daemon)"
        ) from exc


def _trusted_for_good(cwd: Path) -> bool:
    """Whether the folder has persistent trust for one-shot daemon runs."""
    from xllama_remote.api import config as cfgmod
    from xllama_remote.harness import trust as trust_mod

    return trust_mod.is_trusted(cwd.resolve(), cfgmod.trusted_dirs())


def _switch_or_warn(daemon: DaemonClient, sid: str, model: str) -> None:
    switch = daemon.update(sid, model=model).get("switch") or {}
    if not switch.get("ok"):
        output.err().print(
            f"[yellow]note:[/] the daemon kept the session's model: {switch.get('error')}",
            highlight=False,
        )


def _attached_repl(
    st: State,
    daemon: DaemonClient,
    loaded: Session | None,
    *,
    temporary_folder: bool,
    model: str | None,
    tools: str,
    cwd: Path,
    accept_edits: bool,
    plain: bool,
    no_agent_stream: bool,
    no_alt_screen: bool,
) -> Relaunch | None:
    """The REPL on a session of the running daemon: turns, approvals and
    slash commands go through its API; trust is still asked here."""
    from xllama_remote.daemon import folder_grant
    from xllama_remote.daemon.remote import RemoteRuntime

    here = str(cwd.resolve())
    mode = "accept-edits" if accept_edits else "default"
    with st.client() as client, closing(daemon), ExitStack() as grants:
        folder_allowed = False

        def grant_once(folder: Path) -> None:
            nonlocal folder_allowed
            if not folder_allowed:
                if not daemon.session_folder_grants:
                    raise ConfigError("Restart the local daemon to use temporary folder trust.")
                grants.enter_context(folder_grant.hold(daemon.client_id, sid, folder))
                folder_allowed = True

        try:
            chosen = st.pick_model(client, model, session_model=loaded.model if loaded else None)
            if loaded is None:
                initial = "none" if temporary_folder else tools
                sid = str(daemon.create(model=chosen, tools=initial, cwd=here, mode=mode)["id"])
            else:
                sid = loaded.id
            if loaded is not None or temporary_folder:
                try:
                    if temporary_folder:
                        grant_once(cwd)
                    daemon.update(sid, tools=tools, cwd=here, mode=mode)
                except XlrError:
                    if loaded is None:
                        with suppress(XlrError):
                            daemon.delete(sid)
                    raise
            if loaded is not None and chosen != loaded.model:
                _switch_or_warn(daemon, sid, chosen)
            rs = ReplState(model=chosen, tools=tools)
            rs.cwd = cwd.resolve()
            rs.language = st.cfg().language
            remote: RemoteRuntime[ReplState] = RemoteRuntime(
                daemon, rs, sid, approve=repl_approver(cwd), console=client
            )
            remote.sync()
        except XlrError as exc:
            fail(exc)

        def select_tools(profile: str) -> str:
            if profile == "none" or folder_allowed:
                return profile
            try:
                return ensure_trust(
                    cwd,
                    profile,
                    allow_chat_fallback=True,
                    choose=repl.choose_trust,
                    on_once=grant_once,
                )
            except typer.Abort:
                return "none"

        def no_factory(_s: ReplState) -> Agent:
            raise AssertionError("the daemon runs the agent")  # pragma: no cover

        repl = _build_repl(
            st,
            client,
            rs,
            session=loaded,
            save=True,
            resumed=loaded is not None,
            factory=no_factory,
            approve=None,
            select_tools=select_tools,
            plain=plain,
            no_agent_stream=no_agent_stream,
            runtime=remote,
        )
        repl.accept_edits = accept_edits
        repl.disable_launch_edits = lambda: daemon.update(sid, mode="default")
        repl.startup_notes.insert(0, f"attached to the local daemon ({daemon.base_url})")
        try:
            _run_repl(repl, no_alt_screen=no_alt_screen, cached_models=st.cached_model_ids)
        finally:
            # Stop its MCP servers there and free it for --no-daemon; the
            # file stays, and the next attach opens it again.
            with suppress(XlrError):
                daemon.close_session(sid)
    if repl.relaunch is None:
        output.err().print(f"[dim]session {sid} (resume: xlr sessions resume {sid})[/]")
    return repl.relaunch


def _build_repl(
    st: State,
    client: XllamaClient,
    rs: ReplState,
    *,
    session: Session | None,
    save: bool,
    resumed: bool,
    factory: Callable[[ReplState], Agent],
    approve: Callable[[ApprovalRequest], bool] | None,
    select_tools: Callable[[str], str],
    plain: bool,
    no_agent_stream: bool,
    runtime: Runtime[ReplState] | None = None,
) -> Repl:
    """The REPL and its chrome (editor, model picker, notes), for either runtime."""

    def profile_for(model_id: str | None) -> ModelProfile:
        return st.model_profile(client, model_id)

    prof = profile_for(rs.model)
    enhanced = not plain and output.interactive()
    repl = Repl(
        client,
        rs,
        session=session,
        save=save,
        resumed=resumed,
        agent_factory=factory,
        approve=approve,
        out=sys.stdout,
        err=sys.stderr,
        enhanced=enhanced,
        stream_agent=enhanced and not no_agent_stream,
        runtime=runtime,
    )
    repl.apply_profile(prof)  # the same rule as /model
    repl.startup_notes = [n for n in (language_note(rs.model, prof, rs.language),) if n]
    cfg = st.cfg()  # the profile's name only if the URL really came from it
    repl.where = (
        cfg.profile
        if cfg.source == "profile" and cfg.profile
        else urlsplit(cfg.base_url).hostname or ""
    )

    def tool_profiles() -> dict[str, tuple[str, ...]]:
        web = web_settings()
        return {
            key: profile_names(key, web=web.in_profiles, search=web.provider is not None)
            for key in PROFILES
        }

    repl.tool_profiles = tool_profiles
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
    repl.on_model = st.remember_model
    if save:
        repl.list_sessions = lambda: SessionStore().list()
        repl.delete_session = remove_session
    repl.default_model = st.saved_default_model
    return repl


def _run_repl(
    repl: Repl, *, no_alt_screen: bool, cached_models: Callable[[], tuple[str, ...]]
) -> None:
    if repl.enhanced:

        def model_ids() -> tuple[str, ...]:
            current = (repl.state.model,) if repl.state.model else ()
            return tuple(dict.fromkeys((*current, *cached_models())))

        if not no_alt_screen:
            from xllama_remote.ui.fullscreen_session import run_fullscreen

            run_fullscreen(repl, model_ids)
            return

        from xllama_remote.ui.clipboard import osc52
        from xllama_remote.ui.history import draft_history
        from xllama_remote.ui.prompt import prompt_session

        def copy(text: str) -> bool:
            if not sys.stdout.isatty():
                return False
            sys.stdout.write(osc52(text))
            sys.stdout.flush()
            return True

        repl.clipboard = copy
        repl.input_fn = prompt_session(
            models=model_ids,
            color=output.use_color(sys.stdout),
            toolbar=repl.status_line,
            history=draft_history(saved=repl.session is not None),
        ).prompt
    repl.run()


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


def remove_session(session_id: str) -> None:
    """Delete a saved session: through the running daemon if there is one, so
    it never keeps a deleted session open."""
    daemon = _daemon_for(no_daemon=False, save=True, session_id=session_id)
    if daemon is None:
        SessionStore().delete(session_id)
    else:
        with closing(daemon):
            daemon.delete(session_id)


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


def attach_cmd(
    ctx: typer.Context,
    session_id: Annotated[str | None, typer.Argument(help="Default: the latest session.")] = None,
    tools: ReplToolsOpt = None,
    cwd: SessionCwdOpt = None,
    plain: PlainReplOpt = False,
    no_agent_stream: NoAgentStreamOpt = False,
    no_alt_screen: NoAltScreenOpt = False,
) -> None:
    """Open a session of the running daemon in the REPL (fails if none is running)."""
    launch_repl(
        state(ctx),
        tools=tools,
        cwd=cwd,
        cont=session_id is None,
        cid=session_id,
        plain=plain,
        no_agent_stream=no_agent_stream,
        no_alt_screen=no_alt_screen,
        require_daemon=True,
    )


def trust_cmd(
    path: Annotated[Path, typer.Argument(help="Folder to trust for tools.")] = Path("."),
) -> None:
    """Let xlr use tools in this folder (and its subfolders) without asking."""
    from xllama_remote.api import config as cfgmod

    here = path.expanduser().resolve()
    cfgmod.trust_dir(here)
    output.out().print(f"trusted: {here}", markup=False)

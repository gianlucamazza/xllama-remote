# SPDX-License-Identifier: MIT
"""``xlr run`` (one-shot, chat or agent), the REPL launcher and ``xlr sessions``."""

from __future__ import annotations

import sys
from contextlib import closing, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.agent import (
    interactive_tools,
    make_agent,
    mcp_hub,
    mode_for,
    repl_approver,
    warn_language,
)
from xllama_remote.cli.state import (
    State,
    ToolsOpt,
    fail,
    read_prompt,
    resume_session,
    state,
)
from xllama_remote.cli.trust import ensure_trust
from xllama_remote.harness.agent import Agent, is_blank
from xllama_remote.harness.agent_types import (
    DEFAULT_MAX_STEPS,
    MAX_STEPS_LIMIT,
    SUCCEEDED,
    AgentResult,
    StepTrace,
    TurnLimits,
)
from xllama_remote.harness.language import normalize
from xllama_remote.harness.models import (
    ModelProfile,
    empty_reply_note,
    reply_budget,
)
from xllama_remote.harness.permissions import Mode
from xllama_remote.harness.reasoning import ThinkSplitter
from xllama_remote.harness.runtime import (
    REPLY_TOKENS,
    ConversationState,
    SessionRuntime,
)
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.tools.registry import known_profile
from xllama_remote.ui import output, render
from xllama_remote.ui.render import OutputFormat

if TYPE_CHECKING:
    from xllama_remote.api.wire import StreamEvent
    from xllama_remote.daemon.client import DaemonClient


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
        _local_chat_run(
            st,
            text,
            session,
            fmt,
            model=model,
            prof=prof,
            max_tokens=reply_budget(max_tokens, prof),
            language=language,
            cwd=cwd.resolve(),
            system=system,
            stream=stream,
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
    mode = mode_for(accept_edits, False)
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


def _no_agent(_state: ConversationState) -> Agent:
    raise AssertionError("plain chat runs no agent")  # pragma: no cover


def _local_chat_run(
    st: State,
    text: str,
    session: Session | None,
    fmt: OutputFormat,
    *,
    model: str,
    prof: ModelProfile,
    max_tokens: int,
    language: str | None,
    cwd: Path,
    system: str | None,
    stream: bool | None,
) -> None:
    """``xlr run -t none``: one plain-chat turn of a :class:`SessionRuntime`,
    the same path as the REPL's (fitting, reasoning split, saving). A reply
    that ends early saves nothing, as there."""
    conversation = ConversationState(model=model, tools="none", language=language, cwd=cwd)
    use_stream = fmt == "stream-json" or (
        fmt == "text" and (stream if stream is not None else output.is_tty())
    )
    shown = ThinkSplitter()  # what is printed while it streams: the answer only

    def show(parts: list[tuple[bool, str]]) -> None:
        for thinking, piece in parts:
            if thinking or not piece:
                continue
            if fmt == "stream-json":
                output.emit_jsonl({"type": "text", "text": piece})
            else:
                sys.stdout.write(piece)
                sys.stdout.flush()

    def on_event(event: StreamEvent) -> None:
        if use_stream and event.text:
            show(shown.feed(event.text))

    try:
        with st.client() as client:
            runtime = SessionRuntime(client, conversation, session=session, agent_factory=_no_agent)
            runtime.apply_profile(prof)
            conversation.max_tokens = max_tokens  # --max-tokens, through reply_budget()
            before = len(conversation.history)
            try:
                reply = runtime.chat_turn(text, on_event=on_event, system=system)
            finally:
                if use_stream:
                    show(shown.flush())
                    if fmt == "text":
                        sys.stdout.write("\n")
                        sys.stdout.flush()
    except XlrError as exc:
        fail(exc)
    added = conversation.history[before:]
    finish, content = reply.finish_reason, reply.text
    note: str | None = None
    if finish == "length":
        note = (
            f"reply stopped at max_tokens {reply.budget} (--max-tokens); it may be cut off."
            if content.strip()
            else empty_reply_note(reply.budget, reasoning=prof.reasoning)
        )
    step = StepTrace(1, finish, dict(reply.usage or {}), 0, empty=is_blank(content))
    fields: dict[str, Any] = {
        "final": content,
        "stopped": "truncated" if finish == "length" else "done",
        "steps": 1,
        "model": reply.model or model,
        "finish_reason": finish,
        "usage": reply.usage,
        "trace": [step.as_dict()],
        "warnings": [note] if note else [],
        "session": session.id if session else None,
        "messages": added,
    }
    _emit_result(fmt, fields, printed=use_stream)
    if note and fmt == "text":  # json and stream-json carry it in warnings
        output.err().print(f"[yellow]note:[/] {note}", highlight=False)
    elif session and fmt == "text":
        output.err().print(f"[dim]session {session.id}[/]")
    if finish == "length":  # cut off: not a complete answer (exit 1, as every early stop)
        raise typer.Exit(1)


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


def trust_cmd(
    path: Annotated[Path, typer.Argument(help="Folder to trust for tools.")] = Path("."),
) -> None:
    """Let xlr use tools in this folder (and its subfolders) without asking."""
    from xllama_remote.api import config as cfgmod

    here = path.expanduser().resolve()
    cfgmod.trust_dir(here)
    output.out().print(f"trusted: {here}", markup=False)


def remove_session(session_id: str) -> None:
    """Delete a saved session: through the running daemon if there is one, so
    it never keeps a deleted session open."""
    daemon = _daemon_for(no_daemon=False, save=True, session_id=session_id)
    if daemon is None:
        SessionStore().delete(session_id)
    else:
        with closing(daemon):
            daemon.delete(session_id)

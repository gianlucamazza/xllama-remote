# SPDX-License-Identifier: MIT
"""The interactive chat: ``xlr``, ``xlr sessions resume`` and ``xlr attach``
open it in this process or on a session of the local daemon, and reopen it
on another session after ``/sessions`` or ``/new``."""

from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import ExitStack, closing, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from urllib.parse import urlsplit

import typer

from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.agent import (
    language_note,
    make_agent,
    mcp_hub,
    mode_for,
    repl_approver,
    sandbox_mode,
    web_settings,
)
from xllama_remote.cli.run import (
    NoAgentStreamOpt,
    NoAltScreenOpt,
    PlainReplOpt,
    ReplToolsOpt,
    SessionCwdOpt,
    _daemon_for,
    _switch_or_warn,
    _workspace_settings,
    remove_session,
)
from xllama_remote.cli.state import (
    State,
    fail,
    resume_session,
    state,
)
from xllama_remote.cli.trust import ensure_trust
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.models import (
    ModelProfile,
)
from xllama_remote.harness.permissions import ApprovalRequest
from xllama_remote.harness.runtime import (
    Runtime,
    SessionRuntime,
)
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.tools.registry import PROFILES, profile_names
from xllama_remote.ui import output
from xllama_remote.ui.repl import Relaunch, Repl, ReplState

if TYPE_CHECKING:
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.daemon.client import DaemonClient


def register(app: typer.Typer) -> None:
    app.command(name="attach")(attach_cmd)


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
    mode = mode_for(accept_edits, False)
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
        remote.on_queue = repl.agent_event  # chat turns' queue status, as agent turns'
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
    repl.list_catalog = lambda: st.catalog_or_empty(client)
    repl.backend_kind = st.backend(client)
    if isinstance(repl.runtime, SessionRuntime):  # a daemon's session: its state says
        repl.runtime.sandbox_mode = sandbox_mode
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

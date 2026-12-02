# SPDX-License-Identifier: MIT
"""``xlr daemon start|status|token``: the local runtime daemon (ADR 0001)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

import typer

from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.cli.agent import make_agent, mode_for, new_mcp_hub, sandbox_mode
from xllama_remote.cli.state import JsonOpt, State, fail, state
from xllama_remote.daemon import DEFAULT_PORT, auth
from xllama_remote.daemon import state as state_mod
from xllama_remote.daemon.gate import ConsoleGate
from xllama_remote.daemon.service import OpenRuntime, Service
from xllama_remote.harness import model_choice
from xllama_remote.harness import trust as trust_mod
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.sessions import Session, SessionStore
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


def _open_runtime(st: State, client: XllamaClient) -> OpenRuntime:
    """How the daemon opens a saved session: the REPL's model and profile
    rules, the session's own folder and tool profile, and its own MCP hub.
    The service gives each turn its approver (#42); the daemon's terminal is
    never asked."""

    def open_runtime(
        session: Session,
    ) -> tuple[SessionRuntime[ConversationState], Callable[[], None]]:
        tools = session.tools or "none"
        cwd = Path(session.cwd) if session.cwd else None
        model = st.pick_model(client, None, session_model=session.model)
        prof = st.model_profile(client, model)
        stack = ExitStack()
        try:
            hub = None
            if tools != "none" and cwd is not None:
                hub = stack.enter_context(new_mcp_hub(tools, cwd))

            def factory(s: ConversationState) -> Agent:
                assert cwd is not None  # tool sessions always have one (Service.create)
                agent = make_agent(
                    client,
                    model=s.model,
                    tools=s.tools,
                    cwd=cwd,
                    mode=mode_for(session.mode == "accept-edits", False),
                    profile=st.model_profile(client, s.model),
                    max_tokens=s.max_tokens,
                    extra_tools=hub.tools if hub is not None else [],
                )
                agent.permissions.ask = None  # never the daemon's own terminal
                return agent

            state = ConversationState(model=model, tools=tools, cwd=cwd, language=st.cfg().language)
            runtime = SessionRuntime(client, state, session=session, agent_factory=factory)
            runtime.apply_profile(prof)
            runtime.profile_for = lambda m: st.model_profile(client, m)
            runtime.list_models = lambda: st.models_or_empty(client, refresh=True)
            runtime.list_catalog = lambda: st.catalog_or_empty(client)
            runtime.backend_kind = st.backend(client)
            runtime.sandbox_mode = sandbox_mode  # the state's "shell" field
            session.set_model(model)  # the header holds the model actually used
        except BaseException:
            stack.close()  # the MCP servers it started, whatever failed after
            raise
        return runtime, stack.close

    return open_runtime


# A tab left open on a phone keeps its session (and MCP servers) for this long.
DEFAULT_IDLE_CLOSE_S = 1800


def _approval_timeout() -> float:
    raw = cfgmod.section("daemon").get("approval_timeout_s", 300)
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not 1 <= raw <= 86400:
        fail(ConfigError(f"[daemon] approval_timeout_s must be 1–86400 seconds, not {raw!r}."))
    return float(raw)


def _queue_wait() -> float:
    raw = cfgmod.section("daemon").get("queue_wait_s", 300)
    ok = not isinstance(raw, bool) and isinstance(raw, int | float)
    if not ok or not (raw == 0 or 1 <= raw <= 3600):
        fail(ConfigError(f"[daemon] queue_wait_s must be 0 (no queue) or 1–3600 s, not {raw!r}."))
    return float(raw)


def _idle_close() -> float:
    raw = cfgmod.section("daemon").get("idle_close_s", DEFAULT_IDLE_CLOSE_S)
    # Below a minute it would race ordinary use (a reply being read, a reconnect).
    ok = not isinstance(raw, bool) and isinstance(raw, int | float)
    if not ok or not (raw == 0 or 60 <= raw <= 604800):
        fail(ConfigError(f"[daemon] idle_close_s must be 0 (never) or 60–604800 s, not {raw!r}."))
    return float(raw)


@daemon_app.command("start")
def start_cmd(
    ctx: typer.Context,
    host: Annotated[
        str,
        typer.Option(
            "--host", help="Address to bind: loopback (default), or a LAN one with --allow-lan."
        ),
    ] = "127.0.0.1",
    allow_lan: Annotated[
        bool,
        typer.Option(
            "--allow-lan",
            help="Listen on a non-loopback address (it can run tools as you; see SECURITY.md).",
        ),
    ] = False,
    port: Annotated[
        int | None,
        typer.Option("--port", min=0, max=65535, help=f"Default: [daemon] port or {DEFAULT_PORT}."),
    ] = None,
) -> None:
    """Run the daemon in the foreground until Ctrl+C."""
    from xllama_remote.daemon.server import bind_address, host_names, serve

    def ready(state: state_mod.DaemonState) -> None:
        shown = f"[{bind.address}]" if ":" in bind.address else bind.address
        where = f"http://{shown}:{state.port}" if bind.lan and not bind.wildcard else state.url
        output.err().print(
            f"xlr daemon on {where} · token in {state.token_path} · Ctrl+C stops it",
            markup=False,
            highlight=False,
        )
        if bind.lan:
            names = ", ".join(extra) if extra else "its address"
            output.err().print(
                f"[yellow]warning:[/] reachable from the network ({names}). Plain HTTP, no TLS: "
                "the token is the only protection and anyone holding it can run tools here. "
                "Trusted LAN or a private tunnel only.",
                highlight=False,
            )

    st = state(ctx)
    try:
        bind = bind_address(host, allow_lan=allow_lan)  # before the console config
        # The names matter only on the LAN; a loopback start ignores them.
        extra = host_names(cfgmod.section("daemon").get("allowed_hosts")) if bind.lan else ()
        with st.client() as client:
            gate = ConsoleGate()
            client.compute_gate = gate.hold  # one console request at a time
            service = Service(
                SessionStore(),
                _open_runtime(st, client),
                trusted=lambda path: trust_mod.is_trusted(path, cfgmod.trusted_dirs()),
                approval_timeout_s=_approval_timeout(),
                idle_close_s=_idle_close(),
                queue_wait_s=_queue_wait(),
                gate=gate,
                # The same rows as the REPL's /model, re-read: the active model
                # changes. A failed read is an error, not an empty list.
                model_choices=lambda: model_choice.choices(
                    st.models(client, refresh=True),
                    st.backend(client),
                    st.catalog_or_empty(client),
                ),
            )
            serve(
                host,
                _port() if port is None else port,
                allow_lan=allow_lan,
                extra_hosts=extra,
                on_ready=ready,
                service=service,
            )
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
        output.err().print(
            "token replaced; a running daemon refuses the old one from its next request",
            highlight=False,
        )

# SPDX-License-Identifier: MIT
"""Core commands: config, health, doctor, models, chat."""

from __future__ import annotations

import sys
from typing import Annotated, Any

import typer

from xllama_remote.api import catalog
from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import Completion, ModelInfo, StreamEvent
from xllama_remote.api.errors import EXIT_ERROR, StreamTruncatedError, XlrError
from xllama_remote.cli.common import fail, open_session, read_prompt, state
from xllama_remote.harness.context import fit, plain_messages, reply_reserve
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui import doctor, output

JsonOpt = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]

SOURCE_LABEL = {
    "flag": "--base-url flag",
    "env": "environment (XLR_BASE_URL)",
    "profile": "profile",
    "file": "config file",
}


def format_model_line(model: ModelInfo) -> str:
    """One models-list line. The loaded model is marked active."""
    return f"{model.id}  [active]" if model.active else model.id


def register(app: typer.Typer) -> None:
    app.command()(config)
    app.command()(health)
    app.command(name="doctor")(doctor_cmd)
    app.command()(models)
    app.command()(chat)


def config(
    ctx: typer.Context,
    set_url: Annotated[
        str | None, typer.Option("--set", help="Save a LAN API base URL to the config file.")
    ] = None,
    name: Annotated[
        str | None, typer.Option("--name", help="With --set: save as this named profile.")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", help="With --name: the profile's default model.")
    ] = None,
    default: Annotated[
        bool, typer.Option("--default", help="With --name: make it the default profile.")
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Show or set the LAN API base URL and profiles."""
    st = state(ctx)
    if set_url is not None:
        try:
            if name:
                path = cfgmod.save_profile(name, set_url, model=model, make_default=default)
            else:
                path = cfgmod.write_base_url(set_url)
        except XlrError as exc:
            fail(exc)
        saved = cfgmod.normalize_base_url(set_url)
        con = output.out()
        con.print(f"Saved base URL: {saved}" + (f" (profile {name})" if name else ""))
        con.print(f"Config file: {path}")
        return

    cfg = st.cfg()
    profiles = sorted(cfgmod._profiles(cfgmod.load_file(cfg.config_path)))
    if as_json:
        output.emit_json(
            {
                "base_url": cfg.base_url,
                "source": cfg.source,
                "profile": cfg.profile,
                "model": cfg.model,
                "config_file": str(cfg.config_path),
                "profiles": profiles,
            }
        )
        return
    con = output.out()
    con.print(f"Base URL: {cfg.base_url}", markup=False)
    label = SOURCE_LABEL[cfg.source] + (f" {cfg.profile}" if cfg.source == "profile" else "")
    con.print(f"Source: {label}", markup=False)
    if cfg.profile:
        con.print(f"Profile: {cfg.profile}", markup=False)
    if cfg.model:
        con.print(f"Default model: {cfg.model}", markup=False)
    if profiles:
        con.print(f"Profiles: {', '.join(profiles)}", markup=False)
    con.print(f"Config file: {cfg.config_path}", markup=False)


def health(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """GET /health: is the console listening?"""
    st = state(ctx)
    try:
        with st.client() as client:
            body = client.health()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
    else:
        output.out().print(f"{body.get('service', '?')}: {body.get('status', '?')}", markup=False)


def doctor_cmd(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """Check config, TCP, /health, /v1/models and a one-token chat, in order."""
    st = state(ctx)
    checks = doctor.run(st.cfg(), st.client)
    if as_json:
        output.emit_json([c.as_dict() for c in checks])
    else:
        con = output.out()
        for c in checks:
            mark = "[green]ok[/]  " if c.ok else "[red]FAIL[/]"
            con.print(f"{mark} {c.name:<7} {c.detail}", highlight=False)
            if c.hint and not c.ok:
                con.print(f"      hint: {c.hint}", markup=False)
    if not all(c.ok for c in checks):
        raise typer.Exit(EXIT_ERROR)


def models(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """List servable models. The loaded one is marked active."""
    st = state(ctx)
    try:
        with st.client() as client:
            entries = client.list_models()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(
            [
                {
                    "id": m.id,
                    "active": m.active,
                    "display": catalog.display(m.id),
                    "n_ctx": catalog.n_ctx(m.id),
                    "tools": catalog.tools_validated(m.id),
                }
                for m in entries
            ]
        )
        return
    con = output.out()
    if not entries:
        con.print("No servable models on this console.")
        return
    for entry in entries:
        con.print(format_model_line(entry), markup=False, style="bold" if entry.active else None)


def _print_stream(events: Any) -> StreamEvent:
    last = StreamEvent()
    pieces: list[str] = []
    try:
        for event in events:
            if event.text:
                pieces.append(event.text)
                sys.stdout.write(event.text)
                sys.stdout.flush()
            last = event
    except StreamTruncatedError:
        sys.stdout.write("\n")
        raise
    sys.stdout.write("\n")
    sys.stdout.flush()
    return StreamEvent(
        text="".join(pieces), finish_reason=last.finish_reason, model=last.model, usage=last.usage
    )


def chat(
    ctx: typer.Context,
    prompt: Annotated[
        list[str] | None, typer.Argument(help="Prompt words; - inserts stdin.")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Catalogue id. Default: profile/console.")
    ] = None,
    system: Annotated[str | None, typer.Option("--system", help="System message.")] = None,
    max_tokens: Annotated[int, typer.Option("--max-tokens", help="Reply token cap.")] = 512,
    temperature: Annotated[float | None, typer.Option("--temperature", help="0–2.")] = None,
    stream: Annotated[
        bool | None,
        typer.Option("--stream/--no-stream", help="Stream tokens (default: on a terminal)."),
    ] = None,
    cont: Annotated[bool, typer.Option("--continue", "-c", help="Continue the last session.")] = (
        False
    ),
    cid: Annotated[str | None, typer.Option("--cid", help="Continue this session id.")] = None,
    save: Annotated[bool, typer.Option("--save", help="Save as a new session.")] = False,
    as_json: JsonOpt = False,
) -> None:
    """Send a chat completion to the console."""
    st = state(ctx)
    text = read_prompt(prompt)
    session = open_session(SessionStore(), cont=cont, cid=cid, save=save, model=model)
    model = st.model(model) or (session.model if session else None)

    history: list[dict[str, Any]] = plain_messages(session.messages) if session else []
    if system and not (history and history[0].get("role") == "system"):
        history.insert(0, {"role": "system", "content": system})
    user = {"role": "user", "content": text}
    messages = fit(history + [user], n_ctx=catalog.n_ctx(model), reserve=reply_reserve(max_tokens))
    opts: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": temperature}

    use_stream = stream if stream is not None else (output.is_tty() and not as_json)
    try:
        with st.client() as client:
            if use_stream and not as_json:
                done = _print_stream(client.stream(messages, **opts))
                result = Completion(done.text, [], done.finish_reason, done.model, done.usage)
            else:
                result = client.complete(messages, **opts)
                if not as_json and result.content:
                    output.out().print(result.content, markup=False)
    except StreamTruncatedError as exc:
        if session:
            session.extend([*_new(history, session.messages), user])
        fail(exc)
    except XlrError as exc:
        fail(exc)

    if session:
        new_system = _new(history, session.messages)
        session.extend([*new_system, user, {"role": "assistant", "content": result.content}])
    if as_json:
        output.emit_json(
            {
                "content": result.content,
                "finish_reason": result.finish_reason,
                "model": result.model,
                "usage": result.usage,
                "session": session.id if session else None,
            }
        )
    if result.finish_reason == "length":
        output.err().print(
            f"[yellow]note:[/] reply stopped at --max-tokens {max_tokens}; it may be cut off."
        )
    elif session and not as_json:
        output.err().print(f"[dim]session {session.id}[/]")


def _new(history: list[dict[str, Any]], stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A system message added this turn that the session does not have yet."""
    if history and history[0].get("role") == "system" and (not stored or stored[0] != history[0]):
        return [history[0]]
    return []

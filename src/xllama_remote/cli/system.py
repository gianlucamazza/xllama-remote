# SPDX-License-Identifier: MIT
"""Setup and diagnostics: ``config …``, ``doctor``, ``health``, ``discover``."""

from __future__ import annotations

from typing import Annotated

import typer

from xllama_remote.api import config as cfgmod
from xllama_remote.api import discovery
from xllama_remote.api.errors import EXIT_ERROR, ConfigError, XlrError
from xllama_remote.cli.agent import allow_shell, interactive_tools, sandbox_mode, web_settings
from xllama_remote.cli.state import JsonOpt, fail, state
from xllama_remote.harness.tools.registry import known_profile
from xllama_remote.ui import doctor, output

config_app = typer.Typer(help="Console address and profiles.", invoke_without_command=True)
profile_app = typer.Typer(help="Named consoles.", no_args_is_help=True)
config_app.add_typer(profile_app, name="profile")

SOURCE_LABEL = {
    "flag": "--base-url flag",
    "env": "environment (XLR_BASE_URL)",
    "profile": "profile",
    "file": "config file",
}


def register(app: typer.Typer) -> None:
    app.add_typer(config_app, name="config")
    app.command(name="doctor")(doctor_cmd)
    app.command(name="discover")(discover_cmd)
    app.command()(health)


@config_app.callback()
def config_root(ctx: typer.Context) -> None:
    """Show the resolved console address (same as `config show`)."""
    if ctx.invoked_subcommand is None:
        show(ctx)


@config_app.command()
def show(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """Show the resolved base URL, its source and the profiles."""
    cfg = state(ctx).cfg()
    names = sorted(cfgmod.profiles(config_path=cfg.config_path))
    if as_json:
        output.emit_json(
            {
                "base_url": cfg.base_url,
                "source": cfg.source,
                "profile": cfg.profile,
                "model": cfg.model,
                "backend": cfg.backend,
                "language": cfg.language,
                "config_file": str(cfg.config_path),
                "profiles": names,
            }
        )
        return
    con = output.out()
    label = SOURCE_LABEL[cfg.source] + (f" {cfg.profile}" if cfg.source == "profile" else "")
    for line in (
        f"Base URL: {cfg.base_url}",
        f"Source: {label}",
        f"Profile: {cfg.profile}" if cfg.profile else "",
        f"Default model: {cfg.model}" if cfg.model else "",
        f"Backend: {cfg.backend}",
        f"Reply language: {cfg.language or 'auto (the model mirrors you)'}",
        f"Profiles: {', '.join(names)}" if names else "",
        f"Config file: {cfg.config_path}",
    ):
        if line:
            con.print(line, markup=False)


@config_app.command("tools")
def config_tools(
    profile: Annotated[str | None, typer.Argument(help="Default interactive tool profile.")] = None,
) -> None:
    """Show or change the tool profile for new interactive sessions."""
    try:
        if profile is not None:
            if not known_profile(profile):
                raise ConfigError(f"Unknown tool profile {profile!r}.")
            cfgmod.set_interactive_tools(profile)
        output.out().print(interactive_tools(), markup=False)
    except XlrError as exc:
        fail(exc)


@config_app.command("set")
def set_url(
    url: Annotated[str, typer.Argument(help="http://<console-ip>:11434, /v1 optional")],
) -> None:
    """Save the top-level base URL (used when no profile is selected)."""
    try:
        path = cfgmod.write_base_url(url)
    except XlrError as exc:
        fail(exc)
    output.out().print(f"Saved base URL: {cfgmod.normalize_base_url(url)}", markup=False)
    output.out().print(f"Config file: {path}", markup=False)


@config_app.command("use")
def use(name: str) -> None:
    """Make a profile the default."""
    try:
        cfgmod.use_profile(name)
    except XlrError as exc:
        fail(exc)
    output.out().print(f"default profile: {name}", markup=False)


@profile_app.command("add")
def profile_add(
    name: str,
    url: Annotated[str, typer.Argument(help="http://<console-ip>:11434, /v1 optional")],
    model: Annotated[str | None, typer.Option("--model", "-m", help="Default model.")] = None,
    default: Annotated[bool, typer.Option("--default", help="Make it the default.")] = False,
) -> None:
    """Add or replace a named console."""
    try:
        cfgmod.save_profile(name, url, model=model, make_default=default)
    except XlrError as exc:
        fail(exc)
    suffix = " (default)" if default else ""
    output.out().print(f"profile {name}: {cfgmod.normalize_base_url(url)}{suffix}", markup=False)


@profile_app.command("rm")
def profile_rm(name: str) -> None:
    """Remove a named console."""
    try:
        cfgmod.remove_profile(name)
    except XlrError as exc:
        fail(exc)
    output.out().print(f"removed profile {name}", markup=False)


@profile_app.command("ls")
def profile_ls(as_json: JsonOpt = False) -> None:
    """List profiles."""
    found = cfgmod.profiles()
    default = cfgmod.load_file().get("default_profile")
    if as_json:
        output.emit_json({"default": default, "profiles": found})
        return
    for name, entry in sorted(found.items()):
        mark = "*" if name == default else " "
        model = f"  ({entry['model']})" if entry.get("model") else ""
        output.out().print(f"{mark} {name}  {entry.get('base_url')}{model}", markup=False)


def doctor_cmd(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """Check config, TCP, /health, /v1/models and a one-token chat, in order."""
    st = state(ctx)
    try:
        mode, allow, web = sandbox_mode(), allow_shell(), web_settings()
    except XlrError as exc:
        fail(exc)
    checks = doctor.run(st.cfg(), st.client, sandbox_mode=mode, allow_shell=allow, web=web)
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


def health(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """GET /health: is the console listening?"""
    try:
        with state(ctx).client() as client:
            body = client.health()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
    else:
        output.out().print(f"{body.get('service', '?')}: {body.get('status', '?')}", markup=False)


def discover_cmd(
    subnet: Annotated[
        str | None,
        typer.Option(
            "--subnet", help="Private IPv4 range, default: this network (a /24 of a larger one)."
        ),
    ] = None,
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = discovery.DEFAULT_PORT,
    timeout: Annotated[float, typer.Option("--timeout", help="TCP connect timeout (s).")] = 0.5,
    save: Annotated[
        bool, typer.Option("--save", help="Save the console as base_url if exactly one is found.")
    ] = False,
    as_json: JsonOpt = False,
) -> None:
    """Find xllama consoles on the local network (probes /health; private ranges only)."""
    try:
        net, note = (discovery.parse_subnet(subnet), None) if subnet else discovery.local_subnet()
    except XlrError as exc:
        fail(exc)
    con = output.err()
    if note:
        con.print(note, markup=False)
    con.print(f"scanning {net} port {port}…", markup=False)
    found = discovery.scan(net, port=port, timeout=timeout)
    if as_json:
        output.emit_json([{**c.__dict__, "base_url": c.base_url} for c in found])
    else:
        for c in found:
            version = f" {c.version}" if c.version else ""
            output.out().print(f"{c.base_url}  {c.service}{version}", markup=False)
        if not found:
            con.print(
                "No console found. Is xllama in the foreground with Settings → LAN API on?",
                markup=False,
            )
    if save:
        if len(found) != 1:
            fail(
                XlrError(
                    f"--save needs exactly one console, found {len(found)}; use xlr config set URL."
                )
            )
        path = cfgmod.write_base_url(found[0].base_url)
        con.print(f"saved base_url {found[0].base_url} to {path}", markup=False)
    if not found:
        raise typer.Exit(1)

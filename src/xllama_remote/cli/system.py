# SPDX-License-Identifier: MIT
"""Setup and diagnostics: ``config …``, ``doctor``, ``health``."""

from __future__ import annotations

from typing import Annotated

import typer

from xllama_remote.api import config as cfgmod
from xllama_remote.api.errors import EXIT_ERROR, XlrError
from xllama_remote.cli.common import JsonOpt, fail, sandbox_mode, state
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


@config_app.command("set")
def set_url(url: Annotated[str, typer.Argument(help="http://<console-ip>:11434[/v1]")]) -> None:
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
    url: Annotated[str, typer.Argument(help="http://<console-ip>:11434[/v1]")],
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
    checks = doctor.run(st.cfg(), st.client, sandbox_mode=sandbox_mode())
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

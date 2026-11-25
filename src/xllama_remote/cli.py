"""Typer CLI for `xlr`."""

from __future__ import annotations

from typing import Annotated, Any

import typer
from rich.console import Console

from xllama_remote import __version__
from xllama_remote.client import ModelInfo, XllamaClient
from xllama_remote.config import ResolvedConfig, resolve_base_url, write_base_url
from xllama_remote.errors import ConfigError, XlrError

HELP_SECURITY = (
    "The xllama LAN API is plain HTTP with no authentication, "
    "to be used only on a trusted LAN or through a private tunnel."
)
MICROSOFT_DISCLAIMER = "Independent project, not affiliated with or endorsed by Microsoft."

app = typer.Typer(
    name="xlr",
    help=("Remote CLI for the xllama LAN API on Xbox Series X|S. " + MICROSOFT_DISCLAIMER),
    epilog=HELP_SECURITY,
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _console() -> Console:
    # Construct per call so CliRunner/stdout redirection is honoured.
    return Console()


def _err_console() -> Console:
    return Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        _console().print(f"xlr {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    base_url: Annotated[
        str | None,
        typer.Option(
            "--base-url",
            help="OpenAI-compatible LAN API root, e.g. http://<console-ip>:11434/v1",
        ),
    ] = None,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the xlr version and exit.",
        ),
    ] = False,
) -> None:
    """Thin remote client. Inference stays on the console."""
    ctx.ensure_object(dict)
    ctx.obj["base_url"] = base_url


def _fail(exc: BaseException) -> None:
    _err_console().print(str(exc), markup=False)
    raise typer.Exit(code=1) from exc


def _resolved(ctx: typer.Context) -> ResolvedConfig:
    try:
        return resolve_base_url(ctx.obj.get("base_url"))
    except ConfigError as exc:
        _fail(exc)
        raise  # pragma: no cover


def _client(cfg: ResolvedConfig) -> XllamaClient:
    return XllamaClient(cfg.base_url)


def format_model_line(model: ModelInfo) -> str:
    """One models-list line. The loaded model is marked active."""
    if model.active:
        return f"{model.id}  [active]"
    return model.id


@app.command()
def config(
    ctx: typer.Context,
    set_url: Annotated[
        str | None,
        typer.Option(
            "--set",
            help="Save the LAN API base URL to the user config file.",
        ),
    ] = None,
) -> None:
    """Show or set the LAN API base URL."""
    if set_url is not None:
        try:
            path = write_base_url(set_url)
            saved = resolve_base_url(config_path=path)
        except ConfigError as exc:
            _fail(exc)
            return
        out = _console()
        out.print(f"Saved base URL: {saved.base_url}")
        out.print(f"Config file: {path}")
        return

    try:
        cfg = resolve_base_url(ctx.obj.get("base_url"))
    except ConfigError as exc:
        _fail(exc)
        return
    source_label = {
        "flag": "--base-url flag",
        "env": "environment (XLR_BASE_URL)",
        "file": "config file",
    }[cfg.source]
    out = _console()
    out.print(f"Base URL: {cfg.base_url}")
    out.print(f"Source: {source_label}")
    out.print(f"Config file: {cfg.config_path}")


@app.command()
def models(ctx: typer.Context) -> None:
    """List servable models. The loaded one is marked active."""
    cfg = _resolved(ctx)
    try:
        with _client(cfg) as client:
            entries = client.list_models()
    except XlrError as exc:
        _fail(exc)
        return
    out = _console()
    if not entries:
        out.print("No servable models on this console.")
        return
    for entry in entries:
        # markup=False: `[active]` is literal text, not a Rich tag.
        out.print(
            format_model_line(entry),
            markup=False,
            style="bold" if entry.active else None,
        )


@app.command()
def chat(
    ctx: typer.Context,
    prompt: Annotated[str, typer.Argument(help="User prompt.")],
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Catalogue id. Omitted: console default."),
    ] = None,
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", help="Maximum completion tokens (xllama default 512)."),
    ] = 512,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Sampling temperature (0–2)."),
    ] = None,
    system: Annotated[
        str | None,
        typer.Option("--system", help="Optional system message."),
    ] = None,
    stream: Annotated[
        bool,
        typer.Option("--stream", help="Print SSE token pieces as they arrive."),
    ] = False,
) -> None:
    """Send one chat completion to the console."""
    cfg = _resolved(ctx)
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
    }
    try:
        with _client(cfg) as client:
            if stream:
                _print_stream(client, prompt, kwargs)
            else:
                result = client.chat(prompt, stream=False, **kwargs)
                if result.content:
                    _console().print(result.content, markup=False)
    except XlrError as exc:
        _fail(exc)


def _print_stream(client: XllamaClient, prompt: str, kwargs: dict[str, Any]) -> None:
    # Token pieces should appear immediately; Rich pretty-printing would buffer them.
    out = _console().file
    for event in client.iter_chat(prompt, **kwargs):
        if event.content:
            out.write(event.content)
            out.flush()
    out.write("\n")
    out.flush()

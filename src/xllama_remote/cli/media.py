# SPDX-License-Identifier: MIT
"""Model download, embeddings, images, preferences and training status."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from xllama_remote import output
from xllama_remote.cli.common import fail, read_prompt, state
from xllama_remote.cli.core import JsonOpt
from xllama_remote.errors import XlrError

train_app = typer.Typer(help="On-device training status.", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.command()(pull)
    app.command()(embed)
    app.command()(image)
    app.command(name="prefs")(prefs)
    app.add_typer(train_app, name="train")


def pull(
    ctx: typer.Context,
    model: Annotated[str, typer.Argument(help="Catalogue id or alias, e.g. lfm25-350m.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print NDJSON progress.")] = False,
) -> None:
    """Download a model from the built-in catalogue onto the console, then load it."""
    st = state(ctx)
    try:
        with st.client() as client:
            if as_json:
                for record in client.pull(model):
                    output.emit_jsonl(record)
                return
            with Progress(
                TextColumn("{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                console=output.err(),
                transient=True,
            ) as bar:
                task = bar.add_task(model, total=None)
                last = ""
                for record in client.pull(model):
                    status = str(record.get("status", ""))
                    total, done = record.get("total"), record.get("completed")
                    if isinstance(total, int) and isinstance(done, int):
                        bar.update(task, total=total, completed=done, description=status)
                    elif status != last:
                        bar.update(task, description=status)
                    last = status
    except XlrError as exc:
        fail(exc)
    output.out().print(f"{model}: {last or 'success'}", markup=False)


def embed(
    ctx: typer.Context,
    texts: Annotated[list[str] | None, typer.Argument(help="Inputs, or - for stdin.")] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="embed-bge-m3 or embed-nomic-v2-moe.")
    ] = None,
    dimensions: Annotated[int | None, typer.Option(help="Truncate to this width.")] = None,
    as_json: JsonOpt = False,
) -> None:
    """Embed text (POST /v1/embeddings). nomic needs a search_query:/search_document: prefix."""
    st = state(ctx)
    inputs: list[str] = list(texts or [])
    if not inputs or inputs == ["-"]:
        inputs = [line for line in read_prompt("-").splitlines() if line.strip()]
    try:
        with st.client() as client:
            body = client.embed(
                inputs if len(inputs) > 1 else inputs[0],
                model=st.model(model),
                dimensions=dimensions,
            )
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
        return
    con = output.out()
    for item in body.get("data", []):
        vec = item.get("embedding") or []
        head = ", ".join(f"{v:.4f}" for v in vec[:4]) if isinstance(vec, list) else "base64"
        con.print(f"[{item.get('index')}] dim={len(vec)} [{head}, …]", markup=False)


def image(
    ctx: typer.Context,
    prompt: Annotated[str, typer.Argument(help="Image prompt.")],
    out: Annotated[Path, typer.Option("--output", "-o", help="PNG file to write.")] = Path(
        "xlr-image.png"
    ),
    steps: Annotated[int, typer.Option(min=1, max=4, help="SD-Turbo steps (1–4).")] = 1,
    seed: Annotated[int | None, typer.Option(help="Seed for reproducible output.")] = None,
) -> None:
    """Generate an image with SD-Turbo on the console."""
    st = state(ctx)
    try:
        with st.client() as client:
            body = client.image(prompt, steps=steps, seed=seed)
    except XlrError as exc:
        fail(exc)
    data = body.get("data") or []
    b64 = data[0].get("b64_json") if data and isinstance(data[0], dict) else None
    if not isinstance(b64, str):
        fail(XlrError("The console returned no image data."))
    out.write_bytes(base64.b64decode(b64))
    output.out().print(f"wrote {out}", markup=False)


def prefs(
    ctx: typer.Context,
    label: Annotated[str, typer.Argument(help="like | dislike | correction | implicit")],
    user: Annotated[str, typer.Option("--user", help="The user turn.")],
    assistant: Annotated[str, typer.Option("--assistant", help="The rated assistant turn.")],
    preferred: Annotated[
        str | None, typer.Option("--preferred", help="Better answer (label correction).")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Record a preference sample for on-device training."""
    if label not in {"like", "dislike", "correction", "implicit"}:
        fail(XlrError("label must be like, dislike, correction or implicit."))
    st = state(ctx)
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    try:
        with st.client() as client:
            body = client.preference(label, msgs, preferred_assistant=preferred)
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
    else:
        output.out().print(f"saved {body.get('label', label)} → {body.get('path', '?')}")


@train_app.command("status")
def train_status(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """Show the on-device training snapshot (does not start a job)."""
    st = state(ctx)
    try:
        with st.client() as client:
            body = client.training_status()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
        return
    con = output.out()
    con.print(f"state: {body.get('state', '?')}", markup=False)
    con.print(f"usable samples: {body.get('usable_samples', '?')}", markup=False)
    progress = body.get("progress")
    if isinstance(progress, dict):
        con.print(f"progress: {progress}", markup=False)

# SPDX-License-Identifier: MIT
"""``xlr model ls|pull|show``: models on the console."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from xllama_remote.api import catalog
from xllama_remote.api.client import ModelInfo
from xllama_remote.api.errors import XlrError
from xllama_remote.cli.common import JsonOpt, fail, state
from xllama_remote.ui import output

model_app = typer.Typer(help="Models on the console.", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.add_typer(model_app, name="model")


def format_model_line(model: ModelInfo) -> str:
    """One list line. The loaded model is marked active."""
    return f"{model.id}  [active]" if model.active else model.id


def _info(model_id: str, active: bool | None) -> dict[str, Any]:
    entry = catalog.entry(model_id)
    return {
        "id": model_id,
        "active": active,
        "display": entry.display if entry else None,
        "kind": entry.kind if entry else None,
        "role": (entry.role or None) if entry else None,
        "n_ctx": catalog.n_ctx(model_id),
        "tools": catalog.tools_validated(model_id),
    }


@model_app.command("ls")
def ls(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """List servable models; the loaded one is marked active."""
    try:
        with state(ctx).client() as client:
            entries = client.list_models()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json([_info(m.id, m.active) for m in entries])
        return
    con = output.out()
    if not entries:
        con.print("No servable models on this console. Try: xlr model pull lfm25-350m")
    for m in entries:
        con.print(format_model_line(m), markup=False, style="bold" if m.active else None)


@model_app.command("show")
def show(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(metavar="ID")],
    as_json: JsonOpt = False,
) -> None:
    """Catalogue facts for one model, and whether it is on the console."""
    try:
        with state(ctx).client() as client:
            entries = {m.id: m for m in client.list_models()}
    except XlrError as exc:
        fail(exc)
    on_console = model_id in entries
    info = _info(model_id, entries[model_id].active if on_console else None)
    info["on_console"] = on_console
    if as_json:
        output.emit_json(info)
        return
    con = output.out()
    con.print(f"{model_id}  {info['display'] or '(not in the catalogue)'}", markup=False)
    con.print(f"  kind: {info['kind'] or '?'}  role: {info['role'] or 'chat'}", markup=False)
    con.print(f"  context: {info['n_ctx']} tokens", markup=False)
    con.print(f"  tool calls: {'validated' if info['tools'] else 'not validated'}", markup=False)
    status = "active" if info["active"] else "on the console" if on_console else "not downloaded"
    con.print(f"  status: {status}", markup=False)


@model_app.command("pull")
def pull(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(metavar="ID", help="Catalogue id or alias.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print NDJSON progress.")] = False,
) -> None:
    """Download a catalogue model onto the console, then load it."""
    fixed = catalog.canonical(model_id)
    if fixed and fixed != model_id:
        output.err().print(f"using catalogue id {fixed} (ids are lowercase)", markup=False)
        model_id = fixed
    elif fixed is None:
        close = catalog.suggest(model_id)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        output.err().print(
            f"note: {model_id} is not in xlr's copy of the catalogue.{hint}", markup=False
        )
    last = ""
    try:
        with state(ctx).client() as client:
            if as_json:
                for record in client.pull(model_id):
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
                task = bar.add_task(model_id, total=None)
                for record in client.pull(model_id):
                    status = str(record.get("status", ""))
                    total, done = record.get("total"), record.get("completed")
                    if isinstance(total, int) and isinstance(done, int):
                        bar.update(task, total=total, completed=done, description=status)
                    elif status != last:
                        bar.update(task, description=status)
                    last = status
    except XlrError as exc:
        fail(exc)
    output.out().print(f"{model_id}: {last}", markup=False)


@model_app.command("eval")
def eval_cmd(
    ctx: typer.Context,
    model_id: Annotated[str | None, typer.Argument(metavar="[ID]", help="Default: active.")] = None,
    variant: Annotated[str, typer.Option("--variant", help="Name stored with the report.")] = (
        "base"
    ),
    save: Annotated[bool, typer.Option("--save", help="Store the report for comparisons.")] = False,
    compare_to: Annotated[
        Path | None, typer.Option("--compare", help="A saved report to compare against.")
    ] = None,
    only: Annotated[
        str | None, typer.Option("--only", help="Run one category, e.g. irrelevance.")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Measure tool use on a model with the fixed suite (single, irrelevance, multi-turn…)."""
    from xllama_remote.harness import evals

    st = state(ctx)
    con = output.err()
    cases = [c for c in evals.load_cases() if only in (None, c.category)]

    def show(r: evals.CaseResult) -> None:
        if as_json:
            return
        mark = "ok  " if r.ok else "FAIL"
        want = "|".join(e or "-" for e in r.expect)
        extra = f" lang={r.reply_lang}" if r.reply_lang else ""
        extra += f" args={r.got_args}" if r.args_ok is False else ""
        extra += f" error={r.error}" if r.error else ""
        con.print(
            f"{mark} {r.id:22} want={want:15} got={r.got or '-':10} {r.seconds:5.1f}s{extra}",
            markup=False,
        )

    try:
        with st.client() as client:
            model = st.model(model_id) or next(
                (m.id for m in client.list_models() if m.active), None
            )
            report = evals.run(client, model, variant=variant, cases=cases, on_result=show)
    except XlrError as exc:
        fail(exc)
    data = report.as_dict()
    if save:
        data["saved_to"] = str(evals.save(report))
    if compare_to:
        data["compare"] = evals.compare(data, json.loads(compare_to.read_text(encoding="utf-8")))
    if as_json:
        output.emit_json(data)
        return
    summary = data["summary"]
    out = output.out()
    out.print(
        f"{model} [{variant}] suite {report.suite}: {summary['passed']}/{summary['total']}",
        markup=False,
    )
    for key in ("by_category", "text_instead_of_call", "language_match", "median_seconds"):
        out.print(f"  {key}: {summary[key]}", markup=False)
    if "compare" in data:
        out.print(f"  vs baseline: {data['compare']}", markup=False)
    if "saved_to" in data:
        out.print(f"  saved: {data['saved_to']}", markup=False)

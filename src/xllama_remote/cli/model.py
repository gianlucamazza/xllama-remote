# SPDX-License-Identifier: MIT
"""``xlr model ls|show|use|pull|eval``: models on the backend and the tool-use suite."""

from __future__ import annotations

import dataclasses
import difflib
import json
import os
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from xllama_remote.api import catalog
from xllama_remote.api import config as cfgmod
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.api.wire import ModelInfo, origin_of, trained_of
from xllama_remote.cli.state import JsonOpt, State, fail, state
from xllama_remote.harness import model_choice
from xllama_remote.harness.model_choice import Downloadable
from xllama_remote.ui import output

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "repetition_penalty")

model_app = typer.Typer(help="Models on the console.", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.add_typer(model_app, name="model")


def model_status(model: ModelInfo, *, default: str | None = None) -> str:
    """Status words of a ``model ls`` row: ``loaded``, ``default``,
    ``trained`` (on the console, xllama #1072), and the role of a model that
    is not for chat."""
    words = ["loaded"] if model.active else []
    if default is not None and model.id == default:
        words.append("default")
    if model.is_trained:
        words.append("trained")
    if not catalog.is_chat(model.id, model.raw):
        words.append(catalog.facts(model.id, model.raw)["role"] or "not for chat")
    return " · ".join(words)


def format_model_lines(
    models: list[ModelInfo],
    *,
    default: str | None = None,
    suggestions: dict[str, str] | None = None,
) -> list[str]:
    """``xlr model ls``: id and status in columns, then the backend's name, as
    the ``/model`` picker shows them."""
    cells = []
    for m in models:
        name = catalog.facts(m.id, m.raw)["display"] or ""
        name = name if name != m.id else ""
        if m.trained and m.trained.base:
            on = "LoRA on" if m.trained.adapter else "base"
            name = " · ".join(filter(None, (name, f"{on} {m.trained.base}")))
        status = model_status(m, default=default)
        if suggestions and m.id in suggestions:
            status = " · ".join(filter(None, (status, suggestions[m.id])))
        cells.append((m.id, status, name))
    return model_choice.columns(cells)


def _info(
    st: State,
    client: XllamaClient,
    model_id: str,
    active: bool | None,
    reported: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prof = st.model_profile(client, model_id)
    data: dict[str, Any] = {"id": model_id, "active": active}
    if st.backend(client) == "xllama" or any(k in (reported or {}) for k in ("kind", "role")):
        # What /v1/models reports (xllama #572), else the xllama catalogue.
        data.update(catalog.facts(model_id, reported))
        data["chat"] = catalog.is_chat(model_id, reported)
    data.update(prof.as_dict())
    # Where the files came from and what a trained model was trained from
    # (xllama #1072); None from a server that does not say.
    data["origin"] = origin_of(reported or {})
    trained = trained_of(reported or {})
    data["trained"] = dataclasses.asdict(trained) if trained else None
    return data


@model_app.command("ls")
def ls(ctx: typer.Context, as_json: JsonOpt = False) -> None:
    """List the backend's models; the loaded one is marked active."""
    st = state(ctx)
    try:
        with st.client() as client:
            entries = st.models(client)
            rows = model_choice.choices(entries, st.backend(client), st.catalog_or_empty(client))
            suggestions = {
                row.id: label
                for row in rows
                if row.on_backend and (label := model_choice.suggestion_label(row))
            }
            data = []
            if as_json:
                for m in entries:
                    info = _info(st, client, m.id, m.active, m.raw)
                    if m.id in suggestions:
                        info["suggestion"] = suggestions[m.id]
                    data.append(info)
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(data)
        return
    con = output.out()
    if not entries:
        con.print("No models on this backend.")
    for m, line in zip(
        entries,
        format_model_lines(entries, default=st.cfg().model, suggestions=suggestions),
        strict=True,
    ):
        con.print(line, markup=False, style="bold" if m.active else None)


@model_app.command("show")
def show(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(metavar="ID")],
    as_json: JsonOpt = False,
) -> None:
    """What xlr knows about a model, and where each fact comes from."""
    st = state(ctx)
    try:
        with st.client() as client:
            entries = {m.id: m for m in st.models(client)}
            on_backend = model_id in entries
            found = entries.get(model_id)
            info = _info(
                st, client, model_id, found.active if found else None, found.raw if found else None
            )
            backend = st.backend(client)
            accepted = client.sampling_fields()
    except XlrError as exc:
        fail(exc)
    info["on_backend"] = on_backend
    info["backend"] = backend
    # The model's sampling values this backend would not take (api/sampling.py).
    profile_sampling = {k: info[k] for k in SAMPLING_FIELDS if info.get(k) is not None}
    info["sampling_ignored"] = sorted(k for k in profile_sampling if k not in accepted)
    if as_json:
        output.emit_json(info)
        return
    con = output.out()
    title = info.get("display") or ""
    con.print(f"{model_id}  {title}  (backend: {backend})".rstrip(), markup=False)
    status = "active" if info["active"] else "available" if on_backend else "not on this backend"
    con.print(f"  status: {status}", markup=False)
    for line in origin_lines(info["origin"], info["trained"]):
        con.print(f"  {line}", markup=False)
    src = info["sources"]
    shown_fields = ("n_ctx", "tools", "reasoning", "languages", *SAMPLING_FIELDS, "max_tools")
    for name in (*shown_fields, "environment"):
        value = info[name]
        shown = ", ".join(value) if isinstance(value, list) else value
        ignored = "  (ignored by this backend)" if name in info["sampling_ignored"] else ""
        con.print(f"  {name}: {shown}  [{src.get(name, 'default')}]{ignored}", markup=False)


ORIGIN_WORDS = {
    "catalogue": "the console's catalogue",
    "override": "the console's own manifest (override)",
    "trained": "trained on the console",
    "custom": "files the catalogue does not describe",
}


def origin_lines(origin: str | None, trained: dict[str, Any] | None) -> list[str]:
    """``model show``: where the model's files came from (xllama #1072) and,
    for a trained model, its base, when and on how many samples. Nothing for a
    server that does not say."""
    if origin is None:
        return []
    lines = [f"origin: {ORIGIN_WORDS.get(origin, origin)}"]
    if trained is None:
        return lines
    base, source = trained.get("base"), trained.get("base_source")
    if base:
        lines.append(f"base: {base}" + (f" ({source})" if source else ""))
    elif source:
        lines.append(f"base: {source}")
    if trained.get("adapter"):
        # xllama #1076: the base's file loads, with this adapter applied.
        lines.append(f"weights: LoRA adapter applied to {base} at load")
    known = {k: trained.get(k) for k in ("method", "created", "samples")}
    lines += [f"{k}: {v}" for k, v in known.items() if v is not None]
    return lines


@model_app.command("use")
def use(
    ctx: typer.Context,
    model_id: Annotated[str | None, typer.Argument(metavar="ID")] = None,
    unset: Annotated[
        bool, typer.Option("--unset", help="Clear the default: start on the backend's own.")
    ] = False,
) -> None:
    """Show or set the default model for new sessions (as /model does in the REPL).

    It is saved in the active profile, else at the top of the config file. An
    id is checked against the backend's list like /model; `-m` and XLR_MODEL
    still win for a single run."""
    st = state(ctx)
    try:
        if unset:
            if model_id is not None:
                raise ConfigError("Pass an ID or --unset, not both.")
            said = st.save_default_model(None)
        elif model_id is None:
            cfg = st.cfg()
            said = f"default model: {cfg.model or 'none (the backend chooses)'}"
            if os.environ.get(cfgmod.ENV_MODEL):
                said += f" (from {cfgmod.ENV_MODEL})"
        else:
            with st.client() as client:
                listed = st.models_or_empty(client)
                verdict = model_choice.validate(
                    model_id, listed, st.backend(client), lambda: st.catalog_or_empty(client)
                )
            if not verdict.ok or verdict.model is None:
                raise ConfigError(f"{verdict.note}.")
            if verdict.note:
                output.err().print(f"[yellow]note:[/] {verdict.note}", highlight=False)
            said = st.save_default_model(verdict.model)
    except XlrError as exc:
        fail(exc)
    output.out().print(said, markup=False)


def _catalogue_id(items: Downloadable, model_id: str) -> str:
    """``model_id`` as the console's catalogue spells it, with a note when it is
    not there or cannot be downloaded now. The pull itself decides: these are
    hints, and a console without ``/api/catalog`` gets none."""
    if items is None:
        return model_id
    found = next((i for i in items if i.id.lower() == model_id.lower()), None)
    if found is None:
        close = difflib.get_close_matches(model_id.lower(), [i.id for i in items], n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        output.err().print(
            f"note: {model_id} is not in the console's catalogue.{hint}", markup=False
        )
        return model_id
    if found.id != model_id:
        output.err().print(f"using catalogue id {found.id}", markup=False)
    if not found.pullable:
        output.err().print(
            f"note: the console reports {found.id} as not downloadable now", markup=False
        )
    return found.id


def _refuse_trained(listed: list[ModelInfo], model_id: str) -> None:
    """A model trained on the console (xllama #1072) is not in any catalogue:
    say so instead of "not in the console's catalogue" and a failed pull."""
    found = next((m for m in listed if m.id.lower() == model_id.lower()), None)
    if found is None or not found.is_trained:
        return
    base = found.trained.base if found.trained else None
    since = f" (from {base})" if base else ""
    raise XlrError(
        f"{found.id} is a model trained on the console{since}: it is already there "
        "and cannot be pulled."
    )


@model_app.command("pull")
def pull(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(metavar="ID", help="Catalogue id or alias.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print NDJSON progress.")] = False,
) -> None:
    """Download a catalogue model onto the console, then load it (xllama only)."""
    last = ""
    st = state(ctx)
    try:
        with st.client() as client:
            st.require(client, "pull", "xlr model pull")
            items = st.catalog_or_empty(client)
            if items is not None and not any(i.id.lower() == model_id.lower() for i in items):
                # Not a catalogue id, or a catalogue that cannot be read now:
                # maybe a model trained on the console, which no pull fetches.
                # A console without /api/catalog (None) predates trained
                # models (xllama #1072), so there is nothing to ask.
                _refuse_trained(st.models_or_empty(client), model_id)
            model_id = _catalogue_id(items, model_id)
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


# Static (evals is imported lazily); tests check it names every evals.VARIANTS key.
VARIANT_HELP = (
    "Harness variant: base, extra-tools, web, lang, lang-full, mirror, "
    "env-user, env-history, env-system, env-off, protocol-auto, protocol-required, "
    "protocol-after-call, protocol-after-call-env-off, ctx-minimal, "
    "compact."
)


@model_app.command("eval")
def eval_cmd(
    ctx: typer.Context,
    model_id: Annotated[str | None, typer.Argument(metavar="[ID]", help="Default: active.")] = None,
    variant: Annotated[
        str,
        typer.Option("--variant", help=VARIANT_HELP),
    ] = ("base"),
    save: Annotated[bool, typer.Option("--save", help="Store the report for comparisons.")] = False,
    compare_to: Annotated[
        Path | None, typer.Option("--compare", help="A saved report to compare against.")
    ] = None,
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="v1: the first tool call (default); task: multi-step tasks on a fixture"
            " project, scored on the outcome; recall: a fact from early in a conversation"
            " longer than the context window; persona: what the model says it is, how it"
            " addresses the user, how long a reply to a small request is.",
        ),
    ] = "v1",
    only: Annotated[
        str | None, typer.Option("--only", help="Run one category, e.g. irrelevance.")
    ] = None,
    repeat: Annotated[
        int,
        typer.Option("--repeat", min=1, max=20, help="Trials per case (pass^1 interval, pass^k)."),
    ] = 1,
    seed: Annotated[int, typer.Option("--seed", help="Trial t sends seed + t.")] = 0,
    as_json: JsonOpt = False,
) -> None:
    """Measure tool use on a model with a fixed suite (v1: single, irrelevance, multi-turn…;
    task: fix, change, inspect)."""
    from xllama_remote.harness import evals

    st = state(ctx)
    con = output.err()
    if suite not in evals.SUITES:
        fail(XlrError(f"Unknown suite {suite!r}. Known: {', '.join(evals.SUITES)}."))
    cases = [c for c in evals.load_cases(suite) if only in (None, c.category)]
    baseline: dict[str, Any] | None = None
    if compare_to:  # before the run: a baseline scored differently is refused now
        baseline = json.loads(compare_to.read_text(encoding="utf-8"))
        try:
            evals.check_comparable(evals.version(suite), baseline)
        except evals.IncomparableReports as exc:
            fail(XlrError(f"Cannot compare with {compare_to}: {exc}."))

    def show(r: evals.CaseResult) -> None:
        if as_json:
            return
        mark = "ok  " if r.ok else "FAIL"
        if r.stopped is not None:  # a task: the outcome, not the first call
            verdicts = " ".join(
                f"{name}={'ok' if v else 'no'}" for name, v in r.checks.items() if v is not None
            )
            extra = f" changed={','.join(r.changed)}" if r.changed else ""
            extra += f" error={r.error}" if r.error else ""
            con.print(
                f"{mark} {r.id:24} {verdicts} stopped={r.stopped} steps={r.steps}"
                f" {r.seconds:5.1f}s{extra}",
                markup=False,
                soft_wrap=True,  # one line per case, also in logs
            )
            return
        want = "|".join(e or "-" for e in r.expect)
        extra = f" lang={r.reply_lang}" if r.reply_lang else ""
        extra += f" args={r.got_args}" if r.checks.get("args") is False else ""
        extra += f" error={r.error}" if r.error else ""
        extra += f" offered={','.join(r.offered)}" if r.offered_ok is False else ""
        con.print(
            f"{mark} {r.id:22} want={want:15} got={r.got or '-':10} {r.seconds:5.1f}s{extra}",
            markup=False,
        )

    try:
        with st.client() as client:
            model = st.pick_model(client, model_id)
            options = {"profile": st.model_profile(client, model)}
            report = evals.run(
                client,
                model,
                variant=variant,
                suite=suite,
                cases=cases,
                on_result=show,
                agent_options=options,
                repeat=repeat,
                seed=seed,
            )
    except XlrError as exc:
        fail(exc)
    data = report.as_dict()
    if save:
        data["saved_to"] = str(evals.save(report))
    if baseline is not None:
        data["compare"] = evals.compare(data, baseline)
    if as_json:
        output.emit_json(data)
        return
    summary = data["summary"]
    out = output.out()
    low, high = summary["pass_rate_ci95"]
    trials = f", {repeat} trials" if repeat > 1 else ""
    out.print(
        f"{model} [{variant}] suite {report.suite_version}: {summary['passed']}/{summary['total']}"
        f" (pass rate {summary['pass_rate']:.0%}, 95% CI {low:.0%}–{high:.0%}{trials})",
        markup=False,
        soft_wrap=True,
    )
    keys: tuple[str, ...] = evals.SHOWN_BY_SUITE[suite]
    if repeat > 1:
        keys = (*keys, "pass_all_trials")
    for key in (*keys, "median_seconds"):
        out.print(f"  {key}: {summary[key]}", markup=False)
    if "compare" in data:
        cmp = data["compare"]
        lo, hi = cmp["change_ci95"]
        verdict = "within noise" if cmp["within_noise"] else "outside noise"
        out.print(
            f"  vs baseline ({cmp['cases']} cases): pass rate {cmp['pass_rate']}"
            f" ({cmp['pass_rate_change']:+.0%}, 95% CI {lo:+.0%}…{hi:+.0%}, {verdict};"
            f" {cmp['cases_changed']['better']} better, {cmp['cases_changed']['worse']} worse,"
            f" sign test p={cmp['p_value']})",
            markup=False,
            soft_wrap=True,
        )
        for key in ("fixed", "broken"):
            if cmp[key]:
                out.print(f"  {key}: {', '.join(cmp[key])}", markup=False)
    if "saved_to" in data:
        out.print(f"  saved: {data['saved_to']}", markup=False)

# SPDX-License-Identifier: MIT
"""Embeddings, images, speech-to-text and on-device training (status, preference samples)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Annotated, Any

import typer

from xllama_remote.api.audio import check_wav
from xllama_remote.api.errors import XlrError
from xllama_remote.cli import experience
from xllama_remote.cli.state import JsonOpt, fail, read_prompt, state
from xllama_remote.harness import model_choice
from xllama_remote.ui import output

train_app = typer.Typer(help="On-device training.", no_args_is_help=True)


def register(app: typer.Typer) -> None:
    app.command()(embed)
    app.command()(image)
    app.command()(transcribe)
    train_app.command(name="prefs")(prefs)
    experience.register(train_app)
    app.add_typer(train_app, name="train")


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
            st.require(client, "image", "xlr image")
            body = client.image(prompt, steps=steps, seed=seed)
    except XlrError as exc:
        fail(exc)
    data = body.get("data") or []
    b64 = data[0].get("b64_json") if data and isinstance(data[0], dict) else None
    if not isinstance(b64, str):
        fail(XlrError("The console returned no image data."))
    out.write_bytes(base64.b64decode(b64))
    output.out().print(f"wrote {out}", markup=False)


NO_TRANSCRIPTION_MODEL = (
    "No speech-to-text model is downloaded on this console: "
    "xlr model pull whisper-base-cpu-fp32 (or name one with --model)."
)


def transcribe(
    ctx: typer.Context,
    audio: Annotated[Path, typer.Argument(help="A 16-bit PCM WAV file, at most 30 s.")],
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Speech-to-text model (default: the first downloaded)."),
    ] = None,
    language: Annotated[
        str | None, typer.Option("--language", "-l", help="Spoken language, e.g. it or en.")
    ] = None,
    prompt: Annotated[
        str | None, typer.Option("--prompt", help="Words to expect (names, terms).")
    ] = None,
    as_json: JsonOpt = False,
) -> None:
    """Transcribe speech on the console (POST /v1/audio/transcriptions)."""
    st = state(ctx)
    try:
        data = audio.read_bytes()
    except OSError as exc:
        fail(XlrError(f"Cannot read {audio}: {exc.strerror or exc}"))
    try:
        seconds = check_wav(data)
        with st.client() as client:
            st.require(client, "transcriptions", "xlr transcribe")
            chosen = model or model_choice.transcription_model(st.models(client))
            if chosen is None:
                raise XlrError(NO_TRANSCRIPTION_MODEL)
            text = client.transcribe(data, model=chosen, language=language, prompt=prompt)
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json({"text": text, "model": chosen, "seconds": round(seconds, 2)})
        return
    output.out().print(text, markup=False)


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
            st.require(client, "prefs", "xlr train prefs")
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
            st.require(client, "train", "xlr train status")
            body = client.training_status()
    except XlrError as exc:
        fail(exc)
    if as_json:
        output.emit_json(body)
        return
    con = output.out()
    con.print(f"state: {body.get('state', '?')}", markup=False)
    con.print(f"usable samples: {body.get('usable_samples', '?')}", markup=False)
    for line in _sample_lines(body):
        con.print(line, markup=False)
    progress = body.get("progress")
    if isinstance(progress, dict):
        con.print(f"progress: {progress}", markup=False)
    message = body.get("outcome_message")
    if isinstance(message, str) and message:
        con.print(f"last run: {message}", markup=False)
    for line in _result_lines(body):
        con.print(line, markup=False)
    model_line = _model_line(body)
    if model_line:
        con.print(model_line, markup=False)


def _sample_lines(body: dict[str, Any]) -> list[str]:
    """The samples by origin (xllama #929): from the console's pad and from
    the LAN API (``xlr train prefs``), and whether training takes the LAN
    ones. A console that predates the fields shows neither line."""
    samples = body.get("samples")
    if not isinstance(samples, dict):
        return []
    pad, lan = samples.get("gui"), samples.get("lan")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (pad, lan)):
        return []
    lines = [f"samples: {pad} from the console · {lan} from the LAN API"]
    if body.get("lan_samples_used") is False:
        lines.append(
            'LAN samples are not used for training: turn on "Also train on samples sent '
            "over the LAN API\" in the console's Settings"
        )
    return lines


def _result_lines(body: dict[str, Any]) -> list[str]:
    """What the last job's ``result`` says: why it failed (a retention gate
    that refused the model is a ``fail`` too, its error starting with
    ``retention:``) and the gate's readings, in nats per token. The server
    sends 0 for both when the gate did not run, so those are not shown."""
    result = body.get("result")
    if not isinstance(result, dict):
        return []
    lines = []
    error = result.get("error")
    if body.get("state") == "fail" and isinstance(error, str) and error:
        lines.append(f"error: {error}")
    base, trained = result.get("retention_loss_base"), result.get("retention_loss_trained")
    numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (base, trained))
    if numbers and (base or trained):
        lines.append(f"retention loss (nats/token): base {base} · trained {trained}")
    dataset = _dataset_line(result.get("dataset"))
    if dataset:
        lines.append(dataset)
    return lines


def _dataset_line(dataset: Any) -> str | None:
    """What the last run read and trained on (xllama ``result.dataset``):
    ``dataset: sha256 791d9daf2c6f · 14 read · 10 used · 3412 tokens ·
    skipped: 2 dislike, 1 not from the pad, 1 duplicate, 0 control tokens``.
    None from a console that does not send it, or when a field is missing."""
    if not isinstance(dataset, dict):
        return None
    digest = dataset.get("sha256")
    keys = (
        "samples_read",
        "samples_used",
        "tokens",
        "skipped_dislike",
        "skipped_origin",
        "duplicates_dropped",
        "refused_control_tokens",
    )
    counts = {k: dataset.get(k) for k in keys}
    if not isinstance(digest, str) or not digest:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in counts.values()):
        return None
    return (
        f"dataset: sha256 {digest[:12]} · {counts['samples_read']} read · "
        f"{counts['samples_used']} used · {counts['tokens']} tokens · skipped: "
        f"{counts['skipped_dislike']} dislike, {counts['skipped_origin']} not from the pad, "
        f"{counts['duplicates_dropped']} duplicate, "
        f"{counts['refused_control_tokens']} control tokens"
    )


def _model_line(body: dict[str, Any]) -> str | None:
    """The trained model the last in-app run published (xllama #1072
    ``model``; each run has its own id since #1076):
    ``model: personalized · trained from lfm25-350m (catalogue) · 12 samples ·
    2026-12-01T21:00:00Z``; a base the console cannot name shows where it
    came from instead. None when there is none, or from an older console."""
    model = body.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("id"), str) or not model["id"]:
        return None

    def text(key: str) -> str | None:
        value = model.get(key)
        return value if isinstance(value, str) and value else None

    base, source = text("base"), text("base_source")
    parts = [model["id"]]
    if base:
        parts.append(f"trained from {base}" + (f" ({source})" if source else ""))
    elif source:
        parts.append(f"base: {source}")
    samples = model.get("samples")
    if isinstance(samples, int) and not isinstance(samples, bool) and samples >= 0:
        parts.append(f"{samples} sample" + ("" if samples == 1 else "s"))
    if text("created"):
        parts.append(str(text("created")))
    return "model: " + " · ".join(parts)

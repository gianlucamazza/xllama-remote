# SPDX-License-Identifier: MIT
"""Which model to use: one set of rules for startup, ``/model`` and the picker.

Pure functions over what ``/v1/models`` listed (``ModelInfo``, raw entries
included) and the backend kind; no I/O, so every rule is testable.

* A listed model must be a chat model (``catalog.is_chat``): embedding,
  speech-to-text, rerank and image models are never picked for chat.
* An id is matched ignoring case, and ``name`` matches a listed
  ``name:latest`` (Ollama); the server's spelling wins.
* Only xllama's list is authoritative (every servable on-device model): an
  unlisted id is refused there, with ``xlr model pull ID`` for a chat model
  of the console's own catalogue (``GET /api/catalog``) not downloaded yet,
  else close ids. Models to download come from that catalogue only, never
  from a copy kept by xlr; a console without it gets no suggestions. Other backends may serve
  ids they do not list (OpenRouter ``:online`` variants, Ollama bare names,
  proxies with partial lists), so an unlisted id is tried, with a warning.
* A model trained on the console (xllama #1072 ``origin: trained``) is a
  model of its own, not one "outside the catalogue": its rows say what it
  was trained from. Older consoles do not say a model's origin, and their
  rows stay as they were.
* When the backend lists nothing (an empty or failed ``/v1/models``) nothing
  can be checked: the id is used as given, without a note.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from xllama_remote.api import catalog
from xllama_remote.api.wire import CatalogItem, Measured, ModelInfo

# What the console can download: GET /api/catalog, or None when it predates it.
Downloadable = Sequence[CatalogItem] | None
TOO_OLD = "this console predates /api/catalog, so xlr suggests no models to download"


@dataclass(frozen=True)
class Verdict:
    """``model`` is the id to use (None when refused); ``note`` goes to the user."""

    model: str | None
    note: str | None = None

    @property
    def ok(self) -> bool:
        return self.model is not None


@dataclass(frozen=True)
class ModelChoice:
    """One row of the model picker."""

    id: str
    display: str | None
    active: bool
    chat: bool
    on_backend: bool
    default: bool = False  # the saved default for new sessions
    # What the backend reports (None: it does not say).
    tools: bool | None = None
    reasoning: bool | None = None
    # xllama: a downloaded model that is not in the catalogue (no display name).
    outside_catalogue: bool = False
    # Rows to download: the approximate size and whether a pull would pass now.
    size_bytes: int = 0
    pullable: bool = True
    # Where the files came from (xllama #1072; None: the server does not say)
    # and, for a model trained on the console, the catalogue id of its base.
    origin: str | None = None
    trained_from: str | None = None
    # From the console's catalogue (xllama #1064), for downloaded rows too:
    # the file format, the one recommended chat model, and what it measured.
    kind: str | None = None
    recommended: bool = False
    suggested_for: str | None = None
    measured: Measured | None = None

    @property
    def trained(self) -> bool:
        return self.origin == "trained"


def trained_note(base: str | None) -> str:
    """What a trained model was trained from: ``trained from lfm25-350m``, or
    ``trained on the console`` when the console cannot name a base."""
    return f"trained from {base}" if base else "trained on the console"


def _outside_catalogue(model: ModelInfo, display: str | None) -> bool:
    """A downloaded xllama model the catalogue does not describe. The
    console's ``origin`` says so when it reports one; an older console
    does not, and a model without a display name is taken to be one."""
    if model.origin is not None:
        return model.origin == "custom"
    return display is None


def _close(model_id: str, ids: Sequence[str]) -> list[str]:
    lowered = {i.lower(): i for i in ids}
    found = difflib.get_close_matches(model_id.lower(), list(lowered), n=3, cutoff=0.6)
    return [lowered[f] for f in found]


def validate(
    model_id: str,
    listed: Sequence[ModelInfo] | None,
    backend: str,
    downloadable: Callable[[], Downloadable] | None = None,
) -> Verdict:
    """Check ``model_id`` against the backend's list (see module doc).
    ``downloadable`` is read only for an id xllama does not list."""
    if not listed:
        return Verdict(model_id)
    by_id = {m.id: m for m in listed}
    wanted = model_id.lower()
    found = (
        by_id.get(model_id)
        or next((m for m in listed if m.id.lower() == wanted), None)
        or next((m for m in listed if m.id.lower() == wanted + ":latest"), None)
    )
    if found is not None:
        if not catalog.is_chat(found.id, found.raw):
            facts = catalog.facts(found.id, found.raw)
            what = facts["role"] or facts["kind"] or "a non-chat model"
            return Verdict(None, f"{found.id} is not a chat model ({what})")
        note = f"using {found.id}" if found.id != model_id else None
        return Verdict(found.id, note)
    chat_ids = [m.id for m in listed if catalog.is_chat(m.id, m.raw)]
    close = _close(model_id, chat_ids)
    hint = f" (did you mean {', '.join(close)}?)" if close else ""
    if backend != "xllama":
        return Verdict(model_id, f"{model_id} is not in the backend's model list; trying it{hint}")
    items = downloadable() if downloadable is not None else None
    known = next((i for i in items or () if i.id.lower() == wanted and i.chat), None)
    if known is not None:
        if not known.pullable:
            return Verdict(
                None,
                f"{known.id} is in the console's catalogue but cannot be downloaded now "
                "(xlr model pull says why)",
            )
        return Verdict(
            None,
            f"{known.id} is in the console's catalogue but not downloaded: "
            f"xlr model pull {known.id}",
        )
    return Verdict(None, f"{model_id} is not on this console{hint or ' (see /model)'}")


NO_TRANSCRIPTION_MODEL = (
    "No speech-to-text model is downloaded on this console: "
    "xlr model pull whisper-base-cpu-fp32 (or name one with --model)."
)


def transcription_model(listed: Sequence[ModelInfo]) -> str | None:
    """The speech-to-text model to use when none is named: the first the
    backend lists with role ``transcription`` (xllama ADR 0016), else None."""
    return next(
        (m.id for m in listed if catalog.facts(m.id, m.raw)["role"] == "transcription"), None
    )


def default_model(listed: Sequence[ModelInfo]) -> str | None:
    """The active chat model, else the first chat model."""
    chat = [m for m in listed if catalog.is_chat(m.id, m.raw)]
    return next((m.id for m in chat if m.active), None) or (chat[0].id if chat else None)


def _flag(raw: dict[str, object], name: str) -> bool | None:
    caps = raw.get("capabilities")
    value = caps.get(name) if isinstance(caps, dict) else None
    return value if isinstance(value, bool) else None


def choices(
    listed: Sequence[ModelInfo], backend: str, downloadable: Downloadable = None
) -> list[ModelChoice]:
    """Picker rows: the backend's chat models (active first), then, on xllama,
    the chat models of the console's catalogue not downloaded yet (shown, not
    selectable). Nothing when the backend listed nothing: an empty or failed
    list says nothing about what is downloaded."""
    if not listed:
        return []
    rows = []
    entries = {item.id.lower(): item for item in downloadable or ()}
    for m in listed:
        if not catalog.is_chat(m.id, m.raw):
            continue
        display = catalog.facts(m.id, m.raw)["display"]
        entry = entries.get(m.id.lower())
        kind = m.raw.get("kind")
        rows.append(
            ModelChoice(
                m.id,
                display,
                m.active,
                True,
                True,
                tools=_flag(m.raw, "tools"),
                reasoning=_flag(m.raw, "reasoning"),
                outside_catalogue=backend == "xllama" and _outside_catalogue(m, display),
                size_bytes=entry.size_bytes if entry else 0,
                origin=m.origin,
                trained_from=m.trained.base if m.trained else None,
                kind=kind if isinstance(kind, str) and kind else entry.kind if entry else None,
                recommended=entry.recommended if entry else False,
                suggested_for=entry.suggested_for if entry else None,
                measured=entry.measured if entry else None,
            )
        )
    rows.sort(key=lambda r: (not r.active, r.id))
    if backend == "xllama" and downloadable:
        present = {m.id.lower() for m in listed}
        rows += [
            ModelChoice(
                item.id,
                item.display,
                False,
                True,
                False,
                reasoning=item.reasoning,
                size_bytes=item.size_bytes,
                pullable=item.pullable,
                kind=item.kind,
                recommended=item.recommended,
                suggested_for=item.suggested_for,
                measured=item.measured,
            )
            for item in sorted(downloadable, key=lambda i: i.id)
            if item.chat and not item.installed and item.id.lower() not in present
        ]
    return rows


def catalogue_note(backend: str, downloadable: Downloadable, listed: bool) -> str | None:
    """What to tell the user when xllama offers nothing to download because
    it predates ``/api/catalog`` (its contract: say so, suggest nothing)."""
    if backend == "xllama" and listed and downloadable is None:
        return TOO_OLD
    return None


def ordered(
    rows: Sequence[ModelChoice], *, current: str | None, default: str | None
) -> list[ModelChoice]:
    """Rows for the picker: this chat's model, the saved default, the model
    the backend has loaded, the other downloaded ones A–Z, then catalogue
    models not downloaded yet. ``default`` marks the saved default's row."""

    def rank(row: ModelChoice) -> tuple[int, int, str]:
        if not row.on_backend:
            return 1, 0, row.id.lower()
        place = 0 if row.id == current else 1 if row.default else 2 if row.active else 3
        return 0, place, row.id.lower()

    marked = [replace(row, default=default is not None and row.id == default) for row in rows]
    return sorted(marked, key=rank)


def facets() -> list[tuple[str, Callable[[ModelChoice], bool]]]:
    """The picker's categories, read from what the backend and the catalogue
    report, never from a display name. A category no row belongs to is not
    shown; "All" comes first, from the picker."""
    return [
        ("On console", lambda row: row.on_backend),
        ("To download", lambda row: not row.on_backend),
        ("Tools", lambda row: row.tools is True),
        ("Reasoning", lambda row: row.reasoning is True),
        ("Trained", lambda row: row.trained),
    ]


def section(row: ModelChoice) -> str:
    """The picker's heading for a row: catalogue models not downloaded yet
    come last, under one heading ('' for the downloaded ones)."""
    return "" if row.on_backend else "To download"


def row_status(row: ModelChoice, *, current: str | None = None) -> str:
    """The short status words of a list row: ``chat · default``, ``loaded``,
    ``recommended``, ``trained``, ``not downloaded`` ('' for none)."""
    words = []
    if row.id == current:
        words.append("chat")
    if row.default:
        words.append("default")
    if row.active:
        words.append("loaded")
    if label := suggestion_label(row):
        words.append(label)
    if row.trained:
        words.append("trained")
    if not row.on_backend:
        words.append("not downloaded" if row.pullable else "cannot download now")
    return " · ".join(words)


def row_abilities(row: ModelChoice) -> str:
    """What the backend says the model can do: ``tools · reasoning``, ``no
    tools`` when it reports that the model cannot call them ('' for nothing
    reported)."""
    words = ["tools" if row.tools else "no tools" if row.tools is False else ""]
    words.append("reasoning" if row.reasoning else "")
    return " · ".join(word for word in words if word)


def row_name(row: ModelChoice) -> str:
    """The backend's name for the model, or why there is none; a trained
    model's adds its base (``Personalized · base lfm25-350m``)."""
    name = row.display if row.display and row.display != row.id else ""
    if row.trained and row.trained_from:
        return " · ".join(filter(None, (name, f"base {row.trained_from}")))
    if name:
        return name
    return "not in the catalogue" if row.outside_catalogue else ""


# What a catalogue ``kind`` is, as the details say it.
KINDS = {"gguf": "GGUF (llama.cpp)", "ort-genai": "ONNX (ONNX Runtime GenAI)"}
HARDWARE = {"xbox-series-s": "Series S", "xbox-series-x": "Series X"}


def download_size(size_bytes: int) -> str:
    """``about 2.4 GB`` / ``about 350 MB`` for a catalogue size; '' when unknown."""
    if size_bytes <= 0:
        return ""
    if size_bytes >= 1_000_000_000:
        return f"about {size_bytes / 1_000_000_000:.1f} GB"
    return f"about {max(1, round(size_bytes / 1_000_000))} MB"


def row_facts(row: ModelChoice) -> list[str]:
    """What the console's catalogue says about a row, one line each: what it
    measured (``Series S: 98.3 tok/s decode · 371.6 tok/s prefill · peak 311
    MiB``), the file format and its size. [] when it says nothing."""
    lines = []
    if (m := row.measured) is not None:
        where = HARDWARE.get(m.hardware, m.hardware)
        parts = [f"{m.decode_tps:.1f} tok/s decode"]
        if m.prefill_tps is not None:
            parts.append(f"{m.prefill_tps:.1f} tok/s prefill")
        parts.append(f"peak {m.peak_mib} MiB")
        lines.append(f"{where}: " + " · ".join(parts))
    kind = KINDS.get(row.kind, row.kind) if row.kind else ""
    # A row to download says its size on the download line.
    size = download_size(row.size_bytes) if row.on_backend else ""
    if kind:
        lines.append(f"Format: {kind}" + (f" · {size}" if size else ""))
    elif size:
        lines.append(f"Size: {size}")
    if row.recommended:
        lines.append("Recommended by the console's catalogue")
    return lines


def columns(cells: Sequence[Sequence[str]]) -> list[str]:
    """Rows of (id, status, …, name) as aligned lines: every cell but the last
    in a column, the name last, so a long name is what a narrow terminal cuts,
    never the status. Empty columns and trailing cells leave no spaces behind."""
    if not cells:
        return []
    count = len(cells[0])
    widths = [max(len(c[i]) for c in cells) for i in range(count - 1)]
    lines = []
    for cell in cells:
        parts = [value.ljust(width) for value, width in zip(cell, widths, strict=False) if width]
        parts.append(cell[-1])
        lines.append("  ".join(parts).rstrip())
    return lines


def row_lines(rows: Sequence[ModelChoice], *, current: str | None = None) -> list[str]:
    """The picker and ``--plain-repl`` list: id, status, abilities, the backend's name."""
    return columns(
        [
            (row.id, row_status(row, current=current), row_abilities(row), row_name(row))
            for row in rows
        ]
    )


def suggestion_label(row: ModelChoice | CatalogItem) -> str | None:
    if row.recommended:
        return "Recommended to start"
    return {
        "balanced_chat": "Balanced chat",
        "larger_chat": "Larger chat model",
        "coding": "Coding",
    }.get(row.suggested_for or "")


def row_label(row: ModelChoice, *, current: str | None = None, show_name: bool = True) -> str:
    """Model identity and status in the plain list and interactive picker."""
    marks = []
    if row.id == current:
        marks.append("[this chat]")
    if row.default:
        marks.append("[default]")
    if row.active:
        marks.append("[active on backend]")
    if label := suggestion_label(row):
        marks.append(f"[{label}]")
    if row.trained:
        marks.append(f"[{trained_note(row.trained_from)}]")
    if not row.on_backend:
        marks.append("[not downloaded]" if row.pullable else "[cannot download now]")
    fields = [row.id]
    # A trained model's base is in its mark, so only its display name here.
    name = (row.display if row.display != row.id else None) if row.trained else row_name(row)
    if show_name and name:
        fields.append(name)
    return "  ".join(fields + marks)

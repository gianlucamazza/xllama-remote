# SPDX-License-Identifier: MIT
"""Which model to use: one set of rules for startup, ``/model`` and the picker.

Pure functions over what ``/v1/models`` listed (``ModelInfo``, raw entries
included) and the backend kind; no I/O, so every rule is testable.

* A listed model must be a chat model (``catalog.is_chat``): embedding and
  image models are never picked for chat.
* An id is matched ignoring case, and ``name`` matches a listed
  ``name:latest`` (Ollama); the server's spelling wins.
* Only xllama's list is authoritative (every servable on-device model): an
  unlisted id is refused there, with ``xlr model pull ID`` for a catalogue
  chat model not downloaded yet, else close ids. Other backends may serve
  ids they do not list (OpenRouter ``:online`` variants, Ollama bare names,
  proxies with partial lists), so an unlisted id is tried, with a warning.
* When the backend lists nothing (an empty or failed ``/v1/models``) nothing
  can be checked: the id is used as given, without a note.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, replace

from xllama_remote.api import catalog
from xllama_remote.api.wire import ModelInfo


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


def _close(model_id: str, ids: Sequence[str]) -> list[str]:
    lowered = {i.lower(): i for i in ids}
    found = difflib.get_close_matches(model_id.lower(), list(lowered), n=3, cutoff=0.6)
    return [lowered[f] for f in found]


def validate(model_id: str, listed: Sequence[ModelInfo] | None, backend: str) -> Verdict:
    """Check ``model_id`` against the backend's list (see module doc)."""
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
    known = catalog.canonical(model_id)
    if known is not None and catalog.is_chat(known):
        return Verdict(
            None,
            f"{known} is in the xllama catalogue but not on this console: xlr model pull {known}",
        )
    return Verdict(None, f"{model_id} is not on this console{hint or ' (see /model)'}")


def default_model(listed: Sequence[ModelInfo]) -> str | None:
    """The active chat model, else the first chat model."""
    chat = [m for m in listed if catalog.is_chat(m.id, m.raw)]
    return next((m.id for m in chat if m.active), None) or (chat[0].id if chat else None)


def choices(listed: Sequence[ModelInfo], backend: str) -> list[ModelChoice]:
    """Picker rows: the backend's chat models (active first), then, on xllama,
    catalogue models not downloaded yet (shown, not selectable). Nothing when
    the backend listed nothing: an empty or failed list says nothing about
    what is downloaded."""
    if not listed:
        return []
    rows = [
        ModelChoice(m.id, catalog.facts(m.id, m.raw)["display"], m.active, True, True)
        for m in listed
        if catalog.is_chat(m.id, m.raw)
    ]
    rows.sort(key=lambda r: (not r.active, r.id))
    if backend == "xllama":
        present = {m.id.lower() for m in listed}
        rows += [
            ModelChoice(i, entry.display, False, True, False)
            for i, entry in sorted(catalog.CATALOG.items())
            if i.lower() not in present and catalog.is_chat(i)
        ]
    return rows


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


def row_status(row: ModelChoice, *, current: str | None = None) -> str:
    """The short status words of a list row: ``chat · default``, ``loaded``,
    ``not downloaded`` ('' for none)."""
    words = []
    if row.id == current:
        words.append("chat")
    if row.default:
        words.append("default")
    if row.active:
        words.append("loaded")
    if not row.on_backend:
        words.append("not downloaded")
    return " · ".join(words)


def columns(cells: Sequence[tuple[str, str, str]]) -> list[str]:
    """Rows of (id, status, name) as aligned lines: id and status in columns,
    the name last, so a long name is what a narrow terminal cuts, never the
    status. Empty trailing cells leave no spaces behind."""
    id_width = max((len(c[0]) for c in cells), default=0)
    status_width = max((len(c[1]) for c in cells), default=0)
    lines = []
    for model, status, name in cells:
        parts = [model.ljust(id_width)]
        if status_width:
            parts.append(status.ljust(status_width))
        parts.append(name)
        lines.append("  ".join(parts).rstrip())
    return lines


def row_lines(rows: Sequence[ModelChoice], *, current: str | None = None) -> list[str]:
    """The picker and ``--plain-repl`` list: id, status, the backend's name."""
    return columns(
        [
            (
                row.id,
                row_status(row, current=current),
                row.display if row.display and row.display != row.id else "",
            )
            for row in rows
        ]
    )


def row_label(row: ModelChoice, *, current: str | None = None, show_name: bool = True) -> str:
    """Model identity and status in the plain list and interactive picker."""
    marks = []
    if row.id == current:
        marks.append("[this chat]")
    if row.default:
        marks.append("[default]")
    if row.active:
        marks.append("[active on backend]")
    if not row.on_backend:
        marks.append("[not downloaded]")
    fields = [row.id]
    if show_name and row.display and row.display != row.id:
        fields.append(row.display)
    return "  ".join(fields + marks)

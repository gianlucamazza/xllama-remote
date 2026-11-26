# SPDX-License-Identifier: MIT
"""Which model to use: one set of rules for startup, ``/model`` and the picker.

Pure functions over what ``/v1/models`` listed (``ModelInfo``, raw entries
included) and the backend kind; no I/O, so every rule is testable.

* A model must be on the backend and be a chat model (``catalog.is_chat``):
  embedding and image models are never picked for chat.
* An id is matched ignoring case (the server's spelling wins).
* On xllama, an id the catalogue knows but the console has not downloaded is
  refused with ``xlr model pull ID``; otherwise close ids are suggested.
* When the backend lists nothing (an empty or failed ``/v1/models``) nothing
  can be checked: the id is accepted with a note rather than refused.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass

from xllama_remote.api import catalog
from xllama_remote.api.client import ModelInfo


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


def _close(model_id: str, ids: Sequence[str]) -> list[str]:
    lowered = {i.lower(): i for i in ids}
    found = difflib.get_close_matches(model_id.lower(), list(lowered), n=3, cutoff=0.6)
    return [lowered[f] for f in found]


def validate(model_id: str, listed: Sequence[ModelInfo] | None, backend: str) -> Verdict:
    """Check ``model_id`` against the backend's list (see module doc)."""
    if not listed:
        return Verdict(model_id, "the backend did not list its models, so it can't be checked")
    by_id = {m.id: m for m in listed}
    found = by_id.get(model_id) or next(
        (m for m in listed if m.id.lower() == model_id.lower()), None
    )
    if found is not None:
        if not catalog.is_chat(found.id, found.raw):
            facts = catalog.facts(found.id, found.raw)
            what = facts["role"] or facts["kind"] or "a non-chat model"
            return Verdict(None, f"{found.id} is not a chat model ({what})")
        note = f"using {found.id}" if found.id != model_id else None
        return Verdict(found.id, note)
    known = catalog.canonical(model_id) if backend == "xllama" else None
    if known is not None:
        return Verdict(
            None,
            f"{known} is in the xllama catalogue but not on this console: xlr model pull {known}",
        )
    chat_ids = [m.id for m in listed if catalog.is_chat(m.id, m.raw)]
    close = _close(model_id, chat_ids)
    hint = f"; did you mean {', '.join(close)}?" if close else "; see /model or `xlr model ls`"
    return Verdict(None, f"{model_id} is not on this backend{hint}")


def default_model(listed: Sequence[ModelInfo]) -> str | None:
    """The active chat model, else the first chat model."""
    chat = [m for m in listed if catalog.is_chat(m.id, m.raw)]
    return next((m.id for m in chat if m.active), None) or (chat[0].id if chat else None)


def choices(listed: Sequence[ModelInfo], backend: str) -> list[ModelChoice]:
    """Picker rows: the backend's chat models (active first), then, on xllama,
    catalogue models not downloaded yet (shown, not selectable)."""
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


def row_label(row: ModelChoice, *, current: str | None = None) -> str:
    """``lfm25-8b-a1b  LFM2.5 8B-A1B  [active, current]`` (plain list and picker)."""
    marks = [m for m, on in (("active", row.active), ("current", row.id == current)) if on]
    if not row.on_backend:
        marks.append("not downloaded")
    name = f"  {row.display}" if row.display and row.display != row.id else ""
    return f"{row.id}{name}" + (f"  [{', '.join(marks)}]" if marks else "")

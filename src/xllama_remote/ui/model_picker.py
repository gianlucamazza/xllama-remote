# SPDX-License-Identifier: MIT
"""Bare ``/model`` in the full editor: pick one of the backend's chat models."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from xllama_remote.harness.model_choice import ModelChoice, row_label
from xllama_remote.harness.models import ModelProfile
from xllama_remote.ui.picker import pick


def pick_model(
    rows: Sequence[ModelChoice],
    *,
    current: str | None,
    profile_for: Callable[[str], ModelProfile],
    color: bool = True,
) -> str | None:
    """The chosen id, or None. Catalogue models not downloaded are listed but
    cannot be chosen; their details say how to get them."""

    initial = next((row for row in rows if row.id == current and row.on_backend), None)
    if initial is None:
        initial = next((row for row in rows if row.on_backend), None)

    def header(row: ModelChoice | None) -> str:
        action = ""
        if row and row.on_backend:
            action = "Enter closes · " if row.id == current else "Enter switches · "
        return f"↑↓ select · {action}Esc cancels"

    def details(row: ModelChoice) -> str:
        if not row.on_backend:
            return f"{row.display or row.id}\nDownload: xlr model pull {row.id}"
        prof = profile_for(row.id)
        tools = "Tool calling supported" if prof.tools else "Tool calling unsupported"
        thinking = " · reasoning" if prof.reasoning else ""
        return f"{row.display or row.id}\nContext {prof.n_ctx} tokens · {tools}{thinking}"

    chosen = pick(
        rows,
        label=lambda row: row_label(row, current=current, show_name=False),
        details=details,
        search=lambda row: f"{row.id} {row.display or ''}",
        header=header,
        initial=initial,
        empty="No matching models",
        selectable=lambda row: row.on_backend,
        color=color,
    )
    return chosen.id if chosen is not None else None

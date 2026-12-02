# SPDX-License-Identifier: MIT
"""Bare ``/model`` in the full editor: pick one of the backend's chat models."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from functools import cache
from queue import SimpleQueue

from prompt_toolkit.layout import Layout

from xllama_remote.harness.model_choice import ModelChoice, row_label, row_lines
from xllama_remote.harness.models import ModelProfile
from xllama_remote.ui.picker import picker_layout, run_picker


def pick_model(
    rows: Sequence[ModelChoice],
    *,
    current: str | None,
    profile_for: Callable[[str], ModelProfile],
    color: bool = True,
) -> str | None:
    """The chosen id, or None. Catalogue models not downloaded are listed but
    cannot be chosen; their details say how to get them."""

    if not rows:
        return None

    @cache
    def summary_for(name: str) -> str:
        return profile_summary(profile_for(name))

    def build(finish: Callable[[str | None], None]) -> Layout:
        return model_picker_layout(rows, current, summary_for, finish)

    return run_picker(build, color=color)


def profile_summary(prof: ModelProfile) -> str:
    """What the picker tells about a model, one fact per line."""
    tools = "Tool calling supported" if prof.tools else "Tool calling unsupported"
    thinking = " · reasoning" if prof.reasoning else ""
    lines = [f"Context {prof.n_ctx} tokens · {tools}{thinking}"]
    if prof.languages:
        lines.append("Languages: " + ", ".join(prof.languages))
    sampling = [
        f"{name} {value}{_origin(prof.sources.get(name, ''))}"
        for name in ("temperature", "top_p", "top_k")
        if (value := getattr(prof, name)) is not None
    ]
    if sampling:
        lines.append("Sampling: " + " · ".join(sampling))
    return "\n".join(lines)


# Where a sampling value comes from (ModelProfile.sources), as the details say it.
ORIGINS = {
    "backend (model)": "model card",
    "backend (default)": "server default",
    "override": "your config",
    "xllama": "xlr catalogue",
    "models.dev": "models.dev",
}


def _origin(source: str) -> str:
    said = ORIGINS.get(source)
    if said is None and source.startswith("xllama (base "):
        # A trained model's value from its base's catalogue entry (xllama #1072).
        said = f"xlr catalogue, {source.removeprefix('xllama (').removesuffix(')')}"
    return f" ({said})" if said else ""


def download_size(size_bytes: int) -> str:
    """``about 2.4 GB`` / ``about 350 MB`` for a catalogue size; '' when unknown."""
    if size_bytes <= 0:
        return ""
    if size_bytes >= 1_000_000_000:
        return f"about {size_bytes / 1_000_000_000:.1f} GB"
    return f"about {max(1, round(size_bytes / 1_000_000))} MB"


class ModelDetails:
    """Show cached profile text immediately; send detail probes to the chat's turn worker."""

    def __init__(
        self, profile_for: Callable[[str], ModelProfile], redraw: Callable[[], None]
    ) -> None:
        self.jobs: SimpleQueue[Callable[[], None] | None] = SimpleQueue()
        self._profile_for = profile_for
        self._redraw = redraw
        self._summaries: dict[str, str] = {}
        self._selected: str | None = None
        self._lock = threading.Lock()

    def summary(self, name: str) -> str:
        with self._lock:
            if name != self._selected:
                self._selected = name
                if name not in self._summaries:
                    self.jobs.put(lambda: self._probe(name))
            return self._summaries.get(name, "Loading model details…")

    def _probe(self, name: str) -> None:
        # Skip highlights that were already navigated past.
        with self._lock:
            if name != self._selected or name in self._summaries:
                return
        try:
            detail = profile_summary(self._profile_for(name))
        except Exception as exc:
            detail = f"Model details unavailable: {exc}"
        with self._lock:
            self._summaries[name] = detail
        self._redraw()


def model_picker_layout(
    rows: Sequence[ModelChoice],
    current: str | None,
    summary_for: Callable[[str], str],
    finish: Callable[[str | None], None],
    *,
    fill: bool = False,
) -> Layout:
    initial = next((row for row in rows if row.id == current and row.on_backend), None)
    if initial is None:
        initial = next((row for row in rows if row.on_backend), None)
    loaded = next((row.id for row in rows if row.active), None)
    # Laid out once over all rows, so the columns stay put while filtering.
    lines = dict(zip((row.id for row in rows), row_lines(rows, current=current), strict=True))

    def label(row: ModelChoice) -> str:
        return lines[row.id]

    def header(row: ModelChoice | None) -> str:
        if row is None:
            return "Esc cancel"
        action = ""
        if row.on_backend:
            action = "Enter keep · " if row.id == current else "Enter switch · "
        return f"↑↓ move · {action}Esc cancel"

    def details(row: ModelChoice) -> str:
        identity = row_label(row, current=current)
        if not row.on_backend:
            size = download_size(row.size_bytes)
            if not row.pullable:
                return f"{identity}\nCannot be downloaded now: xlr model pull {row.id} says why"
            return f"{identity}\nDownload: xlr model pull {row.id}" + (f" ({size})" if size else "")
        lines = [identity, summary_for(row.id)]
        if row.id == current and not row.active and loaded is not None:
            # xllama keeps one model resident; this chat's own loads on its next request.
            lines.append(f"Loads on the next reply ({loaded} is loaded now)")
        if row.default:
            lines.append("Default for new sessions (xlr model use)")
        return "\n".join(lines)

    return picker_layout(
        rows,
        label=label,
        details=details,
        search=lambda row: f"{row.id} {row.display or ''}",
        header=header,
        title="Choose model",
        initial=initial,
        empty="No matching models",
        selectable=lambda row: row.on_backend,
        fill=fill,
        finish=lambda chosen: finish(chosen.id if chosen is not None else None),
    )

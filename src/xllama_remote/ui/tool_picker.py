# SPDX-License-Identifier: MIT
"""Tool profile selection and folder consent inside the fullscreen editor."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from prompt_toolkit.layout import Layout

from xllama_remote.harness.tools.registry import ALIASES
from xllama_remote.ui.picker import picker_layout


def tools_layout(
    current: str,
    writes_allowed: bool,
    profiles: dict[str, tuple[str, ...]],
    finish: Callable[[str | None], None],
) -> Layout:
    current = ALIASES.get(current, current)
    items = list(profiles)
    if writes_allowed:
        items.append("ask")

    def label(item: str) -> str:
        if item == "ask":
            return "Ask before writes again"
        return f"{item} [current]" if item == current else item

    def details(item: str) -> str:
        if item == "ask":
            return "Require approval again for each workspace write."
        if item == "none":
            return "Chat only. No tools."
        tools = profiles[item]
        lines = [", ".join(tools), "Workspace reads allowed."]
        if "write_file" in tools:
            lines.append(
                "Workspace writes allowed this session."
                if writes_allowed
                else "Workspace writes ask."
            )
        lines.append("Shell, web and additional MCP tools ask unless configured to allow.")
        return "\n".join(lines)

    return picker_layout(
        items,
        initial=current,
        title="Tool profile",
        label=label,
        search=label,
        details=details,
        header="Enter select · Esc keep",
        finish=finish,
        fill=True,
    )


def trust_layout(cwd: Path, profile: str, finish: Callable[[str | None], None]) -> Layout:
    options = {
        "deny": "Chat only",
        "once": "Allow for this session",
        "always": "Always trust this folder",
    }
    return picker_layout(
        list(options),
        initial="deny",
        title="Trust folder?",
        label=options.__getitem__,
        search=options.__getitem__,
        details=lambda _: f"{profile} tools in {cwd}",
        header="Enter select · Esc decline",
        finish=finish,
        fill=True,
    )

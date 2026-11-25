# SPDX-License-Identifier: MIT
"""Offer only the tools a request needs.

Liquid AI's tool-use guidance for LFM2/LFM2.5: "only include tools relevant
to the current request". On the console, tool schemas in context also pull
replies toward English and make greetings tool-centric, so a turn with no
file or command intent gets no tools at all and takes the plain chat path.
Keywords cover English and Italian (plus a few common Romance/German forms).
"""

from __future__ import annotations

import re

from xllama_remote.harness.tools import Tool

KEYWORDS: dict[str, tuple[str, ...]] = {
    "list_dir": (
        "list",
        "files",
        "folder",
        "directory",
        "dir",
        "ls",
        "tree",
        "contents",
        "here",
        "file",
        "cartella",
        "directory",
        "elenca",
        "elenco",
        "contenuto",
        "qui",
        "dossier",
        "carpeta",
        "ordner",
        "pasta",
        "project",
        "progetto",
        "repo",
    ),
    "read_file": (
        "read",
        "open",
        "show",
        "cat",
        "view",
        "what does",
        "file",
        "contents",
        "summarize",
        "leggi",
        "apri",
        "mostra",
        "mostrami",
        "riassumi",
        "contenuto",
        "cosa c'è",
        "readme",
        "config",
        ".py",
        ".md",
        ".txt",
        ".json",
        ".toml",
    ),
    "grep": (
        "find",
        "search",
        "grep",
        "where",
        "which file",
        "mention",
        "contains",
        "occurrence",
        "cerca",
        "trova",
        "dove",
        "quale file",
        "contiene",
        "menziona",
        "todo",
        "usages",
    ),
    "write_file": (
        "create",
        "write",
        "save",
        "new file",
        "generate a file",
        "crea",
        "scrivi",
        "salva",
        "nuovo file",
    ),
    "edit_file": (
        "edit",
        "change",
        "replace",
        "fix",
        "rename",
        "update",
        "modify",
        "modifica",
        "cambia",
        "sostituisci",
        "correggi",
        "rinomina",
        "aggiorna",
    ),
    "run_shell": (
        "run",
        "execute",
        "command",
        "shell",
        "terminal",
        "git",
        "test",
        "build",
        "install",
        "esegui",
        "lancia",
        "comando",
        "terminale",
        "compila",
        "installa",
        "pytest",
        "make",
    ),
}
WORD_RE = re.compile(r"[\w.']+")
MAX_TOOLS = 3


def _score(tool: str, text: str, words: set[str]) -> int:
    score = 0
    for kw in KEYWORDS.get(tool, ()):
        if " " in kw or kw.startswith("."):
            score += kw in text
        else:
            score += kw in words
    return score


def select(
    tools: list[Tool], text: str, *, keep_if_recent: bool = False, limit: int = MAX_TOOLS
) -> list[Tool]:
    """Pick at most ``limit`` relevant tools from ``tools`` (an offered profile).

    No match → ``[]`` (plain chat), unless the previous turn used tools and
    this looks like a follow-up (``keep_if_recent``): then the read tools stay.
    Unknown tools (e.g. MCP) are kept only when their name appears in the text.
    """
    if not tools:
        return []
    low = text.lower()
    words = set(WORD_RE.findall(low))
    scored = []
    for tool in tools:
        score = _score(tool.name, low, words) if tool.name in KEYWORDS else (tool.name in low) * 2
        scored.append((score, tool))
    # Stable sort: ties keep the profile order (list_dir before read_file).
    picked = [t for s, t in sorted(scored, key=lambda st: -st[0]) if s > 0][:limit]
    picked.sort(key=lambda t: tools.index(t))
    if not picked and keep_if_recent:
        picked = [t for t in tools if t.risk == "read"][:limit]
    if (
        picked
        and any(t.name == "read_file" for t in tools)
        and all(t.name != "read_file" for t in picked)
    ):
        read = next(t for t in tools if t.name == "read_file")
        picked = [*picked[: limit - 1], read]
    return picked

# SPDX-License-Identifier: MIT
"""BM25 tool retrieval, for when more tools exist than a model should see.

The standard pattern (Anthropic tool search, "Less-is-More", DATE 2025):
keep a few core tools always loaded and retrieve the rest per request. It
only runs when the offered set exceeds ``ModelProfile.max_tools``: with MCP
servers, or a large profile such as ``all`` on a model with few tool slots.
The query is the previous user request plus the current one
(:func:`xllama_remote.harness.turn.retrieval_query`).

Each tool is indexed by its name, description, parameter names and parameter
descriptions, as in Anthropic's BM25 tool search. Matching is lexical: a
request worded differently from the tool ("meetings" for ``list_events``) or
in another language than its description can miss. ``xlr model eval``
measures this as ``retrieval_recall`` (``retrieval`` cases and the
``extra-tools`` variant).
"""

from __future__ import annotations

from xllama_remote.harness import bm25
from xllama_remote.harness.tools import Tool

CORE = ("list_dir", "read_file")


def document(tool: Tool) -> str:
    """The text a tool is retrieved by."""
    parts = [tool.name, tool.description, tool.doc]
    props = tool.parameters.get("properties", {})
    for name, spec in props.items() if isinstance(props, dict) else ():
        parts.append(name)
        if isinstance(spec, dict) and isinstance(spec.get("description"), str):
            parts.append(spec["description"])
    return " ".join(parts)


def rank(tools: list[Tool], query: str) -> list[Tool]:
    """Tools ordered by BM25 score of ``query`` against :func:`document`; ties
    keep the given order, so profile tools stay ahead of added ones."""
    return [tools[i] for i in bm25.rank([document(t) for t in tools], query)]


def select(tools: list[Tool], query: str, limit: int) -> list[Tool]:
    """Core tools plus the best-ranked others, ``limit`` total, in profile order.

    Profile order, not rank order: the same set then gives the same request
    bytes, so a server that reuses the cached prompt prefix (llama.cpp,
    xllama) does not re-evaluate it because two tools swapped places."""
    if len(tools) <= limit:
        return list(tools)
    core = [t for t in tools if t.name in CORE][:limit]
    rest = [t for t in rank(tools, query) if t not in core]
    chosen = {t.name for t in core + rest[: limit - len(core)]}  # names are unique per request
    return [t for t in tools if t.name in chosen]

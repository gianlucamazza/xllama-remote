# SPDX-License-Identifier: MIT
"""BM25 tool retrieval, for when more tools exist than a model should see.

The standard pattern (Anthropic tool search, "Less-is-More", DATE 2025):
keep a few core tools always loaded and retrieve the rest per request. It
trims only when the offered set exceeds ``ModelProfile.max_tools``: with MCP
servers, or a large profile such as ``all`` on a model with few tool slots.
An on-demand tool (``get_current_time``, whose facts the environment block
already gives) is left out of any request it does not match: offered to
every turn, lfm25-350m and lfm25-1.2b-instruct called it for "ciao", "ok"
and "buongiorno" (suite v1, 2026-12-02).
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
    """The tools to offer for ``query``: ``limit`` at most, in profile order.

    An on-demand tool (``Tool.on_demand``) is offered only when ``query``
    matches it (a BM25 score above 0), even if the set fits ``limit``. A set
    that still exceeds ``limit`` keeps the core tools plus the best-ranked
    others; when none of the others matches, the core tools alone. Behind a
    match, the free slots still fill in profile order: tasks need a tool the
    request does not name (``run_shell`` to run the tests after an edit).

    Profile order, not rank order: the same set then gives the same request
    bytes, so a server that reuses the cached prompt prefix (llama.cpp,
    xllama) does not re-evaluate it because two tools swapped places."""
    scored = list(zip(tools, bm25.scores([document(t) for t in tools], query), strict=True))
    scored = [(t, s) for t, s in scored if not t.on_demand or s > 0]
    if len(scored) <= limit:
        return [t for t, _ in scored]
    core = [t for t, _ in scored if t.name in CORE][:limit]
    ranked = sorted(scored, key=lambda pair: -pair[1])  # stable: ties keep profile order
    if not any(s > 0 for t, s in ranked if t not in core):
        return core  # nothing else matches: no tool is offered for being early in the profile
    rest = [t for t, _ in ranked if t not in core]
    chosen = {t.name for t in core + rest[: limit - len(core)]}  # names are unique per request
    return [t for t, _ in scored if t.name in chosen]

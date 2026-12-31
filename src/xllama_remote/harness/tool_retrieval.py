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

from collections.abc import Collection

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


def select(tools: list[Tool], query: str, limit: int, keep: Collection[str] = ()) -> list[Tool]:
    """The tools to offer for ``query``: ``limit`` at most, in profile order.

    An on-demand tool (``Tool.on_demand``) is offered only when ``query``
    matches it (a BM25 score above 0), even if the set fits ``limit``. A set
    that still exceeds ``limit`` keeps the core tools plus the best-ranked
    others; when none of the others matches, the core tools alone. Behind a
    match, the free slots still fill in profile order: tasks need a tool the
    request does not name (``run_shell`` to run the tests after an edit).

    ``keep`` names the set offered to the previous turn, and it is offered
    again while it still holds: it fits ``limit``, every tool it has is still
    in ``tools``, and it has every tool of the fresh selection that ``query``
    matches. An on-demand tool that ``query`` no longer matches leaves it
    alone: the rest of the set stays. Only the free
    slots differ, and those are filled by profile order, not by the request.
    The schemas open the prompt: a set that changed with the request made a
    console with a hybrid cache re-read the whole prompt on every turn
    (1000-1150 tokens, 4-5 s, lfm25-1.2b-instruct, 2026-12-12).

    Profile order, not rank order: the same set then gives the same request
    bytes, so a server that reuses the cached prompt prefix (llama.cpp,
    xllama) does not re-evaluate it because two tools swapped places."""
    scored = list(zip(tools, bm25.scores([document(t) for t in tools], query), strict=True))
    idle = {t.name for t, s in scored if t.on_demand and s <= 0}
    scored = [(t, s) for t, s in scored if t.name not in idle]
    fresh = _fresh(scored, limit)
    held = set(keep) - idle
    previous = [t for t, _ in scored if t.name in held]
    if held and len(previous) == len(held) and len(previous) <= limit:
        matched = {t.name for t, s in scored if s > 0}
        if all(t in previous for t in fresh if t.name in matched):
            return previous
    return fresh


def _fresh(scored: list[tuple[Tool, float]], limit: int) -> list[Tool]:
    if len(scored) <= limit:
        return [t for t, _ in scored]
    core = [t for t, _ in scored if t.name in CORE][:limit]
    ranked = sorted(scored, key=lambda pair: -pair[1])  # stable: ties keep profile order
    if not any(s > 0 for t, s in ranked if t not in core):
        return core  # nothing else matches: no tool is offered for being early in the profile
    rest = [t for t, _ in ranked if t not in core]
    chosen = {t.name for t in core + rest[: limit - len(core)]}  # names are unique per request
    return [t for t, _ in scored if t.name in chosen]

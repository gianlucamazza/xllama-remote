# SPDX-License-Identifier: MIT
"""BM25 tool retrieval, for when more tools exist than a model should see.

The standard pattern (Anthropic tool search, "Less-is-More", DATE 2025):
keep a few core tools always loaded and retrieve the rest per request. It
only runs when the offered set exceeds ``ModelProfile.max_tools`` (e.g.
with MCP servers); the built-in profiles fit without it.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from xllama_remote.harness.tools import Tool

TOKEN = re.compile(r"[a-z0-9]+")
CORE = ("list_dir", "read_file")


def _tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower().replace("_", " "))


def rank(tools: list[Tool], query: str, *, k1: float = 1.5, b: float = 0.75) -> list[Tool]:
    """Tools ordered by BM25 score of ``query`` against name + description."""
    docs = [_tokens(f"{t.name} {t.description}") for t in tools]
    avg = sum(map(len, docs)) / max(len(docs), 1)
    df: Counter[str] = Counter(term for doc in docs for term in set(doc))
    n = len(docs)
    q = _tokens(query)

    def score(doc: list[str]) -> float:
        tf = Counter(doc)
        total = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            total += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avg))
        return total

    scored = sorted(zip(tools, map(score, docs), strict=True), key=lambda ts: -ts[1])
    return [t for t, _ in scored]


def select(tools: list[Tool], query: str, limit: int) -> list[Tool]:
    """Core tools (in profile order) plus the best-ranked others, ``limit`` total."""
    if len(tools) <= limit:
        return list(tools)
    core = [t for t in tools if t.name in CORE][:limit]
    rest = [t for t in rank(tools, query) if t not in core]
    return core + rest[: limit - len(core)]

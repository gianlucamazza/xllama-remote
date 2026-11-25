# SPDX-License-Identifier: MIT
"""Okapi BM25 over short documents: tool descriptions and web page passages."""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[^\W_]+")  # letters and digits in any script, "_" splits


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def scores(docs: list[str], query: str, *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 score of ``query`` against each of ``docs``."""
    toks = [tokens(d) for d in docs]
    avg = sum(map(len, toks)) / max(len(toks), 1) or 1.0
    df: Counter[str] = Counter(term for doc in toks for term in set(doc))
    n = len(toks)
    q = tokens(query)

    def score(doc: list[str]) -> float:
        tf = Counter(doc)
        total = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            total += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(doc) / avg))
        return total

    return [score(doc) for doc in toks]


def rank(docs: list[str], query: str) -> list[int]:
    """Indices of ``docs``, best match first; ties keep the given order."""
    result = scores(docs, query)
    return sorted(range(len(docs)), key=lambda i: -result[i])

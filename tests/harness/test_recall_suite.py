# SPDX-License-Identifier: MIT
"""The recall suite: padding past the context and auto-compaction variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from xllama_remote.harness import compaction
from xllama_remote.harness.context import estimate_tokens
from xllama_remote.harness.evals import runner
from xllama_remote.harness.evals.cases import load_cases
from xllama_remote.harness.models import resolve


def _setup(variant: str, monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> runner._Setup:
    case = load_cases("recall")[0]
    prof = resolve("gemma4-e2b", backend="xllama", database={})

    def fake_compact(_client: Any, history: list[dict[str, Any]], **kw: Any) -> Any:
        calls.append(kw["model"])
        summary = "Summary of the earlier conversation:\nGoal: remember VELUTO-47.\n"
        latest = max(i for i, m in enumerate(history) if m["role"] == "user")
        kept = [dict(m) for m in history[latest:]]
        kept[0]["content"] = summary + kept[0]["content"]
        return compaction.Compacted(kept, summary, latest)

    monkeypatch.setattr(compaction, "compact", fake_compact)
    return runner._Setup(
        None,
        "gemma4-e2b",
        case,
        Path("."),
        list(case.history),
        [],
        runner.VARIANTS[variant],
        prof,
        {},
    )


def test_cases_load_and_pad_past_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = load_cases("recall")
    assert len(cases) == 8 and all(c.mode == "chat" and c.pad_ctx > 1 for c in cases)
    calls: list[str] = []
    s = _setup("base", monkeypatch, calls)
    history = runner._recall_history(s, 2048)
    assert estimate_tokens(history) >= 1.6 * 2048
    assert history[0]["content"].startswith("Il nome in codice") and not calls


def test_compact_variant_summarizes_as_the_history_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    s = _setup("compact", monkeypatch, calls)
    history = runner._recall_history(s, 2048)
    assert len(calls) >= 1
    assert estimate_tokens(history) < 2048
    assert any("VELUTO-47" in str(m.get("content")) for m in history)


def test_compact_variant_goes_on_when_there_is_nothing_to_gain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _setup("compact", monkeypatch, [])
    refused: list[int] = []

    def refuse(_client: Any, history: list[dict[str, Any]], **_kw: Any) -> Any:
        refused.append(len(history))
        raise compaction.NothingToGain("the older turns are already shorter than a summary")

    monkeypatch.setattr(compaction, "compact", refuse)
    assert runner._recall_history(s, 2048) == runner._padded(s.history, s.case, 2048)
    assert refused


def test_every_suite_has_its_summary_lines() -> None:
    from xllama_remote.harness.evals import SHOWN_BY_SUITE, SUITES

    assert set(SHOWN_BY_SUITE) == set(SUITES)

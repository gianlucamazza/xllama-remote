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
        calls.append(kw["prompt"])
        summary = "Summary of the earlier conversation:\nGoal: remember VELUTO-47.\n"
        latest = max(i for i, m in enumerate(history) if m["role"] == "user")
        kept = [dict(m) for m in history[latest:]]
        kept[0]["content"] = summary + kept[0]["content"]
        return compaction.Compacted(kept, summary, latest)

    monkeypatch.setattr(compaction, "compact", fake_compact)
    return runner._Setup(
        None,  # type: ignore[arg-type]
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


@pytest.mark.parametrize(
    ("variant", "prompt"),
    [("compact", compaction.PROMPT), ("compact-structured", compaction.PROMPT_STRUCTURED)],
)
def test_compact_variants_summarize_as_the_history_grows(
    variant: str, prompt: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    s = _setup(variant, monkeypatch, calls)
    history = runner._recall_history(s, 2048)
    assert calls and set(calls) == {prompt}
    assert estimate_tokens(history) < 2048
    assert any("VELUTO-47" in str(m.get("content")) for m in history)

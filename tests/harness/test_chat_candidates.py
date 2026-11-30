# SPDX-License-Identifier: MIT
"""Candidates for long chats on a small context: old environment blocks out
first, compact blocks, a small profile offered whole."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from xllama_remote.harness import environment
from xllama_remote.harness.context import FitState, estimate_tokens, fit
from xllama_remote.harness.tools import get_tools
from xllama_remote.harness.turn import offered_tools

NOW = datetime(2026, 11, 30, 16, 6, tzinfo=timezone(timedelta(hours=1)))


def test_a_compact_block_keeps_only_what_changed(tmp_path: Path) -> None:
    first = environment.block(tmp_path, now=NOW)
    later = environment.block(tmp_path, now=NOW + timedelta(minutes=7))
    assert environment.compact(first, []) == first
    history = [{"role": "user", "content": first}, {"role": "user", "content": "ciao"}]
    short = environment.compact(later, history)
    assert short.splitlines() == [
        environment.TAG,
        "  <current_date>2026-11-30T16:13+01:00</current_date>",
        "</environment_context>",
    ]
    assert environment.is_block({"role": "user", "content": short})
    # Unchanged since the last (compact) block: an empty block, still a block.
    history.append({"role": "user", "content": short})
    assert environment.compact(later, history) == f"{environment.TAG}\n</environment_context>"


def _chat(turns: int, cwd: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = [{"role": "system", "content": "rules"}]
    for i in range(turns):
        block = environment.block(cwd, now=NOW + timedelta(minutes=i))
        out += [
            {"role": "user", "content": block},
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i} " + "w" * 60},
        ]
    return out


def test_old_environment_blocks_go_before_any_turn(tmp_path: Path) -> None:
    chat = _chat(12, tmp_path)
    plain, first = FitState(), FitState()
    budget = estimate_tokens(chat) - 200
    kept = fit(chat, n_ctx=budget, reserve=0, state=plain)
    env_first = fit(chat, n_ctx=budget, reserve=0, state=first, drop_old_env=True)
    assert plain.dropped > 0  # without it, whole turns go
    assert first.old_env_out and first.dropped == 0  # with it, no question or answer is lost
    questions = [m["content"] for m in env_first if m["content"].startswith("question")]
    assert len(questions) == 12 and len(questions) > sum(
        m["content"].startswith("question") for m in kept
    )
    # Only the current turn's block stays.
    assert sum(environment.is_block(m) for m in env_first) == 1


def test_a_small_profile_is_offered_whole_every_turn() -> None:
    pool = get_tools("all")
    sets = {
        tuple(t.name for t in offered_tools(pool, q, max_tools=6, all_when_small=True))
        for q in ("ciao", "che ore sono?", "leggi notes.txt")
    }
    assert sets == {tuple(t.name for t in pool)}
    # A profile far larger than max_tools is still retrieved per turn.
    assert len(offered_tools(pool, "ciao", max_tools=4, all_when_small=True)) == 4

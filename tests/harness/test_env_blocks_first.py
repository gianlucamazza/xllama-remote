# SPDX-License-Identifier: MIT
"""When a long chat overflows, the environment blocks of past turns go before
any question or answer (the current turn's block supersedes them)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from xllama_remote.harness import environment
from xllama_remote.harness.context import FitState, estimate_tokens, fit

NOW = datetime(2026, 11, 30, 16, 6, tzinfo=timezone(timedelta(hours=1)))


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


def test_past_environment_blocks_go_before_any_turn(tmp_path: Path) -> None:
    chat = _chat(12, tmp_path)
    state = FitState()
    budget = estimate_tokens(chat) - 200
    fitted = fit(chat, n_ctx=budget, reserve=0, state=state)
    assert state.old_env_out and state.dropped == 0  # no question or answer is lost
    assert sum(m["content"].startswith("question") for m in fitted) == 12
    assert sum(environment.is_block(m) for m in fitted) == 1  # the current turn's block


def test_blocks_stay_while_the_history_fits(tmp_path: Path) -> None:
    chat = _chat(3, tmp_path)
    state = FitState()
    assert fit(chat, n_ctx=10_000, reserve=0, state=state) == chat
    assert not state.old_env_out


def test_the_next_turn_keeps_the_prefix(tmp_path: Path) -> None:
    """Once out, the next request starts as the last one did: only the previous
    turn's own block leaves, at the end, so the server's cached prefix holds."""
    chat = _chat(12, tmp_path)
    state = FitState()
    budget = estimate_tokens(chat) - 200
    first = fit(chat, n_ctx=budget, reserve=0, state=state)
    longer = [*chat, *_chat(13, tmp_path)[-3:]]
    second = fit(longer, n_ctx=budget, reserve=0, state=state)
    shared = 0
    while shared < len(first) and first[shared] == second[shared]:
        shared += 1
    assert shared >= len(first) - 3  # all but the last turn's block and its exchange

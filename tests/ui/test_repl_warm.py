# SPDX-License-Identifier: MIT
"""The REPL warms the prompt whenever the opening of the next turn changes."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import Mock

import pytest

from xllama_remote.harness.runtime import Compacted, NotCompacted
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui.repl import Repl, ReplState


def test_start_model_language_and_tools_each_warm_the_prompt(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    state = ReplState(model="m", tools="read")
    lines = iter(["/lang en", "/tools none", "/thinking on", "/exit"])
    repl = Repl(
        None,
        state,
        session=store.create("m"),
        agent_factory=lambda s: None,
        input_fn=lambda _p: next(lines),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    warm = Mock()
    repl.runtime.warm = warm
    repl.run()
    # Start, /lang and /tools change what the next turn sends first; /thinking does not.
    assert warm.call_count == 3
    assert (state.language, state.tools) == ("en", "none")


@pytest.mark.parametrize("command", ["/compact", "/compact trim"])
@pytest.mark.parametrize("refused", [False, True])
def test_compact_warms_the_prompt_even_when_it_keeps_the_history(
    tmp_path: Path, command: str, refused: bool
) -> None:
    # A summary request takes the console's cached prompt, whatever comes of it.
    lines = iter([command, "/exit"])
    repl = Repl(
        None,
        ReplState(model="m", tools="read"),
        session=SessionStore(tmp_path).create("m"),
        agent_factory=lambda s: None,
        input_fn=lambda _p: next(lines),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    calls = Mock()
    repl.runtime.warm = calls.warm
    repl.runtime.compact = calls.compact
    calls.compact.side_effect = NotCompacted("no") if refused else None
    calls.compact.return_value = Compacted("a", "b", None)
    repl.run()
    assert [c[0] for c in calls.mock_calls] == ["warm", "compact", "warm"]

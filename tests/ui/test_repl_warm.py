# SPDX-License-Identifier: MIT
"""The REPL warms the prompt whenever the opening of the next turn changes."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import Mock

from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui.repl import Repl, ReplState


def test_start_model_language_and_tools_each_warm_the_prompt(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    state = ReplState(model="m", tools="read")
    lines = iter(["/lang en", "/tools none", "/thinking on", "/exit"])
    repl = Repl(
        None,  # type: ignore[arg-type]
        state,
        session=store.create("m"),
        agent_factory=lambda s: None,  # type: ignore[arg-type,return-value]
        input_fn=lambda _p: next(lines),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    warm = Mock()
    repl.runtime.warm = warm  # type: ignore[method-assign]
    repl.run()
    # Start, /lang and /tools change what the next turn sends first; /thinking does not.
    assert warm.call_count == 3
    assert (state.language, state.tools) == ("en", "none")

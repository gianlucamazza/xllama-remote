# SPDX-License-Identifier: MIT
"""A stable context cut keeps the prompt's prefix across requests."""

from __future__ import annotations

import json
from typing import Any

from xllama_remote.harness.context import ELIDED, LOW_WATER, FitState, estimate_tokens, fit


def _history(rounds: int, size: int = 1200) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "find the total"},
    ]
    for i in range(rounds):
        out.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": f"m{i}.py"}),
                        },
                    }
                ],
            }
        )
        out.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"#{i} " + "x" * size})
    return out


def _kept_prefix(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    k = 0
    while k < min(len(before), len(after)) and before[k] == after[k]:
        k += 1
    return k


def test_stable_cut_misses_the_cache_less_often_than_the_minimal_one() -> None:
    full = _history(16)

    def misses(state: FitState | None) -> int:
        previous, count = None, 0
        for step in range(1, 17):
            fitted = fit(full[: 2 + 2 * step], n_ctx=2048, reserve=64, state=state)
            # The minimal cut keeps 3 whole results and cannot drop the
            # current exchange, so it may stay over (best effort); stable fits.
            assert state is None or estimate_tokens(fitted) <= 2048 - 64
            # A miss: more than the newest result changed in what was sent before.
            if previous is not None and _kept_prefix(previous, fitted) < len(previous) - 1:
                count += 1
            previous = fitted
        return count

    minimal, stable = misses(None), misses(FitState())
    assert stable < minimal
    assert stable <= minimal // 2


def test_a_cut_goes_down_to_low_water_and_then_stays() -> None:
    state = FitState()
    full = _history(12)
    fitted = fit(full[:14], n_ctx=2048, reserve=64, state=state)
    assert state.elided > 0
    assert estimate_tokens(fitted) <= LOW_WATER * (2048 - 64) or state.elided == 5
    cut = state.elided
    # One more round fits in the room left: the cut does not move.
    fit(full[:16], n_ctx=2048, reserve=64, state=state)
    assert state.elided == cut
    # The newest result is never stubbed.
    latest = fit(full, n_ctx=2048, reserve=64, state=state)
    assert latest[-1]["content"].startswith("#11")


def test_groups_are_dropped_when_stubs_are_not_enough_and_the_turn_is_kept() -> None:
    state = FitState()
    history: list[dict[str, Any]] = [{"role": "system", "content": "rules"}]
    for i in range(30):
        history += [
            {"role": "user", "content": f"question {i} " + "y" * 300},
            {"role": "assistant", "content": f"answer {i} " + "z" * 300},
        ]
    history.append({"role": "user", "content": "the current question"})
    fitted = fit(history, n_ctx=2048, reserve=64, state=state)
    assert state.dropped > 0
    assert fitted[0]["content"] == "rules" and fitted[-1]["content"] == "the current question"
    # Turns are dropped only as far as needed (they cannot be read again).
    assert LOW_WATER * (2048 - 64) < estimate_tokens(fitted) <= 2048 - 64


def test_without_state_the_default_is_unchanged() -> None:
    full = _history(10)
    assert fit(full, n_ctx=2048, reserve=64) == fit(full, n_ctx=2048, reserve=64, state=None)
    tool = [m for m in fit(full, n_ctx=2048, reserve=64) if m.get("role") == "tool"]
    assert all(m["content"] != ELIDED for m in tool[-3:])


def test_breakdown_splits_the_history_by_part() -> None:
    from xllama_remote.harness.context import breakdown

    parts = breakdown(_history(2))
    assert set(parts) == {"system", "conversation", "tool calls", "tool outputs", "environment"}
    assert parts["tool outputs"] > parts["tool calls"] > 0
    assert parts["environment"] == 0
    assert breakdown([]) == dict.fromkeys(parts, 0)


def test_status_shows_the_breakdown() -> None:
    import io

    from tests.conftest import BASE_URL
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.ui.repl import Repl, ReplState

    state = ReplState(model="m")
    state.history = _history(2)
    out = io.StringIO()
    repl = Repl(
        XllamaClient(BASE_URL),
        state,
        out=out,
        err=io.StringIO(),
        session=None,
        agent_factory=lambda _: None,  # type: ignore[arg-type,return-value]
    )
    repl.process_line("/status")
    assert "History by part (estimate): system ~" in out.getvalue()
    assert "tool outputs ~" in out.getvalue()


def test_agents_cut_stably_by_default_and_the_runtime_keeps_it_across_turns() -> None:
    from pathlib import Path

    from tests.conftest import BASE_URL
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.harness.agent import Agent
    from xllama_remote.harness.permissions import Permissions
    from xllama_remote.harness.runtime import ConversationState, SessionRuntime

    client = XllamaClient(BASE_URL)

    def make(_state: ConversationState) -> Agent:
        return Agent(client, tools=[], permissions=Permissions(cwd=Path(".")))

    assert make(ConversationState(model="m")).fit_state is not None
    minimal = Agent(client, tools=[], permissions=Permissions(cwd=Path(".")), stable_fit=False)
    assert minimal.fit_state is None

    state = ConversationState(model="m")
    runtime = SessionRuntime(client, state, session=None, agent_factory=make, save=False)
    kept = state.fit_state
    kept.elided = 4
    runtime.clear()
    assert state.fit_state is not kept and state.fit_state == FitState()


def test_results_of_the_latest_calls_are_never_stubbed() -> None:
    history = _history(3)
    # Three results from one reply: the model has not read any of them yet.
    calls = history[2]
    calls["tool_calls"] = [
        {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        for i in range(3)
    ]
    one_reply = [*history[:3], *(dict(history[3], tool_call_id=f"c{i}") for i in range(3))]
    state = FitState()
    fitted = fit(one_reply, n_ctx=1200, reserve=64, state=state)
    assert state.elided == 0
    assert all(m["content"] != ELIDED for m in fitted if m.get("role") == "tool")


def _runtime() -> tuple[Any, Any]:
    from pathlib import Path

    from tests.conftest import BASE_URL
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.api.wire import ModelInfo
    from xllama_remote.harness.agent import Agent
    from xllama_remote.harness.permissions import Permissions
    from xllama_remote.harness.runtime import ConversationState, SessionRuntime

    client = XllamaClient(BASE_URL)
    state = ConversationState(model="a", tools="read")

    def make(_state: ConversationState) -> Agent:
        return Agent(client, tools=[], permissions=Permissions(cwd=Path(".")))

    runtime = SessionRuntime(client, state, session=None, agent_factory=make, save=False)
    runtime.list_models = lambda: [ModelInfo("a"), ModelInfo("b")]
    runtime.backend_kind = "openai"
    return runtime, state


def test_a_model_switch_starts_a_new_cut() -> None:
    runtime, state = _runtime()
    state.fit_state.elided = 5
    assert runtime.switch_model("b").ok
    assert state.fit_state == FitState()


def test_a_failed_turn_leaves_the_cut_as_it_was(monkeypatch: Any) -> None:
    import pytest

    from xllama_remote.harness.agent import Agent

    runtime, state = _runtime()
    state.fit_state.elided = 2

    def failing_run(self: Agent, *_a: Any, **_k: Any) -> Any:
        assert self.fit_state is state.fit_state
        self.fit_state.elided = 9  # the turn's requests grew the cut
        raise RuntimeError("backend went away")

    monkeypatch.setattr(Agent, "run", failing_run)
    with pytest.raises(RuntimeError):
        runtime.agent_turn("hi")
    assert state.fit_state.elided == 2


def test_the_warm_up_does_not_move_the_shared_cut(monkeypatch: Any) -> None:
    from xllama_remote.harness.agent import Agent

    runtime, state = _runtime()
    seen: list[Any] = []

    def warm(self: Agent, *_a: Any, **_k: Any) -> None:
        seen.append(self.fit_state)
        self.fit_state.elided = 7

    monkeypatch.setattr(Agent, "warm", warm)
    runtime._warm_once()
    assert seen and seen[0] is not state.fit_state and state.fit_state.elided == 0

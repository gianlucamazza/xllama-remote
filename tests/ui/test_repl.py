# SPDX-License-Identifier: MIT
from __future__ import annotations

import io
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NoReturn

import pytest
from rich.console import Console
from rich.segment import Segment
from tests.conftest import BASE_URL

from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import StreamTruncatedError
from xllama_remote.api.wire import StreamEvent
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui.render import ReplReply
from xllama_remote.ui.repl import Repl, ReplState


def no_agent(_state: ReplState) -> NoReturn:
    raise AssertionError("unexpected agent turn")


@pytest.mark.parametrize("error", [StreamTruncatedError("partial"), KeyboardInterrupt()])
def test_partial_reply_is_visible_and_only_completed_turn_is_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException
) -> None:
    closed: list[bool] = []
    sent: list[str] = []
    store = SessionStore(tmp_path / "sessions")
    session = store.create(model="m")
    session.append({"role": "user", "content": "existing session"})
    out, err = io.StringIO(), io.StringIO()

    def stream(messages: list[dict[str, Any]], **_options: Any) -> Iterator[StreamEvent]:
        sent.append(messages[-1]["content"])
        try:
            if len(sent) == 1:
                yield StreamEvent(reasoning="hidden")
                yield StreamEvent(text="partial")
                raise error
            yield StreamEvent(text="**complete**", finish_reason="stop")
        finally:
            closed.append(True)

    lines = iter(["/clear\n  code", "another", "/exit"])
    with XllamaClient(BASE_URL) as client:
        monkeypatch.setattr(client, "stream", stream)
        Repl(
            client,
            ReplState(model="m", tools="none"),
            session=session,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
            enhanced=True,
        ).run()

    assert closed == [True, True]
    assert sent == ["/clear\n  code", "another"]
    assert "partial" in out.getvalue() and "complete" in out.getvalue()
    assert "hidden" not in err.getvalue() and "hidden" not in out.getvalue()
    saved = [entry["content"] for entry in store.load(session.id).messages]
    assert saved[0] == "existing session"
    assert saved[-2:] == ["another", "**complete**"]
    assert "partial" not in saved


def test_visible_reasoning_ends_its_line_before_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    out, err = io.StringIO(), io.StringIO()
    lines = iter(["/thinking on", "why?", "/exit"])

    def stream(*_args: Any, **_options: Any) -> Iterator[StreamEvent]:
        yield StreamEvent(reasoning="first ")
        yield StreamEvent(reasoning="second")
        yield StreamEvent(text="answer", finish_reason="stop")

    with XllamaClient(BASE_URL) as client:
        monkeypatch.setattr(client, "stream", stream)
        Repl(
            client,
            ReplState(model="m", tools="none"),
            session=None,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
            enhanced=True,
        ).run()
    # the reply's reasoning ends its line, then the turn's footer (time, tokens)
    lines = err.getvalue().splitlines()
    assert lines[-2] == "first second" and re.fullmatch(r"  \d+\.\d s", lines[-1])
    assert out.getvalue() == "answer\n"


def test_rich_preview_is_short_and_the_final_uses_markdown() -> None:
    out = io.StringIO()
    console = Console(file=out, width=80, force_terminal=True, color_system=None)
    display = ReplReply(out, console)
    answer = "**Formatted** answer. " + "text " * 20 + "\n\nSecond paragraph."
    display.write(answer)

    assert display.live is not None and display.live.is_started
    rows = console.render_lines(display.live.renderable, pad=False)
    assert len(rows) == 1 and 0 < Segment.get_line_length(rows[0]) <= 16

    assert display.finish(complete=True) == answer
    assert not display.live.is_started
    assert "Formatted" in out.getvalue() and "**Formatted**" not in out.getvalue()


def test_repl_history_and_status_are_available_without_saving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = SessionStore(tmp_path)
    saved = store.create("old-model")
    saved.extend(
        [
            {"role": "system", "content": "internal system"},
            {"role": "user", "content": "<environment_context>internal workspace"},
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "<think>internal thought</think>old answer"},
            {"role": "user", "content": "pending question"},
            {"role": "tool", "content": "internal tool output"},
        ]
    )
    out, err = io.StringIO(), io.StringIO()
    lines = iter(["/history", "new question", "/status", "/clear", "/status", "/exit"])
    original = saved.path.read_bytes()

    def stream(*_args: Any, **_options: Any) -> Iterator[StreamEvent]:
        yield StreamEvent(text="new answer", model="resolved-model")
        yield StreamEvent(finish_reason="stop", usage={"prompt_tokens": 24, "cached_tokens": 0})

    with XllamaClient(BASE_URL) as client:
        monkeypatch.setattr(client, "stream", stream)
        Repl(
            client,
            ReplState(model="new-model", tools="none", language="it"),
            session=saved,
            save=False,
            resumed=True,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
        ).run()

    assert saved.id in err.getvalue() and "/history" in err.getvalue()
    shown = out.getvalue()
    assert shown.index("old question") < shown.index("old answer") < shown.index("pending question")
    assert "internal" not in shown and "no saved reply" in shown
    assert "in memory" in shown and "Italian" in shown
    assert "resolved-model" in shown and "cached 0" in shown and "reasoning —" in shown
    assert shown.count("No completed turn") == 1
    assert saved.path.read_bytes() == original


def test_save_failure_keeps_answer_visible_and_leaves_context_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from xllama_remote.api.errors import XlrError

    session = SessionStore(tmp_path).create()
    state = ReplState(model="m", tools="none")
    out, err = io.StringIO(), io.StringIO()
    lines = iter(["first", "second", "/exit"])

    def stream(messages: list[dict[str, Any]], **_options: Any) -> Iterator[StreamEvent]:
        assert all(m.get("content") != "first" for m in messages[:-1])
        yield StreamEvent(text=f"answer to {messages[-1]['content']}", finish_reason="stop")

    save = session.extend

    def save_one(messages: list[dict[str, Any]], *, model: str | None = None) -> None:
        if messages[-1]["content"] == "answer to first":
            raise XlrError("disk full")
        save(messages, model=model)

    monkeypatch.setattr(session, "extend", save_one)
    with XllamaClient(BASE_URL) as client:
        monkeypatch.setattr(client, "stream", stream)
        Repl(
            client,
            state,
            session=session,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
        ).run()

    assert "answer to first" in out.getvalue()
    assert "Turn not saved or added" in err.getvalue()
    assert state.history[-1]["content"] == "answer to second"
    assert all(m["content"] != "answer to first" for m in session.messages)


def test_stale_repl_can_read_history_but_does_not_start_new_inference(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    saved = store.create()
    saved.append({"role": "user", "content": "previous question"})
    saved.append({"role": "assistant", "content": "previous answer"})
    newer = store.load(saved.id)
    newer.append({"role": "user", "content": "updated from another run"})
    out, err = io.StringIO(), io.StringIO()
    lines = iter(["new task", "/history 0", "/history 1", "/exit"])
    with XllamaClient(BASE_URL) as client:
        Repl(
            client,
            ReplState(model="m"),
            session=saved,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
        ).run()
    assert "Exit and reopen" in err.getvalue() and "usage: /history" in err.getvalue()
    assert "previous answer" in out.getvalue()
    assert store.load(saved.id).messages == newer.messages


def test_resumed_compaction_summary_is_kept_out_of_title_and_history(tmp_path: Path) -> None:
    saved = SessionStore(tmp_path).create("m")
    saved.extend(
        [
            {
                "role": "user",
                "content": "Summary of the earlier conversation:\nprivate tool output\n\n"
                "another summary paragraph\n\noriginal prompt\n\nmore original text",
            },
            {"role": "assistant", "content": "saved answer"},
        ]
    )
    out, err = io.StringIO(), io.StringIO()
    lines = iter(["/history", "/exit"])
    with XllamaClient(BASE_URL) as client:
        Repl(
            client,
            ReplState(model="m", tools="none"),
            session=saved,
            resumed=True,
            input_fn=lambda _: next(lines),
            out=out,
            err=err,
            agent_factory=no_agent,
        ).run()
    assert "private tool output" not in (out.getvalue() + err.getvalue())
    assert "another summary paragraph" not in out.getvalue()
    assert "[compacted question]" in out.getvalue() and "saved answer" in out.getvalue()


def test_fullscreen_restores_visible_turns_and_only_clears_after_runtime_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock, call

    from xllama_remote.api.errors import XlrError

    saved = SessionStore(tmp_path).create("m")
    saved.extend(
        [
            {"role": "system", "content": "private instructions"},
            {"role": "user", "content": "<environment_context>workspace"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "proposal", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "tool output"},
            {"role": "assistant", "content": "<think>private thought</think>answer"},
        ]
    )
    with XllamaClient(BASE_URL) as client:
        repl = Repl(
            client,
            ReplState(model="m", tools="none"),
            session=saved,
            resumed=True,
            out=io.StringIO(),
            err=io.StringIO(),
            agent_factory=no_agent,
        )
        screen = Mock()
        repl.attach_screen(screen)
        repl.startup()
        assert screen.write_user.call_args_list == [call("question")]
        screen.write_answer.assert_called_once_with("answer", complete=True)
        assert "private" not in str(screen.mock_calls)

        with monkeypatch.context() as patch:
            patch.setattr(repl.runtime, "clear", Mock(side_effect=XlrError("session changed")))
            repl.process_line("/clear")
        screen.clear_transcript.assert_not_called()
        repl.process_line("/clear")
        screen.clear_transcript.assert_called_once()
        assert not repl.state.history

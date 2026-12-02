"""/model in the REPL: validation, every dependent field, the session header."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import Mock

from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness import models
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.ui.repl import Repl, ReplState

LISTED = [ModelInfo("lfm25-350m", active=True), ModelInfo("big"), ModelInfo("embed-bge-m3")]


def _profile(model_id: str | None) -> models.ModelProfile:
    overrides = {"big": {"n_ctx": 32768, "max_tools": 9, "reasoning": True, "temperature": 0.3}}
    raw = overrides.get(model_id or "", {"n_ctx": 4096, "tools": False})
    return models.resolve(model_id, backend="openai", overrides=raw, database={})


def _repl(tmp_path: Path, err: io.StringIO, *, lines: list[str], backend: str = "xllama") -> Repl:
    store = SessionStore(tmp_path)
    session = store.create("lfm25-350m")
    state = ReplState(model="lfm25-350m", tools="read")
    replies = iter(lines)
    repl = Repl(
        None,
        state,
        session=session,
        agent_factory=lambda s: None,
        input_fn=lambda _p: next(replies),
        out=io.StringIO(),
        err=err,
    )
    repl.profile_for = _profile
    repl.list_models = lambda: LISTED
    repl.backend_kind = backend
    repl.apply_profile(_profile("lfm25-350m"))
    return repl


def test_switch_updates_every_dependent_field_and_the_session(tmp_path: Path) -> None:
    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model big", "/exit"])
    repl.context_reported, repl.state.full_noted = 1234, True
    repl.run()
    st = repl.state
    assert (st.model, st.n_ctx, st.max_tools, st.reasoning, st.sampling.temperature) == (
        "big",
        32768,
        9,
        True,
        0.3,
    )
    assert st.max_tokens >= 512 and repl.context_reported is None and not st.full_noted
    assert SessionStore(tmp_path).latest().model == "big"
    assert "the console loads it now" in err.getvalue()


def test_a_bad_id_keeps_the_model_and_says_why(tmp_path: Path) -> None:
    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model embed-bge-m3", "/model nope", "/exit"])
    repl.run()
    assert repl.state.model == "lfm25-350m"
    text = err.getvalue()
    assert "not a chat model" in text and "nope is not on this console" in text
    assert text.count("(model unchanged)") == 2


def test_switching_to_a_model_without_tools_in_agent_mode_says_so(tmp_path: Path) -> None:
    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model big", "/model lfm25-350m", "/exit"])
    repl.run()
    assert "lfm25-350m is not known to support tool calls" in err.getvalue()


def test_bare_model_lists_or_picks(tmp_path: Path) -> None:
    out_err = io.StringIO()
    plain = _repl(tmp_path / "a", out_err, lines=["/model", "/exit"], backend="openai")
    out = io.StringIO()
    plain.out = out
    plain.run()
    assert "lfm25-350m  chat · loaded  LFM2.5 350M" in out.getvalue()
    assert "embed" not in out.getvalue()

    picked = _repl(tmp_path / "b", io.StringIO(), lines=["/model", "/exit"])
    seen: list[str] = []
    picked.pick_model = lambda rows: seen.extend(r.id for r in rows) or "big"
    picked.run()
    assert picked.state.model == "big" and seen[:2] == ["lfm25-350m", "big"]


def test_a_header_write_failure_leaves_everything_unchanged(tmp_path: Path) -> None:
    from xllama_remote.api.errors import XlrError

    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model big", "/exit"])
    assert repl.session is not None

    def broken(model: str) -> None:
        raise XlrError("Session changed on disk")

    repl.session.set_model = broken
    before = (repl.state.model, repl.state.n_ctx)
    repl.run()
    assert (repl.state.model, repl.state.n_ctx) == before and "(model unchanged)" in err.getvalue()


def test_no_load_note_for_the_model_already_resident(tmp_path: Path) -> None:
    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model big", "/model lfm25-350m", "/exit"])
    repl.run()
    assert err.getvalue().count("the console loads it now") == 1  # big, not the active one


def test_picker_only_switches_on_a_different_model(tmp_path: Path) -> None:
    repl = _repl(tmp_path, io.StringIO(), lines=["/model"] * 3 + ["/exit"])
    choices = iter([repl.state.model, None, "big"])
    repl.pick_model = lambda rows: next(choices)
    switch = Mock(wraps=repl.switch_model)
    repl.switch_model = switch
    repl.run()
    switch.assert_called_once_with("big")


def test_switching_to_a_model_the_backend_says_cannot_call_tools_says_replies_come_without(
    tmp_path: Path,
) -> None:
    """xllama reports per model whether it can call tools; its 'no' is a fact,
    and the turn runs without tools (make_agent), not a guess to override."""
    err = io.StringIO()
    repl = _repl(tmp_path, err, lines=["/model big", "/exit"])
    repl.profile_for = lambda m: models.resolve(
        m,
        backend="xllama",
        entry={"id": m, "capabilities": {"tools": False}},
        overrides={},
        database={},
    )
    repl.run()
    text = err.getvalue()
    assert "the backend reports that big cannot call tools: replies come without tools" in text
    assert "not known to support tool calls" not in text

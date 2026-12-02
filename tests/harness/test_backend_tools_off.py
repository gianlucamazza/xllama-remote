"""When the backend reports that a model cannot call tools (xllama per-model
``capabilities.tools``), a turn sends none and says so: a request with tools
could only fail ("tools require a GGUF chat template")."""

from __future__ import annotations

import io
from pathlib import Path

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.cli.agent import make_agent, no_tools_note
from xllama_remote.harness import model_choice, models
from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.ui import output
from xllama_remote.ui.fullscreen_session import chat_header
from xllama_remote.ui.repl import Repl, ReplState

ONNX = {"id": "smollm2-360m-dml-fp16-v2", "kind": "ort-genai", "capabilities": {"tools": False}}
GGUF = {"id": "lfm25-350m", "kind": "gguf", "capabilities": {"tools": True}}


def _profile(entry: dict[str, object], **overrides: object) -> models.ModelProfile:
    return models.resolve(
        str(entry["id"]), backend="xllama", entry=entry, overrides=overrides, database={}
    )


def _agent_tools(tmp_path: Path, model: str, prof: models.ModelProfile) -> list[str]:
    agent = make_agent(
        XllamaClient(BASE_URL),
        model=model,
        tools="read",
        cwd=tmp_path,
        mode="default",
        profile=prof,
    )
    return [t.name for t in agent.tools]


def test_a_model_the_backend_says_cannot_call_tools_gets_none(tmp_path: Path) -> None:
    err = io.StringIO()
    prof = _profile(ONNX)
    assert prof.tools is False and prof.sources["tools"] == "backend"
    with output.diagnostics_to(err):
        assert _agent_tools(tmp_path, "smollm2-360m-dml-fp16-v2", prof) == []
    assert no_tools_note("smollm2-360m-dml-fp16-v2") in err.getvalue()


def test_a_model_that_can_call_tools_keeps_them(tmp_path: Path) -> None:
    assert _agent_tools(tmp_path, "lfm25-350m", _profile(GGUF))


def test_an_explicit_override_still_wins_over_the_backend(tmp_path: Path) -> None:
    prof = _profile(ONNX, tools=True)
    assert prof.tools is True and prof.sources["tools"] == "override"
    assert _agent_tools(tmp_path, "smollm2-360m-dml-fp16-v2", prof)


def test_a_model_of_unknown_ability_keeps_its_tools(tmp_path: Path) -> None:
    """Only the backend's own 'no' turns tools off; a default 'no' only warns."""
    prof = models.resolve("x", backend="openai", overrides={"tools": False}, database={})
    assert prof.sources["tools"] == "override"
    unknown = models.resolve("x", backend="openai", overrides={}, database={})
    assert _agent_tools(tmp_path, "x", unknown)


def test_the_picker_says_no_tools() -> None:
    row = ModelChoice("m", None, False, True, True, tools=False)
    assert model_choice.row_abilities(row) == "no tools"
    assert model_choice.row_abilities(ModelChoice("m", None, False, True, True)) == ""
    yes = ModelChoice("m", None, False, True, True, tools=True, reasoning=True)
    assert model_choice.row_abilities(yes) == "tools · reasoning"


def _repl(model: str, prof: models.ModelProfile) -> Repl:
    state = ReplState(model=model, tools="all")
    repl = Repl(
        None,
        state,
        session=None,
        agent_factory=lambda s: None,
        input_fn=lambda _p: "/exit",
        out=io.StringIO(),
        err=io.StringIO(),
    )
    repl.backend_kind = "xllama"
    repl.apply_profile(prof)
    return repl


def test_the_header_says_tools_are_off_for_such_a_model() -> None:
    assert models.backend_refuses_tools(_profile(ONNX))
    assert not models.backend_refuses_tools(_profile(GGUF))
    assert not models.backend_refuses_tools(_profile(ONNX, tools=True))
    off = _repl("smollm2-360m-dml-fp16-v2", _profile(ONNX))
    assert off.state.model_calls_tools is False
    assert chat_header(off).profile == "tools: off for this model"
    on = _repl("lfm25-350m", _profile(GGUF))
    assert on.state.model_calls_tools is True and chat_header(on).profile == "tools: all"

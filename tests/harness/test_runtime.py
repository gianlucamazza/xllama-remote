# SPDX-License-Identifier: MIT
"""SessionRuntime: one conversation without a terminal (scripted console, temp store)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import ConfigError, XlrError
from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness import sandbox
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.cancel import CancelToken, TurnCancelled
from xllama_remote.harness.permissions import ApprovalRequest, Permissions
from xllama_remote.harness.runtime import ConversationState, NotCompacted, SessionRuntime
from xllama_remote.harness.sessions import SessionStore
from xllama_remote.harness.tools import get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"


def _call(name: str, args: dict[str, Any]) -> httpx.Response:
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _text(text: str) -> httpx.Response:
    usage = {"prompt_tokens": 100, "completion_tokens": 5}
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": usage,
        },
    )


def _sse(*pieces: str) -> httpx.Response:
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": p}, "finish_reason": None}]})
        for p in pieces
    ]
    end = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9}}
    lines += ["data: " + json.dumps(end), "data: [DONE]"]
    return httpx.Response(
        200,
        content=("\n\n".join(lines) + "\n\n").encode(),
        headers={"content-type": "text/event-stream"},
    )


def _runtime(
    tmp_path: Path,
    *,
    tools: str = "read",
    approve: Any = None,
    save: bool = True,
) -> tuple[SessionRuntime[ConversationState], SessionStore]:
    store = SessionStore(tmp_path / "sessions")
    session = store.create(model="m")
    client = XllamaClient(BASE_URL)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)

    def factory(s: ConversationState) -> Agent:
        return Agent(
            client,
            tools=get_tools(s.tools),
            permissions=Permissions(cwd=work, ask=None),
            model=s.model,
        )

    state = ConversationState(model="m", tools=tools, cwd=work)
    rt = SessionRuntime(
        client, state, session=session, agent_factory=factory, approve=approve, save=save
    )
    return rt, store


@respx.mock
def test_an_agent_turn_is_saved_and_counted(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=_text("hello"))
    rt, store = _runtime(tmp_path)
    shown: list[str] = []
    result = rt.agent_turn("hi", on_answer=shown.append)
    assert result.final == "hello" and shown == ["hello"]
    saved = store.load(rt.session.id if rt.session else "")
    assert [m["role"] for m in saved.messages if m["role"] != "system"][-1] == "assistant"
    assert saved.messages == rt.state.history
    assert rt.last_usage == ("m", result.usage)
    assert rt.context_tokens() == (105, True)


@respx.mock
def test_a_failed_turn_leaves_history_and_file_as_they_were(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(400, json={"error": {"message": "bad"}}))
    rt, store = _runtime(tmp_path)
    with pytest.raises(XlrError):
        rt.agent_turn("hi")
    assert rt.state.history == []
    assert store.load(rt.session.id if rt.session else "").messages == []


@respx.mock
@pytest.mark.parametrize("answer", [True, False])
def test_approval_decides_whether_a_write_runs(tmp_path: Path, answer: bool) -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[_call("write_file", {"path": "a.txt", "content": "x"}), _text("done")]
    )
    asked: list[ApprovalRequest] = []

    def approve(request: ApprovalRequest) -> bool:
        asked.append(request)
        return answer

    rt, _ = _runtime(tmp_path, tools="edit", approve=approve)
    rt.agent_turn("write a.txt")
    assert [r.tool for r in asked] == ["write_file"]
    assert (tmp_path / "work" / "a.txt").exists() is answer


@respx.mock
def test_without_an_approver_a_write_is_denied(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[_call("write_file", {"path": "a.txt", "content": "x"}), _text("ok")]
    )
    rt, _ = _runtime(tmp_path, tools="edit")
    result = rt.agent_turn("write a.txt")
    assert not (tmp_path / "work" / "a.txt").exists()
    tool = next(m for m in result.messages if m["role"] == "tool")
    assert "no interactive terminal" in tool["content"]


@respx.mock
def test_a_chat_turn_streams_and_saves_the_answer_without_reasoning(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=_sse("<think>hm</think>", "Ciao", " mondo"))
    rt, store = _runtime(tmp_path, tools="none")
    ends: list[bool] = []
    seen: list[str] = []
    reply = rt.chat_turn("ciao", on_event=lambda e: seen.append(e.text or ""), on_end=ends.append)
    assert reply.text == "Ciao mondo" and ends == [True]
    assert "".join(seen) == "<think>hm</think>Ciao mondo"
    saved = store.load(rt.session.id if rt.session else "")
    assert saved.messages[-1] == {"role": "assistant", "content": "Ciao mondo"}


@respx.mock
@pytest.mark.parametrize("placement", ["user", "system"])
def test_a_chat_turn_tells_no_folder_or_git_fact(tmp_path: Path, placement: str) -> None:
    """Without tools the folder is noise: lfm25-350m answered "what files are
    here?" with the path and read ``<git_repo>no</git_repo>`` as a file name."""
    route = respx.post(CHAT_URL).mock(return_value=_sse("Non posso vedere file."))
    rt, _ = _runtime(tmp_path, tools="none")
    rt.state.environment = "user" if placement == "user" else "system"
    rt.chat_turn("che file ci sono?")
    sent = json.loads(route.calls[0].request.content)["messages"]
    text = "\n".join(str(m["content"]) for m in sent)
    assert "<environment_context>" in text and "<current_date>" in text and "<os>" in text
    assert str(tmp_path) not in text and "<cwd>" not in text and "<git" not in text


@respx.mock
def test_a_failed_chat_stream_saves_nothing_and_still_ends_the_display(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(400, json={"error": {"message": "x"}}))
    rt, store = _runtime(tmp_path, tools="none")
    ends: list[bool] = []
    with pytest.raises(XlrError):
        rt.chat_turn("ciao", on_end=ends.append)
    assert ends == [False]
    assert store.load(rt.session.id if rt.session else "").messages == []


def test_a_rejected_model_changes_nothing(tmp_path: Path) -> None:
    rt, store = _runtime(tmp_path)
    rt.list_models = lambda: [ModelInfo(id="good", active=True)]
    rt.backend_kind = "xllama"
    rt.context_reported = 50
    done = rt.switch_model("nope")
    assert not done.ok and "model unchanged" in done.error
    assert rt.state.model == "m" and rt.context_reported == 50
    assert store.load(rt.session.id if rt.session else "").model == "m"


def test_a_switch_is_recorded_in_the_session(tmp_path: Path) -> None:
    rt, store = _runtime(tmp_path)
    rt.list_models = lambda: [ModelInfo(id="good", active=False)]
    rt.backend_kind = "xllama"
    done = rt.switch_model("good")
    assert done.ok and (done.model, done.previous) == ("good", "m")
    assert any("loads it now" in n for n in done.notes)
    assert store.load(rt.session.id if rt.session else "").model == "good"


def test_clear_empties_history_file_and_counts(tmp_path: Path) -> None:
    rt, store = _runtime(tmp_path)
    rt.state.history = [{"role": "user", "content": "x"}]
    rt.last_usage, rt.context_reported = ("m", {}), 10
    rt.clear()
    assert rt.state.history == [] and rt.last_usage is None and rt.context_reported is None
    assert store.load(rt.session.id if rt.session else "").messages == []


@respx.mock
def test_a_failed_summary_is_not_compacted(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(400, json={"error": {"message": "x"}}))
    rt, _ = _runtime(tmp_path)
    history = [{"role": "user", "content": f"q{i}"} for i in range(6)]
    rt.state.history = list(history)
    with pytest.raises(NotCompacted):
        rt.compact(trim=False)
    assert rt.state.history == history


def test_no_save_reads_the_session_but_never_writes_it(tmp_path: Path) -> None:
    rt, _store = _runtime(tmp_path, save=False)
    assert rt.session is None
    rt.clear()  # in memory only


def test_rewrite_keeps_header_fields_it_does_not_know(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create(model="m")
    lines = session.path.read_text().splitlines()
    header = json.loads(lines[0]) | {"cwd": "/work/project"}
    session.path.write_text(json.dumps(header) + "\n")
    loaded = store.load(session.id)
    loaded.rewrite([])  # what /clear or /compact does
    assert json.loads(loaded.path.read_text().splitlines()[0])["cwd"] == "/work/project"


@respx.mock
def test_a_cancelled_agent_turn_stops_before_acting_and_saves_nothing(tmp_path: Path) -> None:
    cancel = CancelToken()

    def propose(_request: httpx.Request) -> httpx.Response:
        cancel.cancel()  # the user cancels while the model is proposing a write
        return _call("write_file", {"path": "a.txt", "content": "x"})

    respx.post(CHAT_URL).mock(side_effect=propose)
    rt, store = _runtime(tmp_path, tools="edit", approve=lambda _r: True)
    with pytest.raises(TurnCancelled):
        rt.agent_turn("write a.txt", cancel=cancel)
    assert not (tmp_path / "work" / "a.txt").exists()
    assert rt.state.history == [] and store.load(rt.session.id if rt.session else "").messages == []


@respx.mock
def test_chat_cancelled_before_start_never_calls_the_console(tmp_path: Path) -> None:
    route = respx.post(CHAT_URL).mock(return_value=_sse("late"))
    rt, _ = _runtime(tmp_path, tools="none")
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(TurnCancelled):
        rt.chat_turn("never sent", cancel=cancel)
    assert not route.called
    assert rt.state.history == []


@respx.mock
def test_cancel_during_final_agent_display_leaves_session_unsaved(tmp_path: Path) -> None:
    respx.post(CHAT_URL).mock(return_value=_text("answer"))
    rt, store = _runtime(tmp_path)
    cancel = CancelToken()
    with pytest.raises(TurnCancelled):
        rt.agent_turn("hi", on_answer=lambda _answer: cancel.cancel(), cancel=cancel)
    assert rt.state.history == []
    assert store.load(rt.session.id if rt.session else "").messages == []


@respx.mock
def test_cancel_during_full_json_chat_reply_marks_display_incomplete(tmp_path: Path) -> None:
    cancel = CancelToken()
    ends: list[bool] = []

    def finish(_request: httpx.Request) -> httpx.Response:
        cancel.cancel()
        return _text("late")

    respx.post(CHAT_URL).mock(side_effect=finish)
    rt, _ = _runtime(tmp_path, tools="none")
    seen = []
    with pytest.raises(TurnCancelled):
        rt.chat_turn("hi", on_event=seen.append, on_end=ends.append, cancel=cancel)
    assert seen == [] and ends == [False]


@respx.mock
def test_the_chat_prompt_names_the_model_from_its_profile_and_follows_a_switch(
    tmp_path: Path,
) -> None:
    from xllama_remote.harness.models import resolve

    route = respx.post(CHAT_URL).mock(return_value=_sse("ok"))
    rt, _store = _runtime(tmp_path, tools="none")
    rt.chat_turn("ciao")  # no profile applied yet: the id stands in
    rt.apply_profile(resolve("m", backend="openai", overrides={"display": "Model M"}, database={}))
    rt.chat_turn("ancora")
    rt.list_models = lambda: [ModelInfo(id="m", active=True), ModelInfo(id="other", active=False)]
    assert rt.switch_model("other").ok  # no profile_for: no name for "other" either
    rt.chat_turn("e ora")
    systems = [json.loads(c.request.content)["messages"][0]["content"] for c in route.calls]
    assert "The model is m." in systems[0]
    assert "The model is Model M." in systems[1]
    assert "The model is other." in systems[2] and "Model M" not in systems[2]


def test_the_shell_confinement_follows_the_tools_and_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the daemon's ``shell`` state field and the REPL header show (#170)."""
    monkeypatch.setattr(sandbox, "probe", lambda: sandbox.Status(False, "no bwrap"))
    rt, _ = _runtime(tmp_path, tools="shell")
    assert rt.shell_confinement() is None  # the caller did not say (tests, scripts)
    rt.sandbox_mode = lambda: "auto"
    assert rt.shell_confinement() == sandbox.Confinement(False, "no bwrap")
    rt.state.tools = "auto"  # an alias of "all", which has run_shell
    assert rt.shell_confinement() == sandbox.Confinement(False, "no bwrap")
    rt.state.tools = "read"
    assert rt.shell_confinement() is None
    rt.state.tools = "shell"
    rt.state.model_calls_tools = False  # the backend says the model calls none
    assert rt.shell_confinement() is None
    rt.state.model_calls_tools = True

    def broken() -> sandbox.SandboxMode:
        raise ConfigError("[agent] sandbox must be one of auto, bwrap, off, not 'on'.")

    rt.sandbox_mode = broken  # the agent could not be built: no command runs
    shell = rt.shell_confinement()
    assert shell is not None and shell.refused and shell.reason is not None
    assert "[agent] sandbox" in shell.reason

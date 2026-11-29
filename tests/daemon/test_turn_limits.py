# SPDX-License-Identifier: MIT
"""#69: a turn's own limits over the daemon API, and how the agent applies them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from tests.conftest import BASE_URL  # noqa: E402
from tests.daemon.test_approvals import _propose  # noqa: E402
from tests.daemon.test_sessions import Console, _events, _reply, _setup, _wait_idle  # noqa: E402
from xllama_remote.api.client import XllamaClient  # noqa: E402
from xllama_remote.harness import models  # noqa: E402
from xllama_remote.harness.agent import Agent, TurnLimits  # noqa: E402
from xllama_remote.harness.permissions import Permissions  # noqa: E402
from xllama_remote.harness.tools import get_tools  # noqa: E402


def _tool_session(http: Any, tmp_path: Path) -> str:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("42\n")
    return str(http.post("/v1/sessions", json={"tools": "read", "cwd": str(work)}).json()["id"])


def test_limits_apply_to_their_turn_only(tmp_path: Path) -> None:
    console = Console(lambda _r: _propose("read_file", {"path": "notes.txt"}))
    http, service, _, _ = _setup(tmp_path, console)
    sid = _tool_session(http, tmp_path)
    body = {"content": "read", "max_steps": 2, "max_tokens": 100, "temperature": 0.3}
    assert http.post(f"/v1/sessions/{sid}/messages", json=body).status_code == 202
    end = _events(http, sid)[-1][1]
    assert end["stopped"] == "max_steps" and end["steps"] == 2
    assert [(r["max_tokens"], r["temperature"]) for r in console.requests] == [(100, 0.3)] * 2
    _wait_idle(service, sid)
    console.requests.clear()
    console.handler = lambda _r: _reply("ok")
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "again"})
    assert _events(http, sid)[-1][1]["stopped"] == "done"
    [request] = console.requests
    assert request["max_tokens"] != 100 and "temperature" not in request  # the session's own


@pytest.mark.parametrize(
    ("field", "value", "says"),
    [
        ("max_steps", 0, "max_steps must be 1–50"),
        ("max_steps", 51, "max_steps must be 1–50"),
        ("max_steps", "3", "max_steps must be an integer"),
        ("max_steps", True, "max_steps must be an integer"),
        ("max_tokens", 0, "max_tokens must be at least 1"),
        ("max_tokens", 1.5, "max_tokens must be an integer"),
        ("temperature", 2.5, "temperature must be a number 0–2"),
        ("temperature", "hot", "temperature must be a number 0–2"),
    ],
)
def test_a_bad_limit_is_refused(tmp_path: Path, field: str, value: object, says: str) -> None:
    console = Console()
    http, _, _, _ = _setup(tmp_path, console)
    sid = _tool_session(http, tmp_path)
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi", field: value})
    assert reply.status_code == 400 and says in reply.json()["error"]["message"]
    assert not console.requests


def test_limits_on_a_chat_session_are_refused(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = str(http.post("/v1/sessions", json={"tools": "none"}).json()["id"])
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi", "max_steps": 2})
    assert reply.status_code == 400 and "sessions with tools" in reply.json()["error"]["message"]


def test_the_agent_applies_a_temperature_as_an_override(tmp_path: Path) -> None:
    profile = models.resolve(
        "m", backend="openai", overrides={"reasoning": True, "n_ctx": 8192}, database={}
    )
    agent = Agent(
        XllamaClient(BASE_URL),
        tools=get_tools("read"),
        permissions=Permissions(cwd=tmp_path),
        model="m",
        profile=profile,
    )
    agent.limit(TurnLimits(max_steps=3, max_tokens=100, temperature=0.2))
    assert agent.max_steps == 3
    assert agent.max_tokens == models.reply_budget(100, profile)  # the reasoning floor
    assert agent.profile is not None and agent.profile.sampling.temperature == 0.2
    assert agent.profile.sources["temperature"] == "override"
    assert agent.sampling.temperature == 0.2


def test_no_limits_change_nothing(tmp_path: Path) -> None:
    agent = Agent(
        XllamaClient(BASE_URL), tools=[], permissions=Permissions(cwd=tmp_path), model="m"
    )
    before = (agent.max_steps, agent.max_tokens, agent.sampling)
    agent.limit(TurnLimits())
    assert (agent.max_steps, agent.max_tokens, agent.sampling) == before
    assert TurnLimits.parse({}) == TurnLimits() and TurnLimits().fields() == {}

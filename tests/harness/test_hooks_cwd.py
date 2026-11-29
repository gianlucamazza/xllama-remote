# SPDX-License-Identifier: MIT
"""#67: the agent runs hooks in its own working folder, in process."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import get_tools

CHAT_URL = f"{BASE_URL}/chat/completions"


def _reply(msg: dict[str, object], finish: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": finish}]})


@respx.mock
def test_both_hooks_run_in_the_agents_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # the process's folder; a regression writes here
    (work / "notes.txt").write_text("42\n")
    py = sys.executable
    record = "import os, sys; open(sys.argv[1], 'w').write(os.getcwd())"
    hooks = [
        HookSpec("pre_tool", f'{py} -c "{record}" pre'),
        HookSpec("post_tool", f'{py} -c "{record}" post'),
    ]
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "notes.txt"})},
    }
    replies = iter(
        [
            _reply({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"),
            _reply({"role": "assistant", "content": "It says 42."}, "stop"),
        ]
    )
    respx.post(CHAT_URL).mock(side_effect=lambda _r: next(replies))
    agent = Agent(
        XllamaClient(BASE_URL),
        tools=get_tools("read"),
        permissions=Permissions(cwd=work),
        model="m",
        hooks=hooks,
    )
    result = agent.run("read notes.txt")
    assert result.stopped == "done"
    resolved = str(work.resolve())
    assert (work / "pre").read_text() == resolved and (work / "post").read_text() == resolved
    assert not list(elsewhere.iterdir())

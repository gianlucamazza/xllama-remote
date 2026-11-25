# SPDX-License-Identifier: MIT
"""The tool-use eval runs every case through the real pipeline."""

from __future__ import annotations

import json

import httpx
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals


@respx.mock
def test_eval_scores_expected_first_tool() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        name = body["tools"][0]["function"]["name"]
        call = {"id": "c", "type": "function", "function": {"name": name, "arguments": "{}"}}
        msg = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]}
        )

    respx.post(f"{BASE_URL}/chat/completions").mock(side_effect=handler)
    cases = (
        evals.Case("ciao", None),
        evals.Case("quali file ci sono qui?", "list_dir"),
        evals.Case("which file mentions banana?", "grep"),
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    got = [(r.expect, r.got, r.ok) for r in report.results]
    assert got[0] == (None, None, True)
    assert got[1] == ("list_dir", "list_dir", True)
    assert got[2][0] == "grep" and report.as_dict()["total"] == 3

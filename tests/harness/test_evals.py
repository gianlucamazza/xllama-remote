# SPDX-License-Identifier: MIT
"""Eval suite: loading, scoring, saving and comparing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import evals


def test_suite_loads_with_all_categories() -> None:
    cases = evals.load_cases()
    assert len(cases) >= 50
    assert {c.category for c in cases} == {
        "single",
        "irrelevance",
        "multiturn",
        "missing_param",
        "environment",
    }
    assert {c.lang for c in cases} >= {"it", "en", "es", "fr", "de"}
    assert len({c.id for c in cases}) == len(cases)


def _call(name: str, args: dict[str, str]) -> httpx.Response:
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    msg = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _text(text: str) -> httpx.Response:
    msg = {"role": "assistant", "content": text}
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}]})


@respx.mock
def test_scoring_tool_args_and_text_instead_of_call(tmp_path: Path) -> None:
    cases = [
        evals.Case(
            "a", "single", "it", "leggi il file notes.txt", ("read_file",), {"path": "notes.txt"}
        ),
        evals.Case(
            "b", "single", "it", "leggi il file notes.txt", ("read_file",), {"path": "notes.txt"}
        ),
        evals.Case("c", "single", "en", "which file mentions banana?", ("grep",)),
        evals.Case("d", "missing_param", "en", "read the file", (None, "list_dir")),
    ]
    respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[
            _call("read_file", {"path": "./notes.txt"}),
            _call("read_file", {"path": "other.txt"}),
            _text("It is probably in notes.txt"),
            _call("list_dir", {}),
        ]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    by_id = {r.id: r for r in report.results}
    assert by_id["a"].ok and by_id["a"].args_ok
    assert not by_id["b"].ok and by_id["b"].args_ok is False
    assert by_id["c"].text_instead_of_call and not by_id["c"].ok
    assert by_id["d"].ok and not by_id["d"].text_instead_of_call
    summary = report.summary()
    assert summary["passed"] == 2 and summary["text_instead_of_call"] == "1/3"

    saved = evals.save(report, tmp_path)
    data = json.loads(saved.read_text())
    data2 = json.loads(saved.read_text())
    data2["results"][1]["args_ok"] = True
    diff = evals.compare(data2, data)
    assert diff["fixed"] == ["b"] and diff["broken"] == []


def test_compare_counts_content_failures() -> None:
    base = {
        "results": [
            {"id": "x", "tool_ok": True, "args_ok": None, "content_ok": True, "error": None}
        ]
    }
    now = {
        "results": [
            {"id": "x", "tool_ok": True, "args_ok": None, "content_ok": False, "error": None}
        ]
    }
    assert evals.compare(now, base) == {"passed": "1 → 0", "fixed": [], "broken": ["x"]}

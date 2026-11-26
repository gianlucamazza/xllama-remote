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
        "retrieval",
        "web",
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


def test_extra_tools_are_mcp_shaped_and_never_run(tmp_path: Path) -> None:
    from xllama_remote.harness.evals.extra_tools import EXTRA, STUB
    from xllama_remote.harness.permissions import Permissions
    from xllama_remote.harness.tools import ToolContext, get_tools

    names = [t.name for t in EXTRA]
    assert len(names) == len(set(names)) >= 10
    assert not set(names) & {t.name for t in get_tools("all")}
    ctx = ToolContext(tmp_path, Permissions(cwd=tmp_path))
    assert all(t.run({}, ctx) == STUB for t in EXTRA)
    for case in evals.load_cases():
        if case.category == "retrieval":
            assert case.extra_tools and set(case.expect) <= set(names), case.id


@respx.mock
def test_retrieval_recall_is_scored_apart_from_the_call() -> None:
    cases = [
        evals.Case(
            "r0",
            "retrieval",
            "en",
            "what's the weather in Rome?",
            ("get_forecast",),
            extra_tools=True,
        ),
        evals.Case(
            "r1",
            "retrieval",
            "en",
            "remember my name is Ada",
            ("create_entities",),
            extra_tools=True,
        ),
        evals.Case("i0", "irrelevance", "en", "hello", (None,)),
    ]
    respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[_call("get_forecast", {"location": "Rome"}), _text("ok"), _text("hi")]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    by_id = {r.id: r for r in report.results}
    assert by_id["r0"].ok and by_id["r0"].offered_ok
    assert len(by_id["r0"].offered) == 6 and by_id["r0"].offered[:2] == ["list_dir", "read_file"]
    assert by_id["r1"].offered_ok is not None and not by_id["r1"].ok
    assert by_id["i0"].offered_ok is None
    assert report.summary()["retrieval_recall"].endswith("/2")


@respx.mock
def test_extra_tools_variant_offers_them_on_every_agent_case() -> None:
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("hi"))
    case = evals.Case("i0", "irrelevance", "en", "hello", (None,))
    with XllamaClient(BASE_URL) as client:
        base = evals.run(client, "m", cases=[case])
        extra = evals.run(client, "m", cases=[case], variant="extra-tools")
    assert len(base.results[0].offered) == 4 and len(extra.results[0].offered) == 6
    sent = json.loads(route.calls[-1].request.content)
    assert len(sent["tools"]) == 6


@respx.mock
def test_web_cases_and_variant_offer_the_web_tools() -> None:
    cases = [c for c in evals.load_cases() if c.category == "web"]
    assert len(cases) >= 10 and all(c.web_tools for c in cases)
    assert {"web_search", "web_fetch", None} <= {e for c in cases for e in c.expect}
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("hi"))
    case = evals.Case("i0", "irrelevance", "en", "hello", (None,))
    with XllamaClient(BASE_URL) as client:
        web = evals.run(client, "m", cases=[case], variant="web")
    assert {"web_search", "web_fetch"} <= set(web.results[0].offered)
    sent = json.loads(route.calls[-1].request.content)
    assert len(sent["tools"]) == 6  # read (4) + web (2): exactly max_tools


def test_variant_help_names_every_variant() -> None:
    from xllama_remote.cli.model import VARIANT_HELP
    from xllama_remote.harness.evals import VARIANTS

    listed = {v.strip(" .") for v in VARIANT_HELP.split(":", 1)[1].split(",")}
    assert listed == set(VARIANTS)

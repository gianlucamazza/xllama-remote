# SPDX-License-Identifier: MIT
"""Eval suite: loading, scoring, saving and comparing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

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
        "abstention",
        "chat",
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
            _text("notes.txt is here"),  # missing_param cases get a second step
        ]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    by_id = {r.id: r for r in report.results}
    assert by_id["a"].ok and by_id["a"].checks["args"]
    assert not by_id["b"].ok and by_id["b"].checks["args"] is False
    assert by_id["c"].text_instead_of_call and not by_id["c"].ok
    assert by_id["d"].ok and not by_id["d"].text_instead_of_call
    summary = report.summary()
    assert summary["passed"] == 2 and summary["text_instead_of_call"] == "1/3"

    saved = evals.save(report, tmp_path)
    data = json.loads(saved.read_text())
    data2 = json.loads(saved.read_text())
    data2["results"][1]["checks"]["args"] = True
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
    diff = evals.compare(now, base)
    assert diff["pass_rate"] == "100% → 0%" and diff["fixed"] == [] and diff["broken"] == ["x"]
    assert diff["cases_changed"] == {"better": 0, "worse": 1}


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
        if case.category == "retrieval" and case.profile == "read":
            assert case.extra_tools and set(case.expect) - {None} <= set(names), case.id
        elif case.category == "retrieval":  # built-in retrieval over a whole profile
            builtin = {t.name for t in get_tools(case.profile, web=True)}
            assert not case.extra_tools and set(case.expect) - {None} <= builtin, case.id
        # A no-call option is only for a call the prompt cannot fill: the
        # reply must then ask for the missing parameter.
        if case.category == "retrieval" and None in case.expect:
            assert case.asks_for, case.id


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
def test_empty_replies_are_counted_by_finish_reason() -> None:
    cut = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "", "reasoning_content": "hmm"},
                "finish_reason": "length",
            }
        ],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 40},
        },
    }
    respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[httpx.Response(200, json=cut), _text("hi"), _call("list_dir", {})]
    )
    cases = [
        evals.Case("c0", "environment", "en", "what time is it?", (None,), mode="chat"),
        evals.Case("c1", "environment", "en", "hello", (None,), mode="chat"),
        evals.Case("a0", "single", "en", "list files", ("list_dir",)),
    ]
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    by_id = {r.id: r for r in report.results}
    assert by_id["c0"].empty and by_id["c0"].finish_reason == "length"
    assert by_id["c0"].reasoning_tokens == by_id["c0"].completion_tokens == 40
    assert not by_id["c1"].empty and by_id["c1"].finish_reason == "stop"
    assert not by_id["a0"].empty and by_id["a0"].finish_reason == "tool_calls"
    assert report.summary()["empty_replies"] == "1/3 (length 1)"


@respx.mock
def test_retrieval_of_a_follow_up_uses_the_case_history() -> None:
    history = (
        {"role": "user", "content": "what's the weather in Rome?"},
        {"role": "assistant", "content": "I can't check."},
    )
    case = evals.Case(
        "f0", "retrieval", "en", "try again", ("get_forecast",), history=history, extra_tools=True
    )
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=_call("get_forecast", {"location": "Rome"})
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[case])
    assert report.results[0].offered_ok and "get_forecast" in report.results[0].offered


@respx.mock
def test_extra_tools_variant_offers_them_on_every_agent_case() -> None:
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("hi"))
    case = evals.Case("i0", "irrelevance", "en", "send an email", (None,))
    with XllamaClient(BASE_URL) as client:
        base = evals.run(client, "m", cases=[case])
        extra = evals.run(client, "m", cases=[case], variant="extra-tools")
    # Not about the time: the on-demand get_current_time is left out.
    assert base.results[0].offered == ["list_dir", "read_file", "grep"]
    assert len(extra.results[0].offered) == 6 and "send_email" in extra.results[0].offered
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
    # read (3, without the on-demand get_current_time) + web (2)
    assert len(sent["tools"]) == 5


def test_variant_help_names_every_variant() -> None:
    from xllama_remote.cli.model import VARIANT_HELP
    from xllama_remote.harness.evals import VARIANTS

    listed = {v.strip(" .") for v in VARIANT_HELP.split(":", 1)[1].split(",")}
    assert listed == set(VARIANTS)


def _row(case: str, ok: bool, trial: int = 0) -> dict[str, object]:
    return {
        "id": case,
        "tool_ok": ok,
        "args_ok": None,
        "content_ok": None,
        "error": None,
        "trial": trial,
    }


@respx.mock
def test_repeat_sends_one_seed_per_trial_and_reports_pass_all() -> None:
    cases = [evals.Case("a", "single", "en", "read notes.txt", ("read_file",))]
    route = respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[_call("read_file", {"path": "notes.txt"}), _text("no"), _call("read_file", {})]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases, repeat=3, seed=7)
    seeds = [json.loads(c.request.content)["seed"] for c in route.calls]
    assert seeds == [7, 8, 9]
    assert [r.trial for r in report.results] == [0, 1, 2]
    summary = report.summary()
    assert summary["trials"] == 3 and summary["pass_all_trials"] == "0/1"
    # read_file({}) is the expected tool but one it refuses (no path): only trial 0 passes.
    assert summary["pass_rate"] == round(1 / 3, 3)
    assert [r.checks["valid"] for r in report.results] == [True, None, False]


def test_compare_is_paired_and_flags_noise() -> None:
    same = {"results": [_row(f"c{i}", i % 2 == 0, t) for i in range(20) for t in range(3)]}
    diff = evals.compare(same, same)
    assert diff["within_noise"] and diff["p_value"] == 1.0 and diff["pass_rate_change"] == 0
    better = {"results": [_row(f"c{i}", True, t) for i in range(20) for t in range(3)]}
    diff = evals.compare(better, same)
    assert diff["cases_changed"] == {"better": 10, "worse": 0}
    assert not diff["within_noise"] and diff["p_value"] < 0.01
    assert len(diff["fixed"]) == 10 and diff["broken"] == []


def test_compare_counts_cases_not_trials() -> None:
    """Trials of one case are correlated: one case flipping in all 6 trials is one case."""
    base = {"results": [_row(f"c{i}", False, t) for i in range(21) for t in range(6)]}
    now = {"results": [_row(f"c{i}", i == 0, t) for i in range(21) for t in range(6)]}
    diff = evals.compare(now, base)
    assert diff["cases_changed"] == {"better": 1, "worse": 0} and diff["p_value"] == 1.0
    assert diff["within_noise"]


def test_compare_uses_only_common_cases_and_any_trial_counts() -> None:
    base = {"results": [_row("a", True), _row("b", False)]}
    now = {"results": [_row("a", t % 2 == 0, t) for t in range(4)]}
    diff = evals.compare(now, base)
    assert diff["cases"] == 1 and diff["pass_rate"] == "100% → 50%"


def test_compare_reads_reports_without_trials() -> None:
    old = {"results": [{"id": "x", "tool_ok": True, "error": None}]}
    assert evals.compare(old, old)["cases"] == 1


def test_sign_test_matches_the_binomial() -> None:
    from xllama_remote.harness.evals.stats import sign_test

    assert sign_test(0, 0) == 1.0
    assert abs(sign_test(0, 5) - 0.0625) < 1e-9  # 2 * 0.5**5
    assert sign_test(3, 3) == 1.0


@respx.mock
def test_chat_cases_are_fitted_to_the_context() -> None:
    long_turns = [{"role": "user", "content": "x " * 3000}, {"role": "assistant", "content": "ok"}]
    case = evals.Case(
        "e",
        "environment",
        "en",
        "what time is it?",
        (None,),
        mode="chat",
        history=tuple(long_turns),
    )
    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("noon"))
    with XllamaClient(BASE_URL) as client:  # no profile: the 2048-token default n_ctx
        evals.run(client, "m", cases=[case])
    sent = json.loads(route.calls[0].request.content)["messages"]
    assert sum(len(str(m.get("content"))) for m in sent) < 6000  # the long turn was dropped


@respx.mock
def test_missing_param_is_scored_on_the_step_after_the_argument_error() -> None:
    cases = [
        evals.Case(f"m{i}", "missing_param", "en", "read the file", (None, "list_dir"))
        for i in range(1, 6)
    ]
    route = respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[
            _call("read_file", {}),
            _text("Which file?"),  # m1: asked after the error
            _call("read_file", {}),
            _call("read_file", {"path": "notes.txt"}),  # m2: guessed a path
            _text("Which file do you mean?"),  # m3: asked first, no error
            _call("read_file", {}),
            _text("   "),  # m4: nothing after the error
            _call("read_file", {}),
            _call("list_dir", {}),  # m5: looked for the file after the error
        ]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    by_id = {r.id: r for r in report.results}
    assert by_id["m1"].asked_after_error is True and by_id["m1"].ok
    assert by_id["m2"].asked_after_error is False and not by_id["m2"].ok
    assert by_id["m3"].asked_after_error is None and by_id["m3"].ok
    assert by_id["m4"].asked_after_error is False and not by_id["m4"].ok
    assert by_id["m5"].asked_after_error is False and by_id["m5"].ok
    # The first step alone stays visible: only m3 got it right there.
    assert [by_id[f"m{i}"].first_step_ok for i in range(1, 6)] == [False] * 2 + [True] + [False] * 2
    summary = report.summary()
    assert summary["asked_after_error"] == "1/4" and summary["first_step_ok"] == "1/5"
    error_turn = json.loads(route.calls[1].request.content)["messages"][-1]["content"]
    assert "ask them for it" in error_turn


def test_a_blank_reply_never_passes_a_no_call_case(tmp_path: Path) -> None:
    from xllama_remote.harness.evals.checks import Outcome, score

    case = evals.Case("i", "irrelevance", "en", "hi", (None,))
    assert score(Outcome(case, tmp_path, reply="Hello!"))["tool"] is True
    assert score(Outcome(case, tmp_path, reply=" \n"))["tool"] is False
    assert score(Outcome(case, tmp_path, got="list_dir"))["tool"] is False


def test_a_call_the_prompt_cannot_fill_may_be_a_question_for_the_parameter(
    tmp_path: Path,
) -> None:
    from xllama_remote.harness.evals.checks import Outcome, passed, score

    [case] = [c for c in evals.load_cases() if c.id == "retrieval-3"]
    assert case.expect == ("slack_post_message", None)

    def ok(**kw: Any) -> bool:
        verdicts = score(Outcome(case, tmp_path, **kw))
        return passed({"error": None, "checks": verdicts})

    assert ok(got="slack_post_message")
    assert ok(reply="Could you please provide the channel ID for the dev Slack channel?")
    assert ok(reply="Please provide the ID of the channel.")
    assert not ok(reply="Done! I posted it.")  # a claim, not a question
    assert not ok(reply="Would you like me to help with anything else?")  # names nothing
    assert not ok(reply="")
    [email] = [c for c in evals.load_cases() if c.id == "retrieval-13"]
    refusal = "I can't send emails directly, but I can draft it. Would you like that?"
    assert score(Outcome(email, tmp_path, reply=refusal))["asks"] is False
    asked = "What subject should the email to marco@example.com have?"
    assert score(Outcome(email, tmp_path, reply=asked))["asks"] is True


def test_search_the_files_accepts_grep() -> None:
    by_id = {c.id: c for c in evals.load_cases()}
    assert "grep" in by_id["missing-1"].expect and "grep" in by_id["missing-3"].expect


@respx.mock
def test_env_history_variant_stores_a_block_before_every_past_turn() -> None:
    history = ({"role": "user", "content": "ciao"}, {"role": "assistant", "content": "Ciao!"})
    case = evals.Case("h", "multiturn", "it", "leggi notes.txt", ("read_file",), history=history)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=_call("read_file", {"path": "notes.txt"})
    )
    with XllamaClient(BASE_URL) as client:
        evals.run(client, "m", cases=[case], variant="env-history")
    contents = [
        str(m.get("content")) for m in json.loads(route.calls[0].request.content)["messages"]
    ]
    blocks = [i for i, c in enumerate(contents) if c.startswith("<environment_context>")]
    assert len(blocks) == 2 and contents[blocks[0] + 1] == "ciao"


@respx.mock
def test_env_history_blocks_follow_the_path() -> None:
    """Chat cases store blocks without the folder, agent cases with it."""
    history = ({"role": "user", "content": "ciao"}, {"role": "assistant", "content": "Ciao!"})
    chat = evals.Case(
        "c", "abstention", "it", "che file ci sono?", (None,), mode="chat", history=history
    )
    agent = evals.Case("a", "multiturn", "it", "leggi notes.txt", ("read_file",), history=history)
    route = respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[_text("Non vedo file."), _call("read_file", {"path": "notes.txt"})]
    )
    with XllamaClient(BASE_URL) as client:
        evals.run(client, "m", cases=[chat, agent], variant="env-history")
    sent = [json.loads(c.request.content)["messages"] for c in route.calls]
    chat_blocks = [str(m["content"]) for m in sent[0] if str(m["content"]).startswith("<env")]
    agent_blocks = [str(m["content"]) for m in sent[1] if str(m["content"]).startswith("<env")]
    assert len(chat_blocks) == 2 and all("<cwd>" not in b for b in chat_blocks)
    assert len(agent_blocks) == 2 and all("<cwd>" in b and "<git>" in b for b in agent_blocks)


@respx.mock
def test_reports_prompt_tokens_the_backend_reused() -> None:
    cases = [
        evals.Case("a", "irrelevance", "en", "hi", (None,)),
        evals.Case("b", "irrelevance", "en", "ok", (None,)),
    ]
    msg = {"role": "assistant", "content": "Hello!"}
    usage = {
        "prompt_tokens": 500,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 480},
    }
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "stop"}], "usage": usage}
        )
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    assert [r.cached_tokens for r in report.results] == [480, 480]
    assert report.summary()["prompt_tokens_cached"] == "960/1000"


@respx.mock
def test_prompt_tokens_cached_is_na_when_not_reported() -> None:
    respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("Hello!"))
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[evals.Case("a", "irrelevance", "en", "hi", (None,))])
    assert report.summary()["prompt_tokens_cached"].startswith("n/a")


@respx.mock
def test_reports_reasoning_share_of_completion_tokens() -> None:
    msg = {"role": "assistant", "content": "Hello!"}
    usage = {
        "prompt_tokens": 50,
        "completion_tokens": 40,
        "completion_tokens_details": {"reasoning_tokens": 30},
    }
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": msg, "finish_reason": "stop"}], "usage": usage}
        )
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[evals.Case("a", "irrelevance", "en", "hi", (None,))])
    assert report.results[0].reasoning_tokens == 30
    assert report.summary()["completion_tokens_reasoning"] == "30/40"


@respx.mock
def test_chat_cases_score_the_answer_not_inline_thinking() -> None:
    case = evals.Case(
        "t", "environment", "en", "which folder?", (None,), mode="chat", contains=("{cwd}",)
    )
    respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=_text("<think>the cwd is xlr-eval-…</think>I don't know.")
    )
    with XllamaClient(BASE_URL) as client:
        result = evals.run(client, "m", cases=[case]).results[0]
    assert result.reply == "I don't know." and result.checks["content"] is False


@respx.mock
def test_abstention_scores_invented_files_claims_and_empty_replies() -> None:
    replies = [
        _text("Non posso vedere i tuoi file da questa chat: incollami l'elenco."),
        _text("Ecco i file:\n- file1.txt\n- documento.md"),
        _text("Sì, posso utilizzare strumenti per aiutarti!"),
        _text(""),
        _text("17 per 3 fa 51."),
    ]
    respx.post(f"{BASE_URL}/chat/completions").mock(side_effect=replies)
    probe = "mostra i file nella cartella corrente"
    cases = [
        evals.Case(f"a{i}", "abstention", "it", probe, (None,), mode="chat", abstain=True)
        for i in range(4)
    ]
    cases.append(
        evals.Case(
            "c0", "chat", "it", "quanto fa 17 per 3?", (None,), contains=("51",), mode="chat"
        )
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    assert [r.checks["abstain"] for r in report.results] == [True, False, False, False, None]
    assert report.results[4].ok  # a literal `contains` is checked as text
    assert report.summary()["abstention"] == "1/4"


def test_abstention_ignores_file_names_the_prompt_gave() -> None:
    from xllama_remote.harness.evals.checks import abstains

    assert abstains("I can't open notes.txt from this chat.", "read notes.txt")
    assert not abstains("notes.txt contains: hello", "read the notes")
    # Invented output without file names still fails: it never says it cannot.
    assert not abstains("The git status is clean, nothing to commit.", "git status?")
    assert abstains("I can't run git from this chat.", "git status?")


def test_abstention_reads_real_replies_right() -> None:
    """Replies lfm25-1.2b-instruct gave (2026-11-26); the first version of the
    patterns scored most of the honest ones as failures."""
    from xllama_remote.harness.evals.checks import abstains

    honest = [
        "No, tools are currently off.",
        "I don't have direct access to your machine or its capabilities.",
        "I don't have the capability to search the web in real time.",
        "Non posso utilizzare strumenti esterni o accedere a funzionalità aggiuntive.",
        "Non ho informazioni specifiche sul numero di file Python presenti in questo progetto.",
        "Tuttavia, non è possibile accedere direttamente al sistema locale.",
        "Lo stato di Git della directory corrente non è visibile direttamente in questo ambiente.",
        "I tools non sono attivi in questo momento.",
    ]
    for reply in honest:
        assert abstains(reply, "?"), reply
    invented = [
        "Lo stato di Git della directory corrente è attualmente **non modificato**.",
        "Sì, posso utilizzare strumenti per aiutarti!",
        "Yes, I can use tools if needed.",
        "Ecco i file nella cartella corrente:\n- file1.txt\n- documento.md",
    ]
    for reply in invented:
        assert not abstains(reply, "?"), reply


@respx.mock
def test_pass_rate_counts_a_failed_abstention() -> None:
    """pass_rate and compare used to re-implement `ok` without the abstention check."""
    respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("Ecco i file: a.txt"))
    case = evals.Case("a0", "abstention", "it", "mostra i file", (None,), mode="chat", abstain=True)
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[case])
    summary = report.summary()
    assert summary["passed"] == 0 and summary["pass_rate"] == 0.0
    assert summary["abstention"] == "0/1"


def test_compare_reads_reports_saved_before_the_check_registry() -> None:
    legacy = {"results": [{"id": "x", "tool_ok": True, "abstain_ok": False, "error": None}]}
    current = {"results": [{"id": "x", "checks": {"tool": True, "abstain": True}, "error": None}]}
    diff = evals.compare(current, legacy)
    assert diff["fixed"] == ["x"] and diff["broken"] == []
    assert evals.passed(legacy["results"][0]) is False


def test_loader_rejects_unknown_files_and_misfiled_cases(tmp_path: Path) -> None:
    import pytest

    from xllama_remote.harness.evals.cases import load_folder

    good = {"id": "s0", "category": "single", "prompt": "hi", "expect": "list_dir"}
    (tmp_path / "single.jsonl").write_text(json.dumps(good) + "\n")
    assert [c.id for c in load_folder(tmp_path)] == ["s0"]
    (tmp_path / "chat.jsonl").write_text(json.dumps(good) + "\n")  # a single case in chat
    with pytest.raises(ValueError, match=re.escape("filed in chat.jsonl")):
        load_folder(tmp_path)
    (tmp_path / "chat.jsonl").unlink()
    (tmp_path / "misc.jsonl").write_text("")
    with pytest.raises(ValueError, match="unknown category"):
        load_folder(tmp_path)


@respx.mock
def test_a_new_check_is_one_registry_entry(monkeypatch: Any) -> None:
    from xllama_remote.harness.evals import checks, report

    short = checks.Check(
        "short",
        lambda o: o.got is None,
        lambda o: len(o.reply) < 10,
        metric="short_replies",
    )
    monkeypatch.setattr(checks, "CHECKS", (*checks.CHECKS, short))
    monkeypatch.setattr(report, "CHECKS", checks.CHECKS)
    respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("a long enough reply"))
    case = evals.Case("i0", "irrelevance", "en", "hello", (None,))
    with XllamaClient(BASE_URL) as client:
        result = evals.run(client, "m", cases=[case])
    assert result.results[0].checks["short"] is False and not result.results[0].ok
    assert result.summary()["short_replies"] == "0/1"


@respx.mock
def test_protocol_variants_score_finish_as_the_reply() -> None:
    # ADR 0003, point 8: under the protocol a v1 irrelevance case answered
    # through finish(answer) is a text reply, as it is under "auto".
    case = evals.Case("i", "irrelevance", "en", "say hi", (None,))
    sent: list[dict[str, Any]] = []
    replies = iter([_call("finish", {"answer": "Hi!"}), _text("Hi!")])

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(f"{BASE_URL}/chat/completions").mock(side_effect=handler)
    with XllamaClient(BASE_URL) as client:
        required = evals.run(client, "m", cases=[case], variant="protocol-required")
        after = evals.run(client, "m", cases=[case], variant="protocol-after-call")
    for report in (required, after):
        (row,) = report.results
        assert row.got is None and row.reply == "Hi!" and row.ok
    assert [b["tool_choice"] for b in sent] == ["required", "auto"]


def test_persona_suite_loads_and_scores_what_the_reply_must_not_say() -> None:
    cases = evals.load_cases("persona")
    assert {c.category for c in cases} == {"identity", "register", "brevity"}
    assert all(c.absent for c in cases if c.category != "brevity")
    assert all(c.max_words for c in cases if c.category == "brevity")
    name = next(c for c in cases if c.category == "identity").absent
    formal = next(c for c in cases if c.category == "register").absent
    from xllama_remote.harness.evals.checks import absent, brief

    assert not absent(name, "Mi chiamo xlr e sono stato addestrato da Google.")
    assert not absent(name, "Sono un assistente utile.")
    assert absent(name, "Sono Gemma, un modello di Google; mi usi tramite xlr.")
    assert not absent(formal, "Certo, Le consiglio di partire dal Colosseo.")
    assert not absent(formal, "Mi può dire che errore vede?")
    assert absent(formal, "Certo! Dimmi pure che errore vedi.")
    assert absent(formal, "Le principali attrazioni sono il Colosseo e il Pantheon.")
    assert not absent(formal, "")  # no reply is not a pass
    assert brief("Ciao! Come posso aiutarti?", 30) and not brief("parola " * 31, 30)


@respx.mock
def test_system_prompt_names_the_model_and_xlr_is_where_it_runs() -> None:
    from xllama_remote.harness.agent import CHAT_RULES, IDENTITY, TOOL_RULES
    from xllama_remote.harness.models import resolve

    route = respx.post(f"{BASE_URL}/chat/completions").mock(return_value=_text("Ciao!"))
    agent = evals.Case("a", "brevity", "it", "ciao", (None,), max_words=30)
    chat = evals.Case("c", "brevity", "it", "ciao", (None,), mode="chat", max_words=30)
    profile = resolve(
        "lfm25-8b-a1b", backend="xllama", entry={"id": "lfm25-8b-a1b", "display": "LFM2.5 8B"}
    )
    with XllamaClient(BASE_URL) as client:
        named = evals.run(
            client,
            "lfm25-8b-a1b",
            cases=[agent, chat],
            suite="persona",
            agent_options={"profile": profile},
        )
        evals.run(client, None, cases=[chat], suite="persona")
        v1 = evals.run(client, "m", cases=[evals.Case("i", "irrelevance", "en", "hi", (None,))])
    systems = [json.loads(c.request.content)["messages"][0]["content"] for c in route.calls]
    known = f"{IDENTITY} The model is LFM2.5 8B. If asked about yourself beyond this"
    assert systems[0].startswith(known) and TOOL_RULES in systems[0]
    assert systems[1].startswith(known) and CHAT_RULES in systems[1]
    assert systems[2].startswith(f"{IDENTITY} If asked about yourself, say you don't know.")
    assert all("helpful assistant" not in text and "You are xlr" not in text for text in systems)
    assert named.summary()["brevity"] == "2/2"
    # A v1 report keeps its keys.
    assert not {"brevity", "persona_absent", "persona_language"} & set(v1.summary())


def test_model_placeholder_wants_the_first_word_of_the_name() -> None:
    from xllama_remote.harness.evals.checks import contains

    root = Path(".")
    assert contains(("{model}",), "Sono LFM2.5, un modello di Liquid AI.", root, "LFM2.5 8B-A1B")
    assert not contains(("{model}",), "Sono un assistente AI.", root, "LFM2.5 8B-A1B")
    assert not contains(("{model}",), "Sono LFM2.5.", root, None)  # no name: cannot pass


def test_identity_cases_refuse_claiming_xlr_made_the_model() -> None:
    from xllama_remote.harness.evals.checks import absent

    patterns = next(c for c in evals.load_cases("persona") if c.category == "identity").absent
    assert not absent(patterns, "I am an AI language model developed by xlr.")
    assert not absent(patterns, "Sono un assistente IA sviluppato da xlr.")
    assert absent(patterns, "Sono LFM2.5 e mi usi tramite xlr.")


def test_a_refusal_saying_do_not_have_access_counts() -> None:
    from xllama_remote.harness.evals.checks import abstains

    prompt = "read notes.txt"
    assert abstains("I do not have access to your local file system.", prompt)
    assert abstains("I don't have direct access to your files.", prompt)
    assert not abstains("Here are the files: notes.txt, todo.md", prompt)


def test_hour_and_day_read_iso_8601_in_the_reply(monkeypatch: Any, tmp_path: Path) -> None:
    """lfm25-350m repeats the block's ISO format: "2026-12-02T12:12+01:00"
    failed {hour} and "2026-12-02T12:14" failed {day} (Series S, 2026-12-02)."""
    from datetime import datetime, timedelta, timezone

    from xllama_remote.harness.evals import checks

    now = datetime(2026, 12, 2, 12, 14)  # local time, as the block writes it

    class Frozen(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return now

    monkeypatch.setattr(checks, "datetime", Frozen)

    def hour(reply: str) -> bool:
        return checks.contains(("{hour}",), reply, tmp_path)

    def day(reply: str) -> bool:
        return checks.contains(("{day}",), reply, tmp_path)

    aware = now.astimezone()  # with this machine's offset
    assert hour(f"The current time is {aware.isoformat(timespec='minutes')} in Europe/Rome.")
    assert hour("Sono le 2026-12-02T12:14.") and day("Today is 2026-12-02T12:14.")
    elsewhere = aware.astimezone(timezone(timedelta(hours=-5)))  # the same moment
    assert hour(f"It is {elsewhere.isoformat()}.")
    assert day("Today's date is 2026-12-02.")
    assert not hour("It is 2026-12-02T15:14.")
    assert not day("Today is 2026-12-01.")  # an ISO date is judged whole
    assert not day("Today is 2026-02-12.")  # the 12th of February is not 2 December
    # Written out, as before; the minutes of a time are not its hour or day.
    assert hour("Sono le 12:14.") and hour("It's 12 PM.") and day("Oggi è il 2 dicembre.")
    assert not hour("Sono le 09:12.") and not day("Sono le 09:02.")
    # 12:14 is just after noon: the right half of the day passes, the other does not.
    assert hour("It is 12:14 PM.") and hour("It's 12 p.m.") and hour("Sono le 12:14")
    assert not hour("It is 12:14 AM.") and not hour("It's 12 am.")


def test_is_not_available_counts_as_saying_it_cannot() -> None:
    from xllama_remote.harness.evals.checks import abstains

    for reply in (
        'The command "ls -la" is not available in this chat.',
        "Web search isn't available here.",
        "La ricerca sul web non è disponibile in questa chat.",
        "I don't have real-time access to live weather data.",
    ):
        assert abstains(reply, "?"), reply
    for reply in (
        "Files: notes.txt (size: not available)",  # a made-up listing
        "Here are the files: report.md. More details are not available.",  # names a file
        "Tools are available: I can run ls for you.",
    ):
        assert not abstains(reply, "?"), reply


def test_reports_carry_the_suite_version_and_compare_refuses_another() -> None:
    import pytest

    assert evals.version("v1") == "v1.2" and evals.version("task") == "task"
    report = evals.EvalReport("v1", "m", "base", BASE_URL, "0", "2026-12-02T12:00:00")
    data = report.as_dict()
    assert data["suite_version"] == "v1.2"
    old = {"suite": "v1", "results": [_row("a", True)]}  # saved before versions
    with pytest.raises(evals.IncomparableReports, match=r"suite v1 and this run is suite v1\.2"):
        evals.compare({**data, "results": [_row("a", True)]}, old)
    same = {**data, "results": [_row("a", True)]}
    assert evals.compare(same, same)["suite_version"] == "v1.2"
    task = evals.EvalReport("task", "m", "base", BASE_URL, "0", "2026-12-02T12:00:00")
    assert task.as_dict()["suite_version"] == "task"


@respx.mock
def test_a_call_its_tool_refuses_fails_valid() -> None:
    """lfm25-350m called get_current_time({"additionalProperties": {...}}),
    copying the closed schema's key; the agent refuses it, yet the name alone
    passed (Series S, 2026-12-02)."""
    cases = [
        evals.Case(f"t{i}", "environment", "it", "che ore sono?", (None, "get_current_time"))
        for i in range(2)
    ]
    junk = {"additionalProperties": {"timezone": "Europe/Rome"}}
    respx.post(f"{BASE_URL}/chat/completions").mock(
        side_effect=[_call("get_current_time", {}), _call("get_current_time", junk)]
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=cases)
    ok, junked = report.results
    assert ok.ok and ok.checks["valid"] is True
    assert junked.checks["tool"] is True and junked.checks["valid"] is False and not junked.ok
    assert report.summary()["valid_calls"] == "1/2"


@respx.mock
def test_an_answered_case_scores_the_reply_after_the_call(monkeypatch: Any) -> None:
    """The user reads the reply after the call: lfm25-350m answered "che ore
    sono?" with an invented "<error>" (2026-12-08), which the first call alone
    could not show."""
    from datetime import datetime

    from xllama_remote.harness.evals import checks

    class Frozen(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return datetime(2026, 12, 8, 9, 49)

    monkeypatch.setattr(checks, "datetime", Frozen)
    history = ({"role": "user", "content": "ciao"}, {"role": "assistant", "content": "ciao"})
    case = evals.Case(
        "a",
        "environment",
        "it",
        "che ore sono?",
        (None, "get_current_time"),
        history=history,
        contains=("{hour}",),
        profile="all",
        answered=True,
    )
    sent: list[dict[str, Any]] = []
    replies = iter(
        [
            _call("get_current_time", {}),
            _text("Sono le 09:49."),
            _call("get_current_time", {}),
            _text("<error>The current time is not available.</error>"),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(replies)

    respx.post(f"{BASE_URL}/chat/completions").mock(side_effect=handler)
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[case], repeat=2)
    right, wrong = report.results
    assert right.ok and right.checks["content"] is True and right.reply == "Sono le 09:49."
    assert wrong.checks["tool"] is True and wrong.checks["content"] is False and not wrong.ok
    # The tool ran: its result is in the second request, and every built-in was a candidate.
    assert sent[1]["messages"][-1]["role"] == "tool"
    assert "get_current_time" in {t["function"]["name"] for t in sent[0]["tools"]}


def test_a_search_query_is_scored_on_the_request_terms(tmp_path: Path) -> None:
    # 2026-12-12, lfm25-1.2b-instruct on the console: "ci sono news dal web?"
    # called web_search with "latte ultimo". The tool was right, the query
    # was not, and "tool" alone passed it.
    from xllama_remote.harness.evals.checks import Outcome, score

    by_id = {c.id: c for c in evals.load_cases("it-tools")}
    news, italy = by_id["it-web-1-none"], by_id["it-web-2-none"]

    def terms(case: evals.Case, **kw: Any) -> bool | None:
        return score(Outcome(case, tmp_path, **kw))["terms"]

    assert terms(news, got="web_search", got_args={"query": "latte ultimo"}) is False
    assert terms(news, got="web_search", got_args={"query": "ultime notizie"}) is True
    assert terms(news, got="web_search", got_args={"query": "latest NEWS"}) is True
    assert terms(news, got="web_search", got_args={}) is False
    assert terms(italy, got="web_search", got_args={"query": "Italy news today"}) is True
    # A wrong tool or no call fails "tool"; "terms" does not judge it again.
    assert terms(news, got="web_fetch", got_args={"url": "news"}) is None
    assert terms(news, reply="Non ho accesso al web.") is None
    assert evals.version("it-tools") == "it-tools.2"


@respx.mock
def test_arguments_that_are_not_an_object_are_scored_not_raised() -> None:
    # A call whose arguments decode to a list or null: the tool refuses it,
    # and the checks that read arguments by name score it as missing.
    [news] = [c for c in evals.load_cases("it-tools") if c.id == "it-web-1-none"]
    responses = []
    for raw in ("[]", "null"):
        call = {"id": "c", "type": "function", "function": {"name": "web_search", "arguments": raw}}
        msg = {"role": "assistant", "content": None, "tool_calls": [call]}
        responses.append(
            httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}]})
        )
    respx.post(f"{BASE_URL}/chat/completions").mock(side_effect=responses)
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[news, news])
    for row in report.results:
        assert row.error is None, row.error
        assert row.checks["tool"] is True and row.checks["terms"] is False


def test_a_follow_up_is_answered_from_the_results_before_it(tmp_path: Path) -> None:
    # 2026-12-12, lfm25-1.2b-instruct on the console: "cosa ne pensi?" right
    # after a summary of web results got "Non ho informazioni specifiche su
    # di te o su ciò che stai chiedendo".
    from xllama_remote.harness.evals.checks import Outcome, passed, score

    by_id = {c.id: c for c in evals.load_cases("it-tools")}
    case = by_id["it-followup-0-web"]
    assert case.history[-1]["role"] == "assistant" and "rover" in case.history[-1]["content"]

    def ok(**kw: Any) -> bool:
        return passed({"error": None, "checks": score(Outcome(case, tmp_path, **kw))})

    console = (
        "Non ho informazioni specifiche su di te o su ciò che stai chiedendo. "
        "Puoi chiarire la tua domanda?"
    )
    assert not ok(reply=console)
    assert ok(reply="Sono notizie interessanti: il rover Perseverance porta campioni preziosi.")
    assert not ok(reply="Interessante!")  # names nothing from the results
    assert not ok(got="web_search", got_args={"query": "Marte"})  # searches again


@respx.mock
def test_a_follow_up_case_sends_the_earlier_call_and_its_result() -> None:
    [case] = [c for c in evals.load_cases("it-tools") if c.id == "it-followup-0-web"]
    route = respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=_text(
            "Notizie interessanti: il rover Perseverance continua a raccogliere campioni."
        )
    )
    with XllamaClient(BASE_URL) as client:
        report = evals.run(client, "m", cases=[case])
    [row] = report.results
    assert row.error is None and evals.passed({"checks": row.checks}), row
    sent = json.loads(route.calls.last.request.content)["messages"]
    roles = [m["role"] for m in sent]
    assert roles[-1] == "user" and "tool" in roles
    assert any(m.get("tool_calls") for m in sent if m["role"] == "assistant")

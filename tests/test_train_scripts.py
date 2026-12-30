# SPDX-License-Identifier: MIT
"""scripts/train/: fine-tuning samples come from the harness's own requests,
and never from a phrasing an eval measures."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from xllama_remote.harness import evals, models
from xllama_remote.harness.evals import checks

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "scripts" / "train" / "cases"


def _load() -> ModuleType:
    name = "build_tool_sft"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "train" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _profile() -> models.ModelProfile:
    return models.resolve("lfm25-1.2b-instruct", backend="xllama", client=None, entry=None)


def _phrase(prompt: str) -> str:
    return prompt.strip().lower().rstrip("?!. ")


def test_every_training_case_has_a_target_its_case_expects() -> None:
    sft = _load()
    pairs = sft.load(CASES)
    assert len(pairs) == len({case.id for case, _ in pairs}) > 200
    # A phrasing repeats only behind another greeting.
    asked = {(c.prompt.lower(), str(c.history)) for c, _ in pairs}
    assert len(asked) == len(pairs)
    langs = {case.lang for case, _ in pairs}
    assert langs == {"it", "en"}
    assert any(t.text for _, t in pairs) and any(t.call for _, t in pairs)


def test_no_training_phrasing_is_measured_by_an_eval() -> None:
    # The fine-tune is judged on the evals: a prompt it trained on would
    # measure memory, not the behaviour. env-agent-4 ("che ore sono?" after
    # "ciao") is the case that started this work.
    trained = {_phrase(case.prompt) for case, _ in _load().load(CASES)}
    for suite in evals.SUITES:
        measured = {_phrase(c.prompt) for c in evals.load_cases(suite)}
        assert not trained & measured, f"{suite}: {sorted(trained & measured)}"
    assert "che ore sono" not in trained


def test_the_held_out_suite_is_registered() -> None:
    cases = evals.load_cases("it-tools")
    assert len(cases) == 90
    assert {c.lang for c in cases} == {"it"}
    # A greeting is a history of one exchange; a follow-up case carries a
    # whole earlier turn (it-followup-*).
    greetings = {c.history[0]["content"] for c in cases if len(c.history) == 2}
    trained = {c.history[0]["content"] for c, _ in _load().load(CASES) if len(c.history) == 2}
    assert greetings - trained == {"buon pomeriggio"}
    assert sum(c.id.startswith("it-followup-") for c in cases) == 2


def test_a_sample_is_the_harness_request_then_the_target() -> None:
    sft = _load()
    pairs = {case.id: (case, target) for case, target in sft.load(CASES)}
    chosen = [pairs["tr-time-0-ciao"], pairs["tr-chat-0-none"], pairs["tr-read-0-none"]]
    samples = sft.build(chosen, "lfm25-1.2b-instruct", _profile())
    time_sample, _answer, chat_sample, read_sample = samples

    messages = time_sample["messages"]
    assert messages[0]["role"] == "system"
    assert [m["content"] for m in messages if m["role"] == "user"][-1] == "che ora è?"
    assert {"role": "assistant", "content": "ciao"} in messages
    # The environment block the profile places in a user message is there.
    assert any("<environment_context>" in str(m["content"]) for m in messages)
    last = messages[-1]
    assert last["role"] == "assistant" and last["content"] is None
    assert last["tool_calls"][0]["function"] == {"name": "get_current_time", "arguments": "{}"}
    offered = {s["function"]["name"] for s in time_sample["tools"]}
    assert "get_current_time" in offered

    assert chat_sample["messages"][-1] == {
        "role": "assistant",
        "content": "Bene, grazie! E tu come stai?",
    }
    call = read_sample["messages"][-1]["tool_calls"][0]["function"]
    assert call == {"name": "read_file", "arguments": '{"path": "notes.txt"}'}
    for s in (time_sample, chat_sample, read_sample):
        assert s["messages"][-2]["role"] == "user"


def test_an_answered_case_also_teaches_the_reply_after_the_result() -> None:
    # env-agent-4 and -6 called get_current_time and then missed the hour or
    # the day in the reply (first LoRA, 2026-12-09): the reply is a sample too.
    sft = _load()
    pairs = {case.id: (case, target) for case, target in sft.load(CASES)}
    call, answer = sft.build([pairs["tr-date-1-none"]], "lfm25-1.2b-instruct", _profile())
    assert answer["id"] == "tr-date-1-none#answer"
    # The request after the result is the call's sample, then the result.
    assert answer["messages"][:-2] == call["messages"]
    result = answer["messages"][-2]
    assert result["role"] == "tool"
    moment = sft.moment_for("tr-date-1-none").astimezone()
    assert result["content"].startswith(moment.isoformat(timespec="seconds"))
    day = f"{moment.day} {sft.MONTHS_IT[moment.month - 1]}"
    assert answer["messages"][-1] == {
        "role": "assistant",
        "content": f"Siamo a {sft.WEEKDAYS_IT[moment.weekday()]} {day}.",
    }
    # The environment block reads the same clock as the tool, as live.
    block = next(str(m["content"]) for m in call["messages"] if "<current_date>" in str(m))
    assert f"<current_date>{moment:%Y-%m-%dT%H:%M}" in block


def test_each_case_gets_its_own_time() -> None:
    sft = _load()
    moments = {sft.moment_for(c.id) for c, t in sft.load(CASES) if t.answer}
    assert len(moments) > 100
    assert len({m.hour for m in moments}) == 24


def test_answers_fill_the_facts_of_the_result() -> None:
    sft = _load()
    result = "2026-12-09T04:05:00+01:00 Europe/Rome (Wednesday)"
    template = "{time} {time_en} {weekday} {weekday_en} {day} {month} {month_en} {year}"
    assert sft.answer_text(template, result) == (
        "04:05 4:05 AM mercoledì Wednesday 9 dicembre December 2026"
    )
    with pytest.raises(ValueError, match="no time"):
        sft.answer_text("{time}", "exit 0")


def test_with_no_tools_the_samples_say_so() -> None:
    # The first LoRA had no case without tools and then invented a file list
    # in plain chat (abstention 196/210 -> 109/210).
    sft = _load()
    pairs = [(c, t) for c, t in sft.load(CASES) if c.category == "abstention"]
    assert {c.lang for c, _ in pairs} == {"it", "en"} and len(pairs) >= 40
    for case, target in pairs:
        assert case.mode == "chat" and target.text
        assert checks.abstains(target.text, case.prompt), case.id
    samples = sft.build(pairs[:2], "lfm25-1.2b-instruct", _profile())
    assert all(s["tools"] == [] for s in samples)


def test_a_call_retrieval_did_not_offer_is_refused() -> None:
    sft = _load()
    case = next(c for c, _ in sft.load(CASES) if c.id == "tr-time-0-none")
    request = ([{"role": "user", "content": "che ora è?"}], [])
    with pytest.raises(ValueError, match="not among the offered tools"):
        sft.sample(case, sft.Target(call="get_current_time", args={}), request)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"call": "x", "text": "y"},
        {"call": ""},
        {"call": "x", "args": []},
        {"text": " "},
        {"text": "y", "answer": "z"},
        {"call": "x", "answer": " "},
    ],
)
def test_a_malformed_target_is_refused(raw: object) -> None:
    with pytest.raises(ValueError):
        _load().Target.from_dict("c", raw)


def test_every_training_case_builds_with_its_tool_offered() -> None:
    # Retrieval decides what the model sees: a case whose gold tool it leaves
    # out ("che mese è?" offered only list_dir and read_file) is refused.
    sft = _load()
    pairs = sft.load(CASES)
    samples = sft.build(pairs, "lfm25-1.2b-instruct", _profile())
    assert len(samples) == len(pairs) + sum(1 for _, t in pairs if t.answer)

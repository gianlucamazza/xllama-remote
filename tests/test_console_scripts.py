# SPDX-License-Identifier: MIT
"""The console measurement scripts (scripts/console/) parse and score offline."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "console"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_card_specs_are_parsed_and_checked() -> None:
    card = _load("card_sampling_eval")
    assert card.parse_card("m:temperature=0.2,top_k=80,repetition_penalty=1.05") == (
        "m",
        {"temperature": 0.2, "top_k": 80, "repetition_penalty": 1.05},
    )
    for bad in ("m", "m:", "m:top_k=1.5", "m:seed=1", ":top_k=1"):
        with pytest.raises(argparse.ArgumentTypeError):
            card.parse_card(bad)
    args = card.parser().parse_args(["--out", "/tmp/x", "--card", "m:top_k=40", "--trials", "2"])
    assert args.card == [("m", {"top_k": 40})] and args.trials == 2 and args.base_url is None


def test_probe_rows_score_malformed_calls_alike() -> None:
    probes = _load("lfm2_parser_probes")
    assert probes.parse_model("m:single,web:2") == ("m", {"single", "web"}, 2)
    with pytest.raises(argparse.ArgumentTypeError):
        probes.parse_model("m:single")

    def call(arguments: str) -> dict[str, object]:
        return {"tool_calls": [{"function": {"name": "write_file", "arguments": arguments}}]}

    good = probes.probe_row("newline", 0, 200, call('{"path":"a","content":"x\\ny"}'))
    assert good["args_ok"] and good["newline_in_content"]
    # Valid JSON that is a string, not an object: malformed (seen on device before #625).
    string = probes.probe_row("newline", 6, 200, call('"{\\"content\\": \\"x\\"}"'))
    assert string["args_ok"] is False and not string["newline_in_content"]
    broken = probes.probe_row("newline", 1, 200, call("{not json"))
    assert broken["args_ok"] is False
    text = probes.probe_row("newline", 2, 200, {"content": "<|tool_call_start|>[write_file("})
    assert text["call"] is None and text["raw_marker_in_text"]


def test_card_arm_is_sent_on_a_console_that_applies_model_values() -> None:
    """replace() changed the values but not their source, so on a v1.11
    console the card arm sent nothing and equalled the base arm."""
    from xllama_remote.api.client import XllamaClient
    from xllama_remote.api.sampling import Sampling
    from xllama_remote.harness import models

    card = _load("card_sampling_eval")
    entry = {
        "id": "m",
        "sampling": {
            "temperature": 0.1,
            "top_p": 0.9,
            "top_k": 40,
            "repetition_penalty": 1.1,
            "source": dict.fromkeys(
                ("temperature", "top_p", "top_k", "repetition_penalty"), "default"
            ),
        },
    }
    info = {"capabilities": {"model_sampling": True}}
    with XllamaClient("http://x.invalid/v1", negotiate_sampling=True, server_info=info) as client:
        base = models.resolve("m", backend="xllama", client=client, entry=entry, overrides={})
    arms = card.arms(base, {"temperature": 0.2, "top_k": 80, "repetition_penalty": 1.05})
    assert arms["base"].sampling == Sampling()
    assert arms["card"].sampling == Sampling(temperature=0.2, top_k=80, repetition_penalty=1.05)

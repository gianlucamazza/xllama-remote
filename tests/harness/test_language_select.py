# SPDX-License-Identifier: MIT
"""Language detection and per-request tool selection."""

from __future__ import annotations

import pytest

from xllama_remote.harness.agent import chat_system
from xllama_remote.harness.language import detect, instruction
from xllama_remote.harness.tool_select import select
from xllama_remote.harness.tools import get_tools


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("ciao", "Italian"),
        ("come mai rispondi in inglese?", "Italian"),
        ("quali file ci sono nella cartella?", "Italian"),
        ("what files are in this folder?", "English"),
        ("hola, ¿qué archivos hay aquí?", "Spanish"),
        ("42", None),
    ],
)
def test_detect(text: str, lang: str | None) -> None:
    assert detect(text) == lang


def test_instruction_goes_last_in_chat_system() -> None:
    msg = chat_system("Italian")["content"]
    assert msg.endswith("Reply in Italian.")
    assert instruction(None) == ""


def _names(tools: list[object]) -> list[str]:
    return [t.name for t in tools]  # type: ignore[attr-defined]


def test_select_no_intent_means_no_tools() -> None:
    assert select(get_tools("all"), "ciao, come stai?") == []
    assert select(get_tools("read"), "explain recursion in two sentences") == []


def test_select_file_intent_and_cap() -> None:
    picked = _names(select(get_tools("read"), "quali file ci sono nella cartella?"))
    assert "list_dir" in picked and "read_file" in picked
    picked = _names(select(get_tools("all"), "trova dove viene menzionato TODO ed esegui i test"))
    assert len(picked) <= 3 and "grep" in picked and "run_shell" in picked


def test_select_never_exceeds_the_profile_and_keeps_follow_ups() -> None:
    picked = _names(select(get_tools("read"), "esegui git status"))
    assert "run_shell" not in picked
    assert _names(select(get_tools("read"), "e il secondo?", keep_if_recent=True)) == [
        "list_dir",
        "read_file",
        "grep",
    ]

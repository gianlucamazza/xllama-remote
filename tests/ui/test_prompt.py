# SPDX-License-Identifier: MIT
import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import PipeInput, create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.ui.prompt import prompt_session


def test_paste_and_explicit_multiline_are_one_submission() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        prompt = prompt_session()
        inp.send_text("\x1b[200~/clear\n  indented\x1b[201~\x1b\rnext\r")
        assert prompt.prompt("xlr> ") == "/clear\n  indented\nnext"


def _typed(prompt: PromptSession[str], inp: PipeInput, keys: str) -> str:
    """``keys`` typed once the prompt is on screen, as a person types them: the
    history is loaded when the prompt is first drawn, and a search typed
    before that finds nothing (Windows reads input that is already waiting
    before it draws)."""

    def type_keys(_app: object) -> None:
        prompt.app.after_render -= type_keys
        inp.send_text(keys)

    prompt.app.after_render += type_keys
    return prompt.prompt()


def test_search_and_interrupt_use_the_editor_buffer() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        prompt = prompt_session()
        assert _typed(prompt, inp, "first needle\r") == "first needle"
        assert _typed(prompt, inp, "discard\x03second\r") == "second"
        assert _typed(prompt, inp, "\x12needle\r\r") == "first needle"


def test_slash_completion_reads_current_cached_values() -> None:
    cached = ["org/first"]
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        prompt = prompt_session(models=lambda: cached)  # no terminal needed, on any OS
    completer = prompt.completer
    assert completer is not None

    def suggestions(text: str) -> list[str]:
        return [
            item.text
            for item in completer.get_completions(
                Document(text), CompleteEvent(completion_requested=True)
            )
        ]

    assert suggestions("/he") == ["/help"]
    assert suggestions("/model org/") == ["org/first"]
    cached.append("org/second")
    assert suggestions("/model org/s") == ["org/second"]
    assert suggestions("/tools sh") == ["shell"]
    assert suggestions("/lang i") == ["it"]
    assert suggestions("/thinking ") == ["on", "off"]
    assert suggestions("/compact t") == ["trim"]
    assert suggestions("/clear\n/model ") == []


def test_tab_applies_a_single_match_before_enter() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        prompt = prompt_session()
        inp.send_text("/think\t\r")
        assert prompt.prompt() == "/thinking"


def test_ctrl_d_exits_from_empty_editor() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        prompt = prompt_session()
        inp.send_bytes(b"\x04")
        with pytest.raises(EOFError):
            prompt.prompt()

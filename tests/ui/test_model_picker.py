# SPDX-License-Identifier: MIT
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.harness.model_choice import ModelChoice
from xllama_remote.harness.models import resolve
from xllama_remote.ui.model_picker import pick_model


class SmallTerminal(DummyOutput):
    def get_size(self) -> Size:
        return Size(rows=9, columns=80)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("\r", "model-5"),
        ("\x1b", None),
        ("\x1b[B" * 19 + "\r", "model-24"),
        ("special\r", "model-24"),
        ("zzz\r\x7f\x7f\x7f\r", "model-5"),
        ("model-25\r\x03", None),
    ],
)
def test_model_picker_keys(keys: str, expected: str | None) -> None:
    rows = [
        ModelChoice(f"model-{i}", "special" if i == 24 else None, i == 0, True, i != 25)
        for i in range(26)
    ]
    with create_pipe_input() as inp, create_app_session(input=inp, output=SmallTerminal()):
        inp.send_text(keys)
        chosen = pick_model(
            rows,
            current="model-5",
            profile_for=lambda name: resolve(name, backend="openai", database={}),
            color=False,
        )
    assert chosen == expected

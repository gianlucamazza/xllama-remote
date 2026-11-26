# SPDX-License-Identifier: MIT
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.harness.sessions import SessionInfo
from xllama_remote.ui.session_picker import pick_session

ITEMS = [
    SessionInfo("first", "m", "Tréno nuovo", 0, 5, 2),
    SessionInfo("second", "m", "Tréno vecchio", 0, 4, 2),
    SessionInfo("third", None, "a different conversation", 0, 3, 2),
]


def test_picker_filters_titles_and_selects_with_arrows() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("TRÉNO\x1b[B\r")
        assert pick_session(ITEMS) == "second"


def test_picker_filters_by_id_and_can_cancel_empty_search() -> None:
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        inp.send_text("third\r")
        assert pick_session(ITEMS) == "third"
        inp.send_text("no match\r\x03")
        assert pick_session(ITEMS) is None

# SPDX-License-Identifier: MIT
from __future__ import annotations

import time

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.formatted_text import fragment_list_width, to_plain_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from xllama_remote.ui.fullscreen import ChatHeader, FullscreenChat


def test_header_prioritizes_model_and_profile_across_widths() -> None:
    header = ChatHeader("試験モデル" * 3, "my-lab-backend", "tools: read")
    for width in range(1, 140):
        assert fragment_list_width(header.render(width)) <= width

    narrow = to_plain_text(header.render(36))
    assert "試験モデル" in narrow and "tools: read" in narrow
    wide = to_plain_text(header.render(110))
    assert wide.strip() == header.model + " · my-lab-backend · tools: read"


def test_header_keeps_context_and_storage_notices_visible_after_resize() -> None:
    notices = ("ctx ~85%", "not saved")
    header = ChatHeader("lfm25-8b-a1b", "xbox", "chat only", notices)
    wide = to_plain_text(header.render(80)).strip()
    assert wide == "lfm25-8b-a1b · xbox · chat only · ctx ~85% · not saved"
    assert to_plain_text(header.render(36)).splitlines() == [
        " lfm25-8b-a1b · xbox · chat only",
        " ctx ~85% · not saved",
    ]


@pytest.mark.parametrize("columns,rows", [(32, 6), (108, 25)])
def test_busy_editor_keeps_activity_elapsed_time_and_draft_visible(
    columns: int, rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Terminal(DummyOutput):
        def get_size(self) -> Size:
            return Size(rows=rows, columns=columns)

    monkeypatch.setenv("NO_COLOR", "1")
    with create_pipe_input() as inp, create_app_session(input=inp, output=Terminal()):
        chat = FullscreenChat(lambda: ChatHeader("my-model", "xbox", "tools: read"), tuple)
        chat._draft.text = "next question"
        assert "/help" in to_plain_text(chat._status(columns))
        chat._transcript.top = 0
        assert "End latest" in to_plain_text(chat._status(columns))
        chat._busy = True
        chat._started = time.monotonic() - 12
        chat.phase("Waiting for " + "a-long-model-identifier-" * 2)
        chat.write("Earlier answer\n")
        rendered = []

        def snapshot(_app: object) -> None:
            screen = chat._app.renderer.last_rendered_screen
            if rendered or screen is None:
                return
            rendered.extend(
                "".join(screen.data_buffer[y][x].char for x in range(columns)).rstrip()
                for y in range(rows)
            )
            chat.stop()

        chat._app.after_render += snapshot
        chat.run(lambda _: None, lambda: None)

    assert rendered[0].startswith(" my-model · xbox")
    assert any("Earlier answer" in row for row in rendered)
    assert ("─" * columns in rendered) == (rows >= 12)
    assert rendered[-2] == "Draft › next question"
    assert "Waiting for" in rendered[-1] and "12s" in rendered[-1]
    if columns == 108:
        assert "Ctrl+C stops" in rendered[-1]
    else:
        assert "…" in rendered[-1] and "^C stop" in rendered[-1]

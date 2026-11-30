# SPDX-License-Identifier: MIT
from __future__ import annotations

import threading

import pytest
from prompt_toolkit.formatted_text import StyleAndTextTuples

from xllama_remote.ui.transcript import Transcript, _Markdown


def rows(transcript: Transcript, width: int) -> list[StyleAndTextTuples]:
    page = transcript.create_content(width, 200)
    return [page.get_line(i) for i in range(page.line_count)]


def lines(transcript: Transcript, width: int) -> list[str]:
    return ["".join(piece[1] for piece in row).rstrip() for row in rows(transcript, width)]


def test_markdown_is_laid_out_once_per_width_and_reuses_parsed_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = Transcript()
    calls = []
    render_rows = _Markdown.rows

    def track(document, console):
        calls.append((id(document), console.width))
        return render_rows(document, console)

    monkeypatch.setattr(_Markdown, "rows", track)
    transcript.write_user("Show `code`")
    transcript.preview("**Hello")
    assert "Assistant · streaming" in lines(transcript, 42)
    transcript.write_answer(
        "**Hello** [docs](https://example.org)\x1b\x07\n\n"
        "```python\n    for x in xs:\n        print(x)\n\n    done()\n```"
    )
    assert not calls
    fragments = rows(transcript, 42)
    assert any(style == "bold" and text == "Hello" for row in fragments for style, text in row)
    assert all(
        "link" not in style and "\x1b" not in text for row in fragments for style, text in row
    )
    first = lines(transcript, 42)
    assert first[:4] == ["You", "Show `code`", "", "Assistant"]
    assert first.count("Assistant") == 1
    assert "Hello docs (https://example.org)" in first
    assert "│     for x in xs:" in first and "│         print(x)" in first
    assert "│" in first and "│     done()" in first
    transcript.preview("next")
    lines(transcript, 42)
    narrower = lines(transcript, 18)
    assert "│     for x in xs:" in narrower
    assert [width for _, width in calls] == [42, 18]
    assert calls[0][0] == calls[1][0]


def test_partial_and_metadata_keep_source_visible_in_monochrome() -> None:
    transcript = Transcript()
    transcript.preview("**unfinished")
    transcript.write_answer("**unfinished", complete=False)
    transcript.write("2 s · 8 tokens\n", role="metadata")
    transcript.write("read_file path=a\n", role="tool")
    transcript.write("operation denied\n", role="error")
    assert lines(transcript, 40) == [
        "Assistant · partial reply",
        "**unfinished",
        "2 s · 8 tokens",
        "",
        "Tool",
        "read_file path=a",
        "",
        "Error",
        "operation denied",
    ]


def test_html_and_narrow_tables_preserve_visible_text() -> None:
    transcript = Transcript()
    transcript.write_answer("Unmatched </kbd>.\n\n<div>example</div>")
    shown = lines(transcript, 40)
    assert "Unmatched </kbd>." in shown and "│ <div>example</div>" in shown
    transcript.write_answer("| heading | another |\n|--|--|\n| word1234567890 | value |")
    narrow = "".join(lines(transcript, 14))
    assert "word1234567890" in narrow and "value" in narrow


def test_clear_during_render_invalidates_history_preview_and_scroll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = Transcript()
    transcript.write_answer("Old answer")
    transcript.preview("Old preview")
    transcript.top = 0
    rendering = threading.Event()
    cleared = threading.Event()
    render_rows = _Markdown.rows

    def delayed(document, console):
        rendering.set()
        assert cleared.wait(2)
        return render_rows(document, console)

    def clear() -> None:
        assert rendering.wait(2)
        transcript.clear()
        transcript.write("History cleared\n")
        cleared.set()

    monkeypatch.setattr(_Markdown, "rows", delayed)
    worker = threading.Thread(target=clear)
    worker.start()
    lines(transcript, 32)
    worker.join(2)
    assert lines(transcript, 32) == ["System", "History cleared"]
    assert transcript.top is None


def _lines(page: object, width: int, height: int) -> list[str]:
    content = page.create_content(width, height)  # type: ignore[attr-defined]
    return ["".join(f[1] for f in content.get_line(i)) for i in range(content.line_count)]


def _long_page(exchanges: int) -> Transcript:
    page = Transcript()
    for i in range(exchanges):
        page.write_user(f"question {i}")
        page.write_answer(f"answer **{i}**\n\n- a\n- b")
    return page


def test_lazy_layout_matches_a_full_one_wherever_the_reader_goes() -> None:
    from xllama_remote.ui import transcript as transcript_mod

    reference = _long_page(120)
    reference.top = 0  # scrolled back: laid out whole
    whole = _lines(reference, 50, 10_000)
    lazy = _long_page(120)
    assert _lines(lazy, 50, 8) == whole[-8:]
    assert lazy._start > 0 and len(lazy._rows) < len(whole)  # only the newest rows
    assert lazy.overflows
    # Scrolling up lays out older entries and keeps the rows in order.
    seen = _lines(lazy, 50, 8)
    for _ in range(400):
        lazy.scroll(-7)
        seen = _lines(lazy, 50, 8)
    assert seen == whole[:8]
    # Home goes to the true start; End follows again.
    other = _long_page(120)
    _lines(other, 50, 8)
    other.to_start()
    assert _lines(other, 50, 8) == whole[:8]
    # Find covers entries never laid out.
    found = _long_page(120)
    _lines(found, 50, 8)
    assert found.find("question 0", 0) == (1, 1)
    assert "question 0" in _lines(found, 50, 8)
    assert transcript_mod.LAYOUT_AHEAD >= 100


def test_streaming_preview_rows_match_a_full_wrap() -> None:
    from rich.console import Console

    from xllama_remote.ui.transcript import _Entry

    page = Transcript()
    page.write_user("go")
    text = ""
    for i in range(300):
        text += "wörd " * 7 + ("\n" if i % 3 == 0 else "") + "試"
        page.preview(text)
        got = _lines(page, 23, 10_000)
    expected = [
        "".join(f[1] for f in row) for row in _Entry("stream", text).rows(Console(width=23), "user")
    ]
    assert got[-len(expected) :] == expected
    # A preview that changes (not only grows) is laid out again from scratch.
    page.preview("other\ntext")
    assert _lines(page, 23, 10_000)[-2:] == ["other", "text"]


def test_scroll_starts_from_the_current_view_not_the_last_paint() -> None:
    page = Transcript()
    page.write("".join(f"row {i}\n" for i in range(100)), role="plain")
    page.create_content(40, 10)  # painted at the bottom
    page.to_start()
    page.scroll(1)  # no paint in between: from the start, not from the bottom
    assert page.top == 1
    page.top = 5
    page.scroll(-2)
    assert page.top == 3

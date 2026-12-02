# SPDX-License-Identifier: MIT
"""xlr writes UTF-8 whatever the stream's own encoding (#175): on Windows a
pipe gets the ANSI code page, which cannot hold xlr's marks or a reply."""

from __future__ import annotations

import io
import sys

import pytest

from xllama_remote.ui import output


def test_streams_in_another_encoding_are_switched_to_utf8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_out, raw_err = io.BytesIO(), io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw_out, encoding="cp1252", newline="\n"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw_err, encoding="cp1252", newline="\n"))
    output.utf8_streams()
    print("● read_file", file=sys.stderr, flush=True)
    output.emit_jsonl({"answer": "il numero è 42 ⎿ �"})
    assert raw_err.getvalue().decode("utf-8") == "● read_file\n"
    assert raw_out.getvalue().decode("utf-8") == '{"answer": "il numero è 42 ⎿ �"}\n'


def test_a_stream_that_is_not_a_text_wrapper_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.StringIO()  # CliRunner and tests: already takes any character
    monkeypatch.setattr(sys, "stdout", buffer)
    output.utf8_streams()
    assert sys.stdout is buffer

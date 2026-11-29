# SPDX-License-Identifier: MIT
"""SSE parsing (api/sse.py), fed the way the client feeds it: httpx's
``iter_lines`` over the raw bytes, so line endings and chunk boundaries are the
real ones."""

from __future__ import annotations

from collections.abc import Iterable

import httpx
import pytest

from xllama_remote.api.errors import StreamTruncatedError
from xllama_remote.api.sse import SseReader, iter_sse_data


def _lines(*chunks: bytes) -> Iterable[str]:
    """The decoded lines of a response whose body arrives in these chunks."""
    return httpx.Response(200, content=iter(chunks)).iter_lines()


def _read(*chunks: bytes) -> tuple[list[str], bool]:
    reader = SseReader(_lines(*chunks))
    return list(reader), reader.done


def test_lf_and_crlf_line_endings_give_the_same_payloads() -> None:
    lf = b'data: {"a":1}\n\ndata: {"b":2}\n\ndata: [DONE]\n\n'
    crlf = lf.replace(b"\n", b"\r\n")
    assert _read(lf) == _read(crlf) == (['{"a":1}', '{"b":2}'], True)


def test_crlf_split_between_chunks() -> None:
    assert _read(b'data: {"a":1}\r', b"\n\r\ndata: [DONE]\r", b"\n\r\n") == (['{"a":1}'], True)


def test_a_frame_split_across_chunks_is_one_payload() -> None:
    chunks = (b"da", b'ta: {"content":', b'"hel', b'lo"}\n', b"\ndata: [DO", b"NE]\n\n")
    assert _read(*chunks) == (['{"content":"hello"}'], True)


def test_comments_keepalives_and_other_fields_are_skipped() -> None:
    body = (
        b': keepalive\n\nevent: message\nid: 7\nretry: 1000\ndata: {"a":1}\n\n:\n\ndata: [DONE]\n\n'
    )
    assert _read(body) == (['{"a":1}'], True)


def test_data_without_a_space_and_empty_data_lines() -> None:
    assert _read(b'data:{"a":1}\n\ndata:\n\ndata: \n\ndata:[DONE]\n\n') == (['{"a":1}'], True)


def test_each_data_line_is_a_payload_of_its_own() -> None:
    """The contract is one JSON object per ``data:`` line (xllama never splits
    one over several lines), so lines are yielded one by one, not joined."""
    assert _read(b"data: one\ndata: two\n\ndata: [DONE]\n\n") == (["one", "two"], True)


def test_nothing_after_done_is_read() -> None:
    seen: list[str] = []

    def lines() -> Iterable[str]:
        for line in ["data: a", "", "data: [DONE]", "", "data: late"]:
            seen.append(line)
            yield line

    reader = SseReader(lines())
    assert list(reader) == ["a"] and reader.done
    assert "data: late" not in seen


def test_a_stream_without_done_is_truncated() -> None:
    payloads, done = _read(b'data: {"a":1}\n\n: keepalive\n\n')
    assert payloads == ['{"a":1}'] and done is False
    assert _read(b"") == ([], False)
    got: list[str] = []
    with pytest.raises(StreamTruncatedError):
        for data in iter_sse_data(_lines(b'data: {"a":1}\n\n')):
            got.append(data)
    assert got == ['{"a":1}']  # what arrived is yielded before the error


def test_iter_sse_data_ends_cleanly_on_done() -> None:
    assert list(iter_sse_data(_lines(b"data: x\r\n\r\ndata: [DONE]\r\n\r\n"))) == ["x"]

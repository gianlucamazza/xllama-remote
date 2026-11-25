# SPDX-License-Identifier: MIT
"""Server-Sent Event and NDJSON helpers for xllama streaming replies."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from xllama_remote.api.errors import ApiError, StreamTruncatedError, map_error_payload

DONE = "[DONE]"


class SseReader:
    """Iterate ``data:`` payloads; ``done`` is True once ``data: [DONE]`` was seen.

    xllama closes the socket after ``[DONE]``. A stream that ends without it is
    truncated; callers check ``done`` after iteration.
    """

    def __init__(self, lines: Iterable[str]) -> None:
        self._lines = lines
        self.done = False

    def __iter__(self) -> Iterator[str]:
        for raw in self._lines:
            line = raw.rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip()
            if data == DONE:
                self.done = True
                return
            if data:
                yield data


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield ``data:`` payloads until ``data: [DONE]``; raise if it never comes."""
    reader = SseReader(lines)
    yield from reader
    if not reader.done:
        raise StreamTruncatedError()


def iter_ndjson(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield NDJSON records (``/api/pull``); an ``{"error": ...}`` record raises."""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        record = parse_json_object(line)
        if "error" in record:
            raise map_error_payload(record["error"])
        yield record


def _first_choice(payload: dict[str, Any]) -> dict[str, Any]:
    if "error" in payload:
        raise map_error_payload(payload["error"])
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {}
    return choices[0]


def delta_content(payload: dict[str, Any]) -> str:
    """Return ``choices[0].delta.content`` from a ``chat.completion.chunk`` object."""
    delta = _first_choice(payload).get("delta") or {}
    content = delta.get("content") if isinstance(delta, dict) else None
    return content if isinstance(content, str) else ""


def message_content(payload: dict[str, Any]) -> str:
    """Return ``choices[0].message.content`` from a non-stream ``chat.completion``."""
    message = _first_choice(payload).get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


def parse_json_object(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ApiError("The LAN API returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise ApiError("The LAN API returned JSON that is not an object.")
    return data

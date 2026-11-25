"""Server-Sent Event helpers for `POST /v1/chat/completions` with `stream: true`."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from xllama_remote.errors import STREAM_CLOSED_WITHOUT_DONE, ApiError, map_error_payload


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield `data:` payloads until `data: [DONE]` (xllama stream terminator)."""
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        data = line[5:].lstrip()
        if data == "[DONE]":
            return
        if data:
            yield data
    raise ApiError(STREAM_CLOSED_WITHOUT_DONE)


def delta_content(payload: dict[str, Any]) -> str:
    """Return `choices[0].delta.content` from a `chat.completion.chunk` object."""
    if "error" in payload:
        raise map_error_payload(payload["error"])
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    delta = choices[0].get("delta") or {}
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    return content if isinstance(content, str) else ""


def message_content(payload: dict[str, Any]) -> str:
    """Return `choices[0].message.content` from a non-stream `chat.completion`."""
    if "error" in payload:
        raise map_error_payload(payload["error"])
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content if isinstance(content, str) else ""


def parse_json_object(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ApiError("The LAN API returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise ApiError("The LAN API returned JSON that is not an object.")
    return data

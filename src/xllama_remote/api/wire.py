# SPDX-License-Identifier: MIT
"""The OpenAI chat wire format: the types a reply is read into and the
parsers that read it (non-stream replies, model lists, tool calls, usage).
No I/O here: the client (`api/client.py`) does the transport."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from xllama_remote.api.errors import (
    map_error_payload,
)

# Catalogue roles of models that are not chat models (xllama: ``embedding``,
# ``transcription`` per ADR 0016, ``rerank`` per #558). Each still shares the
# console's one resident session, so picking one for chat would fail.
NOT_CHAT_ROLES = ("embedding", "transcription", "rerank")

Message = dict[str, Any]


ORIGINS = ("catalogue", "override", "trained", "custom")


@dataclass(frozen=True)
class TrainedInfo:
    """Where a model trained on the console comes from (xllama #1072): the
    catalogue model it was trained from (None when the console cannot name
    one), what ``base_source`` that base was, the method, when and on how
    many samples. ``adapter`` (xllama #1076) is True for a LoRA adapter the
    console applies at load to ``base``. Any field the server leaves out is
    None."""

    base: str | None = None
    base_source: str | None = None
    method: str | None = None
    created: str | None = None
    samples: int | None = None
    adapter: bool | None = None


@dataclass(frozen=True)
class ModelInfo:
    """One entry from ``GET /v1/models``; ``active`` marks the resident model.

    ``origin`` says where the files came from (xllama #1072): ``catalogue``,
    ``override``, ``trained`` or ``custom``; None for a server that does not
    say (consoles before #1072, other backends). ``trained`` describes a
    model trained on the console."""

    id: str
    object: str = "model"
    owned_by: str | None = None
    created: int | None = None
    active: bool = False
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    origin: str | None = None
    trained: TrainedInfo | None = None

    @property
    def is_trained(self) -> bool:
        return self.origin == "trained"


@dataclass(frozen=True)
class Measured:
    """What the console's catalogue measured for a model (xllama #1064):
    decode and prompt tok/s and the peak working set, on ``hardware``
    (``xbox-series-s``). ``prefill_tps`` is None when the row has none."""

    decode_tps: float
    peak_mib: int
    hardware: str
    prefill_tps: float | None = None


@dataclass(frozen=True)
class CatalogItem:
    """One entry from xllama's ``GET /api/catalog``: a model the console can
    download, installed or not (``docs/api-endpoint.md`` "Catalogue")."""

    id: str
    display: str | None = None
    kind: str | None = None
    role: str = ""
    size_bytes: int = 0  # the approximate download; 0 when the catalogue gives none
    installed: bool = False
    pullable: bool = False  # POST /api/pull would pass its catalogue checks now
    embedding: bool = False
    reasoning: bool = False
    # The one chat model the console's catalogue recommends (xllama #1064).
    recommended: bool = False
    suggested_for: str | None = None
    measured: Measured | None = None

    @property
    def chat(self) -> bool:
        """A model a chat can use: not an embedder, a speech-to-text model or a
        reranker (:data:`NOT_CHAT_ROLES`)."""
        return not self.embedding and self.role not in NOT_CHAT_ROLES


@dataclass(frozen=True)
class ToolCall:
    """One proposed call from ``choices[0].message.tool_calls``."""

    id: str
    name: str
    arguments: str

    def as_message_part(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class Completion:
    """A whole assistant turn (non-stream, or a finished stream)."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    reasoning: str | None = None  # reasoning_content / reasoning / thinking

    def as_message(self) -> Message:
        msg: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [call.as_message_part() for call in self.tool_calls]
        return msg


@dataclass(frozen=True)
class StreamEvent:
    """One piece of a streamed reply. The last event carries finish/usage/tool calls."""

    text: str = ""
    finish_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    from_json: bool = False


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def reasoning_of(part: dict[str, Any]) -> str | None:
    """Reasoning text under the names servers use (llama.cpp/vLLM/DeepSeek,
    OpenRouter, Ollama)."""
    for key in REASONING_KEYS:
        value = part.get(key)
        if isinstance(value, str) and value:
            return value
    return None


# OpenAI-style nested usage details, flattened so usage stays dict[str, int]:
# prompt tokens the backend reused from its cache (xllama #595, llama.cpp,
# vLLM, OpenRouter) and reasoning tokens inside completion_tokens (xllama #585).
USAGE_DETAILS = {
    ("prompt_tokens_details", "cached_tokens"): "cached_tokens",
    ("completion_tokens_details", "reasoning_tokens"): "reasoning_tokens",
}


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_usage(payload: dict[str, Any]) -> dict[str, int]:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return {}
    out = {k: v for k, v in raw.items() if _count(v)}
    for (group, key), name in USAGE_DETAILS.items():
        details = raw.get(group)
        if isinstance(details, dict) and _count(details.get(key)):
            out[name] = details[key]
    return out


def origin_of(entry: dict[str, Any]) -> str | None:
    """A ``/v1/models`` entry's ``origin`` (xllama #1072); None when absent or
    not one of the known words, so an unknown value keeps today's behaviour."""
    value = entry.get("origin")
    return value if value in ORIGINS else None


def trained_of(entry: dict[str, Any]) -> TrainedInfo | None:
    """A trained model's ``trained`` object (xllama #1072), read tolerantly:
    a field of the wrong type is dropped, never an error. None unless the
    entry's origin is ``trained``."""
    if origin_of(entry) != "trained":
        return None
    raw = entry.get("trained")
    if not isinstance(raw, dict):
        return TrainedInfo()

    def text(key: str) -> str | None:
        value = raw.get(key)
        return value if isinstance(value, str) and value else None

    samples = _as_int(raw.get("samples"))
    adapter = raw.get("adapter")
    return TrainedInfo(
        base=text("base"),
        base_source=text("base_source"),
        method=text("method"),
        created=text("created"),
        samples=samples if samples is not None and samples >= 0 else None,
        adapter=adapter if isinstance(adapter, bool) else None,
    )


def parse_model(entry: dict[str, Any]) -> ModelInfo:
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id:
        msg = "model entry is missing an id"
        raise ValueError(msg)
    obj = entry.get("object")
    return ModelInfo(
        id=model_id,
        object=obj if isinstance(obj, str) else "model",
        owned_by=str_or_none(entry.get("owned_by")),
        created=_as_int(entry.get("created")),
        active=entry.get("active") is True,
        raw=dict(entry),
        origin=origin_of(entry),
        trained=trained_of(entry),
    )


def parse_catalog_item(entry: dict[str, Any]) -> CatalogItem:
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id:
        msg = "catalogue entry is missing an id"
        raise ValueError(msg)
    caps = entry.get("capabilities")
    role = entry.get("role")
    return CatalogItem(
        id=model_id,
        display=str_or_none(entry.get("display")),
        kind=str_or_none(entry.get("kind")),
        role=role if isinstance(role, str) else "",
        size_bytes=_as_int(entry.get("size_bytes")) or 0,
        installed=entry.get("installed") is True,
        pullable=entry.get("pullable") is True,
        embedding=isinstance(caps, dict) and caps.get("embedding") is True,
        reasoning=isinstance(caps, dict) and caps.get("reasoning") is True,
        recommended=entry.get("recommended") is True,
        suggested_for=str_or_none(entry.get("suggested_for")),
        measured=_measured(entry.get("measured")),
    )


def _measured(raw: object) -> Measured | None:
    """A catalogue entry's ``measured`` block, read tolerantly: anything
    missing or of the wrong type drops the block, never fails the entry."""
    if not isinstance(raw, dict):
        return None

    def rate(key: str) -> float | None:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            return None
        return float(value)

    decode, peak, hardware = rate("decode_tps"), raw.get("peak_mib"), raw.get("hardware")
    if decode is None or not isinstance(hardware, str) or not hardware:
        return None
    if isinstance(peak, bool) or not isinstance(peak, int) or peak <= 0:
        return None
    return Measured(
        decode_tps=decode, peak_mib=peak, hardware=hardware, prefill_tps=rate("prefill_tps")
    )


def parse_tool_calls(raw: object) -> list[ToolCall]:
    calls: list[ToolCall] = []
    if not isinstance(raw, list):
        return calls
    empty = 0  # the server numbers only calls that lack an id: call_1, call_2, …
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {})
        call_id = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else None
        if call_id is None:
            empty += 1
            call_id = f"call_{empty}"
        calls.append(ToolCall(id=call_id, name=fn["name"], arguments=args))
    return calls


def parse_completion(payload: dict[str, Any]) -> Completion:
    if "error" in payload:
        raise map_error_payload(payload["error"])
    choices = payload.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}
    return Completion(
        content=str_or_none(message.get("content")),
        tool_calls=parse_tool_calls(message.get("tool_calls")),
        finish_reason=str_or_none(choice.get("finish_reason")),
        model=str_or_none(payload.get("model")),
        usage=parse_usage(payload),
        reasoning=reasoning_of(message),
    )


class ToolCallAssembler:
    """Merge indexed ``delta.tool_calls[]`` pieces from SSE chunks."""

    def __init__(self) -> None:
        self._parts: dict[int, dict[str, str]] = {}

    def add(self, raw: object) -> None:
        if not isinstance(raw, list):
            return
        for pos, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            index = _as_int(item.get("index"))
            slot = self._parts.setdefault(pos if index is None else index, {})
            if isinstance(item.get("id"), str):
                slot["id"] = item["id"]
            fn = item.get("function") or {}
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    slot["name"] = slot.get("name", "") + fn["name"]
                if isinstance(fn.get("arguments"), str):
                    slot["arguments"] = slot.get("arguments", "") + fn["arguments"]

    def calls(self) -> list[ToolCall]:
        out: list[ToolCall] = []
        for n, index in enumerate(sorted(self._parts), start=1):
            slot = self._parts[index]
            if "name" not in slot:
                continue
            out.append(
                ToolCall(
                    id=slot.get("id") or f"call_{n}",
                    name=slot["name"],
                    arguments=slot.get("arguments", "{}"),
                )
            )
        return out

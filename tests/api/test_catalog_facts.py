"""Chat vs non-chat models, from /v1/models (xllama #572) or the catalogue."""

from __future__ import annotations

from xllama_remote.api import catalog


def test_server_facts_win_over_the_catalogue() -> None:
    raw = {"display": "Server name", "kind": "gguf", "role": "chat"}
    assert catalog.facts("lfm25-350m", raw)["display"] == "Server name"
    assert catalog.facts("lfm25-350m")["display"] == catalog.entry("lfm25-350m").display  # type: ignore[union-attr]


def test_embedding_and_image_models_are_not_for_chat() -> None:
    assert not catalog.is_chat("embed-bge-m3")  # catalogue role
    assert not catalog.is_chat("sd-turbo-fp16")  # catalogue kind
    assert not catalog.is_chat("x", {"capabilities": {"embedding": True}})  # server
    assert not catalog.is_chat("x", {"role": "embedding"})
    assert catalog.is_chat("lfm25-350m") and catalog.is_chat("unknown-model")

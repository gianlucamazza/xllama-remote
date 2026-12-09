"""Chat vs non-chat models, from /v1/models (xllama #572) or the catalogue."""

from __future__ import annotations

from xllama_remote.api import catalog


def test_server_facts_win_over_the_catalogue() -> None:
    raw = {"display": "Server name", "kind": "gguf", "role": "chat"}
    assert catalog.facts("lfm25-350m", raw)["display"] == "Server name"
    assert catalog.facts("lfm25-350m")["display"] == catalog.entry("lfm25-350m").display


def test_embedding_and_image_models_are_not_for_chat() -> None:
    assert not catalog.is_chat("embed-bge-m3")  # catalogue role
    assert not catalog.is_chat("sd-turbo-fp16")  # catalogue kind
    assert not catalog.is_chat("x", {"capabilities": {"embedding": True}})  # server
    assert not catalog.is_chat("x", {"role": "embedding"})
    assert not catalog.is_chat("x", {"role": "transcription"})  # speech-to-text
    assert not catalog.is_chat("x", {"role": "rerank"})
    assert catalog.is_chat("x", {"role": "coding"})
    assert catalog.is_chat("lfm25-350m") and catalog.is_chat("unknown-model")


def test_lfm_languages_follow_each_model_card() -> None:
    """The LFM cards differ: the 1.2B lists eight languages, the 350M adds
    Portuguese, the 230M and 8B-A1B add Portuguese and Italian."""

    def langs(model_id: str) -> tuple[str, ...]:
        found = catalog.entry(model_id)
        assert found is not None and found.languages is not None
        return found.languages

    assert "it" not in langs("lfm25-1.2b-instruct") and "pt" not in langs("lfm25-1.2b-instruct")
    assert "pt" in langs("lfm25-350m") and "it" not in langs("lfm25-350m")
    assert {"pt", "it"} <= set(langs("lfm25-230m"))
    assert {"pt", "it"} <= set(langs("lfm25-8b-a1b"))

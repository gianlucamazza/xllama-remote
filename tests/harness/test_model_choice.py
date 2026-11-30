"""harness/model_choice: the rules for picking and switching models."""

from __future__ import annotations

from xllama_remote.api.wire import ModelInfo
from xllama_remote.harness import model_choice as mc

LISTED = [
    ModelInfo("lfm25-350m"),
    ModelInfo("LFM25-8B-A1B", active=True),
    ModelInfo("embed-bge-m3"),
    ModelInfo("sd-turbo-fp16"),
]


def test_a_listed_chat_model_is_accepted_and_case_is_fixed() -> None:
    assert mc.validate("lfm25-350m", LISTED, "xllama") == mc.Verdict("lfm25-350m")
    fixed = mc.validate("lfm25-8b-a1b", LISTED, "xllama")
    assert fixed.model == "LFM25-8B-A1B" and fixed.note == "using LFM25-8B-A1B"


def test_non_chat_models_are_refused() -> None:
    assert not mc.validate("embed-bge-m3", LISTED, "xllama").ok
    assert "embedding" in str(mc.validate("embed-bge-m3", LISTED, "xllama").note)
    assert not mc.validate("sd-turbo-fp16", LISTED, "xllama").ok


def test_a_catalogue_model_not_downloaded_points_to_pull() -> None:
    verdict = mc.validate("llama32-3b", LISTED, "xllama")
    assert not verdict.ok and "xlr model pull llama32-3b" in str(verdict.note)


def test_an_unknown_id_is_refused_on_xllama_with_suggestions() -> None:
    verdict = mc.validate("lfm25-35m", LISTED, "xllama")
    assert not verdict.ok and "did you mean lfm25-350m" in str(verdict.note)


def test_other_backends_try_an_unlisted_id_with_a_warning() -> None:
    """OpenRouter :online variants, Ollama bare names, proxies with partial lists."""
    verdict = mc.validate("openai/gpt-4o:online", [ModelInfo("openai/gpt-4o")], "openai")
    assert verdict.model == "openai/gpt-4o:online" and "trying it" in str(verdict.note)
    latest = mc.validate("llama3", [ModelInfo("llama3:latest")], "openai")
    assert latest.model == "llama3:latest"


def test_nothing_listed_means_it_cannot_be_checked() -> None:
    assert mc.validate("anything", [], "xllama") == mc.Verdict("anything")
    assert mc.choices([], "xllama") == []  # an empty list says nothing about downloads


def test_an_embedding_catalogue_model_is_not_suggested_for_pull() -> None:
    verdict = mc.validate("embed-nomic-v2-moe", LISTED, "xllama")
    assert not verdict.ok and "model pull" not in str(verdict.note)


def test_default_is_the_active_chat_model_else_the_first() -> None:
    assert mc.default_model(LISTED) == "LFM25-8B-A1B"
    assert mc.default_model([ModelInfo("embed-bge-m3", active=True), ModelInfo("b")]) == "b"
    assert mc.default_model([ModelInfo("embed-bge-m3")]) is None


def test_choices_list_active_first_then_catalogue_only_on_xllama() -> None:
    rows = mc.choices(LISTED, "xllama")
    assert [r.id for r in rows[:2]] == ["LFM25-8B-A1B", "lfm25-350m"]
    assert all(r.on_backend for r in rows[:2])
    assert all(not r.on_backend for r in rows[2:]) and rows[2:]
    assert "embed-bge-m3" not in [r.id for r in rows]
    assert [r.id for r in mc.choices(LISTED, "openai")] == ["LFM25-8B-A1B", "lfm25-350m"]
    label = mc.row_label(rows[0], current="LFM25-8B-A1B")
    assert label.endswith("[this chat]  [active on backend]")


def test_ordered_puts_this_chat_default_and_loaded_first() -> None:
    rows = [
        mc.ModelChoice("zeta", None, False, True, True),
        mc.ModelChoice("loaded", None, True, True, True),
        mc.ModelChoice("alpha", None, False, True, True),
        mc.ModelChoice("saved", None, False, True, True),
        mc.ModelChoice("chat", None, False, True, True),
        mc.ModelChoice("pull-me", None, False, True, False),
    ]
    got = mc.ordered(rows, current="chat", default="saved")
    assert [r.id for r in got] == ["chat", "saved", "loaded", "alpha", "zeta", "pull-me"]
    assert [r.id for r in got if r.default] == ["saved"]
    assert mc.row_label(got[1], current="chat") == "saved  [default]"
    both = mc.ordered(rows, current="chat", default="chat")
    assert mc.row_label(both[0], current="chat") == "chat  [this chat]  [default]"
    assert not any(r.default for r in mc.ordered(rows, current=None, default=None))

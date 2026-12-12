"""harness/model_choice: the rules for picking and switching models."""

from __future__ import annotations

from xllama_remote.api.wire import CatalogItem, ModelInfo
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


CONSOLE_CATALOG = [
    CatalogItem("llama32-3b", "Llama 3.2 3B (GGUF)", size_bytes=1_540_000_000, pullable=True),
    CatalogItem("too-big", "Too Big", size_bytes=9_000_000_000, pullable=False),
    CatalogItem("lfm25-350m", "LFM2.5 350M", installed=True, pullable=True),
    CatalogItem("embed-bge-m3", "BGE-M3", role="embedding", pullable=True),
    CatalogItem("whisper", "Whisper", role="transcription", pullable=True),
]


def test_a_catalogue_model_not_downloaded_points_to_pull() -> None:
    verdict = mc.validate("Llama32-3B", LISTED, "xllama", lambda: CONSOLE_CATALOG)
    assert not verdict.ok and "xlr model pull llama32-3b" in str(verdict.note)
    blocked = mc.validate("too-big", LISTED, "xllama", lambda: CONSOLE_CATALOG)
    assert "cannot be downloaded now" in str(blocked.note)
    # A console without /api/catalog: no pull hint from a copy kept by xlr.
    old = mc.validate("llama32-3b", LISTED, "xllama", lambda: None)
    assert "model pull" not in str(old.note) and "not on this console" in str(old.note)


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
    verdict = mc.validate("embed-bge-m3", LISTED, "xllama", lambda: CONSOLE_CATALOG)
    assert not verdict.ok and "model pull" not in str(verdict.note)


def test_default_is_the_active_chat_model_else_the_first() -> None:
    assert mc.default_model(LISTED) == "LFM25-8B-A1B"
    assert mc.default_model([ModelInfo("embed-bge-m3", active=True), ModelInfo("b")]) == "b"
    assert mc.default_model([ModelInfo("embed-bge-m3")]) is None


def test_choices_list_active_first_then_the_consoles_catalogue_only_on_xllama() -> None:
    rows = mc.choices(LISTED, "xllama", CONSOLE_CATALOG)
    assert [r.id for r in rows[:2]] == ["LFM25-8B-A1B", "lfm25-350m"]
    assert all(r.on_backend for r in rows[:2])
    # Not installed chat models of the console's catalogue, nothing else.
    assert [(r.id, r.on_backend, r.pullable) for r in rows[2:]] == [
        ("llama32-3b", False, True),
        ("too-big", False, False),
    ]
    assert rows[2].size_bytes == 1_540_000_000
    assert [r.id for r in mc.choices(LISTED, "openai", CONSOLE_CATALOG)] == [
        "LFM25-8B-A1B",
        "lfm25-350m",
    ]
    # No /api/catalog: nothing to download, and a note says why.
    assert all(r.on_backend for r in mc.choices(LISTED, "xllama", None))
    assert mc.catalogue_note("xllama", None, True) == mc.TOO_OLD
    assert mc.catalogue_note("xllama", [], True) is None  # unreadable now: no claim
    assert mc.catalogue_note("openai", None, True) is None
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


def test_rows_show_what_the_model_can_do_and_a_model_outside_the_catalogue() -> None:
    listed = [
        ModelInfo(
            "gemma4-e2b",
            active=True,
            raw={
                "id": "gemma4-e2b",
                "display": "Gemma 4 E2B",
                "capabilities": {"tools": True, "reasoning": False},
            },
        ),
        ModelInfo(
            "lfm25-8b-a1b",
            raw={
                "id": "lfm25-8b-a1b",
                "display": "LFM2.5 8B",
                "capabilities": {"tools": True, "reasoning": True},
            },
        ),
        ModelInfo("maincoder-1b", raw={"id": "maincoder-1b", "capabilities": {"tools": False}}),
    ]
    rows = mc.choices(listed, "xllama", [])
    lines = dict(zip([r.id for r in rows], mc.row_lines(rows, current="gemma4-e2b"), strict=True))
    assert "tools" in lines["gemma4-e2b"] and "reasoning" not in lines["gemma4-e2b"]
    assert "tools · reasoning" in lines["lfm25-8b-a1b"]
    assert lines["maincoder-1b"].endswith("not in the catalogue")
    # Another backend reports no catalogue at all: no such words.
    other = mc.choices([ModelInfo("gpt-x")], "openai", [])
    assert mc.row_lines(other) == ["gpt-x"]


def _trained(base: str | None, display: str | None = "Personalized") -> ModelInfo:
    from xllama_remote.api.wire import parse_model

    entry: dict[str, object] = {
        "id": "personalized",
        "origin": "trained",
        "trained": {"base": base, "base_source": "catalogue" if base else "custom"},
    }
    if display:
        entry["display"] = display
    return parse_model(entry)


def test_a_trained_model_is_its_own_row_not_one_outside_the_catalogue() -> None:
    """xllama #1072: the row says what the model was trained from."""
    from xllama_remote.api.wire import parse_model

    listed = [parse_model({"id": "lfm25-350m", "active": True, "origin": "catalogue"})]
    rows = mc.choices([*listed, _trained("lfm25-350m", display=None)], "xllama", [])
    row = next(r for r in rows if r.id == "personalized")
    assert row.trained and row.trained_from == "lfm25-350m" and not row.outside_catalogue
    assert mc.row_status(row) == "trained"
    assert mc.row_name(row) == "base lfm25-350m"
    assert mc.row_label(row) == "personalized  [trained from lfm25-350m]"
    # Ordering is unchanged: the loaded model first, then A–Z.
    assert [r.id for r in rows] == ["lfm25-350m", "personalized"]

    named = mc.choices([_trained("lfm25-350m")], "xllama", [])[0]
    assert mc.row_name(named) == "Personalized · base lfm25-350m"
    assert mc.row_label(named) == "personalized  Personalized  [trained from lfm25-350m]"
    unknown = mc.choices([_trained(None)], "xllama", [])[0]
    assert mc.row_name(unknown) == "Personalized"
    assert mc.row_label(unknown).endswith("[trained on the console]")


def test_origin_decides_outside_the_catalogue_when_the_console_says_it() -> None:
    from xllama_remote.api.wire import parse_model

    listed = [
        parse_model({"id": "mine", "origin": "custom"}),
        parse_model({"id": "ops", "origin": "override"}),
        parse_model({"id": "legacy"}),  # an older console: no display name, no origin
    ]
    rows = {r.id: r for r in mc.choices(listed, "xllama", [])}
    assert rows["mine"].outside_catalogue and not rows["ops"].outside_catalogue
    assert rows["legacy"].outside_catalogue and rows["legacy"].origin is None
    assert mc.row_status(rows["legacy"]) == ""


CATALOGUE_350M = {
    "id": "lfm25-350m",
    "display": "LFM2.5 350M (GGUF · CPU · QAD)",
    "kind": "gguf",
    "size_bytes": 219312832,
    "installed": True,
    "pullable": True,
    "recommended": True,
    "measured": {
        "hardware": "xbox-series-s",
        "decode_tps": 98.3,
        "prefill_tps": 371.6,
        "peak_mib": 311,
    },
}


def test_the_catalogue_entry_carries_recommended_and_what_it_measured() -> None:
    """xllama #1064: /api/catalog recommended and measured, read tolerantly."""
    from xllama_remote.api.wire import Measured, parse_catalog_item

    item = parse_catalog_item(CATALOGUE_350M)
    assert item.recommended is True
    assert item.measured == Measured(98.3, 311, "xbox-series-s", 371.6)
    bare = parse_catalog_item({"id": "x"})
    assert bare.recommended is False and bare.measured is None
    for bad in (
        {"decode_tps": 0, "peak_mib": 1, "hardware": "h"},
        {"decode_tps": 1.0, "peak_mib": True, "hardware": "h"},
        {"decode_tps": 1.0, "peak_mib": 2},
        "not an object",
    ):
        assert parse_catalog_item({"id": "x", "measured": bad}).measured is None
    no_prefill = parse_catalog_item(
        {"id": "x", "measured": {"decode_tps": 5, "peak_mib": 9, "hardware": "h"}}
    )
    assert no_prefill.measured == Measured(5.0, 9, "h", None)


def test_downloaded_rows_carry_the_catalogue_facts_and_say_recommended() -> None:
    from xllama_remote.api.wire import parse_catalog_item

    listed = [
        ModelInfo("lfm25-350m", active=True, raw={"id": "lfm25-350m", "kind": "gguf"}),
        ModelInfo("custom", raw={"id": "custom"}),
    ]
    catalogue = [
        parse_catalog_item(CATALOGUE_350M),
        parse_catalog_item(
            {"id": "lfm2-2.6b", "kind": "gguf", "size_bytes": 1_560_000_000, "pullable": True}
        ),
    ]
    rows = {r.id: r for r in mc.choices(listed, "xllama", catalogue)}
    rec = rows["lfm25-350m"]
    assert rec.on_backend and rec.recommended and rec.kind == "gguf"
    assert rec.size_bytes == 219312832 and rec.measured is not None
    assert mc.row_status(rec) == "loaded · Recommended to start"
    assert "[Recommended to start]" in mc.row_label(rec)
    assert mc.row_facts(rec) == [
        "Series S: 98.3 tok/s decode · 371.6 tok/s prefill · peak 311 MiB",
        "Format: GGUF (llama.cpp) · about 219 MB",
        "Recommended by the console's catalogue",
    ]
    custom = rows["custom"]  # not in the catalogue: nothing to add
    assert not custom.recommended and custom.measured is None and mc.row_facts(custom) == []
    pull = rows["lfm2-2.6b"]  # not downloaded: its size is on the download line
    assert mc.row_facts(pull) == ["Format: GGUF (llama.cpp)"]


def test_an_older_console_without_the_fields_shows_what_it_did() -> None:
    listed = [ModelInfo("m", active=True, raw={"id": "m"})]
    catalogue = [CatalogItem("m", installed=True, size_bytes=5_000_000)]
    (row,) = mc.choices(listed, "xllama", catalogue)
    assert not row.recommended and row.measured is None and row.kind is None
    assert mc.row_status(row) == "loaded"
    assert mc.row_facts(row) == ["Size: about 5 MB"]


def test_speech_to_text_and_rerank_models_are_not_chat_rows() -> None:
    # The /model picker listed whisper-small-dml-fp16 and rerank-bge-v2-m3 as
    # chat models (2026-12-09): a pick failed on the first request.
    listed = [
        ModelInfo("lfm25-350m", active=True),
        ModelInfo("whisper-small-dml-fp16", raw={"role": "transcription", "kind": "ort-genai"}),
        ModelInfo("rerank-bge-v2-m3", raw={"role": "rerank", "kind": "gguf"}),
    ]
    catalogue = [
        CatalogItem("whisper-base-cpu-fp32", "Whisper base", role="transcription", pullable=True),
        CatalogItem("rerank-bge-v2-m3", "BGE Reranker", role="rerank", pullable=True),
        CatalogItem("qwen3-1.7b", "Qwen3 1.7B", pullable=True),
    ]
    rows = mc.choices(listed, "xllama", catalogue)
    assert [r.id for r in rows] == ["lfm25-350m", "qwen3-1.7b"]
    refused = mc.validate("whisper-small-dml-fp16", listed, "xllama")
    assert not refused.ok and "transcription" in str(refused.note)
    assert "rerank" in str(mc.validate("rerank-bge-v2-m3", listed, "xllama").note)
    assert mc.default_model(listed[1:]) is None


def test_suggestions_do_not_change_model_default() -> None:
    from xllama_remote.api.wire import parse_catalog_item

    listed = [ModelInfo("installed", active=True, raw={"id": "installed"})]
    catalogue = [
        parse_catalog_item({"id": "installed", "suggested_for": "balanced_chat"}),
        parse_catalog_item({"id": "download", "suggested_for": "larger_chat", "pullable": True}),
        parse_catalog_item({"id": "future", "suggested_for": "unknown"}),
        parse_catalog_item({"id": "legacy"}),
    ]
    rows = {r.id: r for r in mc.choices(listed, "xllama", catalogue)}
    assert "[Balanced chat]" in mc.row_label(rows["installed"])
    assert "[Larger chat model]" in mc.row_label(rows["download"])
    assert not rows["download"].on_backend
    assert mc.suggestion_label(rows["future"]) is None
    assert mc.suggestion_label(rows["legacy"]) is None
    assert mc.default_model(listed) == "installed"

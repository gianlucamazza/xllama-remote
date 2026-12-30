# SPDX-License-Identifier: MIT
"""ModelProfile: per-field layers and backend metadata formats."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.harness import models

ORIGIN = "http://xbox.invalid:11434"
DB = {
    "openrouter": {
        "models": {
            "meta-llama/llama-3.1-8b-instruct": {
                "limit": {"context": 131072},
                "tool_call": True,
                "reasoning": False,
            }
        }
    }
}


def test_layers_override_backend_database_default() -> None:
    prof = models.resolve(
        "meta-llama/llama-3.1-8b-instruct",
        backend="openai",
        entry={"id": "x", "context_length": 32768},
        overrides={"max_tools": 4},
        database=DB,
    )
    assert prof.n_ctx == 32768 and prof.sources["n_ctx"] == "backend"
    assert prof.tools is True and prof.sources["tools"] == "models.dev"
    assert prof.max_tools == 4 and prof.sources["max_tools"] == "override"
    assert prof.temperature is None and prof.sources["temperature"] == "default"


def test_override_beats_everything_and_unknown_model_gets_defaults() -> None:
    prof = models.resolve("x", backend="openai", overrides={"n_ctx": 999}, database=DB)
    assert prof.n_ctx == 999 and prof.sources["n_ctx"] == "override"
    bare = models.resolve("unknown-model", backend="openai", overrides={}, database={})
    assert bare.n_ctx == 4096 and bare.sources["n_ctx"] == "default"


def test_xllama_adapter_only_for_xllama_backend() -> None:
    on_xllama = models.resolve("lfm25-1.2b-instruct", backend="xllama", overrides={})
    assert on_xllama.sources["languages"] == "xllama" and on_xllama.covers("it") is False
    assert on_xllama.covers("es") is True and on_xllama.temperature == 0.1
    elsewhere = models.resolve("lfm25-1.2b-instruct", backend="openai", overrides={}, database={})
    assert elsewhere.languages is None and elsewhere.covers("it") is None


@pytest.mark.parametrize(
    ("entry", "n_ctx", "tools"),
    [
        ({"id": "m", "max_model_len": 8192}, 8192, None),  # vLLM
        ({"id": "m", "context_length": 65536, "supported_parameters": ["tools"]}, 65536, True),
        (
            {
                "id": "m",
                "loaded_context_length": 4096,
                "capabilities": {"trained_for_tool_use": True},
            },
            4096,
            True,
        ),
        ({"id": "m", "n_ctx": 2048, "capabilities": ["tools", "reasoning"]}, 2048, True),
    ],
)
def test_models_entry_formats(entry: dict[str, object], n_ctx: int, tools: bool | None) -> None:
    found = models.from_models_entry(entry)
    assert found["n_ctx"] == n_ctx
    assert found.get("tools") == tools


@respx.mock
def test_llamacpp_props_and_ollama_show_probes() -> None:
    respx.get(f"{ORIGIN}/props").mock(
        return_value=httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}})
    )
    respx.post(f"{ORIGIN}/api/show").mock(
        return_value=httpx.Response(
            200,
            json={
                "capabilities": ["completion", "tools", "thinking"],
                "parameters": "num_ctx 16384",
            },
        )
    )
    with XllamaClient(BASE_URL) as client:
        llama = models.resolve(
            "q",
            backend="openai",
            client=client,
            entry={"id": "q", "meta": {"n_ctx_train": 32768}},
            overrides={},
            database={},
        )
        ollama = models.resolve(
            "qwen3:8b",
            backend="openai",
            client=client,
            entry={"id": "qwen3:8b", "owned_by": "library"},
            overrides={},
            database={},
        )
    assert llama.n_ctx == 8192 and llama.sources["n_ctx"] == "backend"  # loaded, not trained
    assert (ollama.n_ctx, ollama.tools, ollama.reasoning) == (16384, True, True)


@respx.mock
def test_models_dev_is_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XLR_OFFLINE", raising=False)
    monkeypatch.setattr(models, "_cache_path", lambda: tmp_path / "db.json")
    route = respx.get(models.MODELS_DEV_URL).mock(return_value=httpx.Response(200, json=DB))
    assert models.load_models_dev() == DB
    assert models.load_models_dev() == DB
    assert route.call_count == 1
    assert json.loads((tmp_path / "db.json").read_text()) == DB
    monkeypatch.setenv("XLR_OFFLINE", "1")
    (tmp_path / "db.json").unlink()
    assert models.load_models_dev() == {}


def test_xllama_572_model_entry() -> None:
    entry = {
        "id": "lfm25-350m",
        "object": "model",
        "owned_by": "xllama",
        "kind": "gguf",
        "role": "",
        "n_ctx": 2048,
        "capabilities": {"tools": True, "reasoning": False, "embedding": False},
    }
    found = models.from_models_entry(entry)
    assert found == {"n_ctx": 2048, "tools": True, "reasoning": False}
    no_tools = models.from_models_entry({"id": "e", "capabilities": {"tools": False}})
    assert no_tools["tools"] is False  # an explicit False is not "unknown"
    prof = models.resolve("lfm25-350m", backend="xllama", entry=entry, overrides={})
    assert prof.sources["n_ctx"] == "backend" and prof.sources["tools"] == "backend"


def test_reply_budget_same_rule_everywhere() -> None:
    thinking = models.resolve("lfm25-8b-a1b", backend="xllama", overrides={})
    plain = models.resolve("lfm25-350m", backend="xllama", overrides={})
    assert models.reply_budget(256, thinking) == 512 and models.reply_budget(1024, thinking) == 1024
    assert models.reply_budget(256, plain) == 256 and models.reply_budget(256, None) == 256


def test_request_budget_is_capped_and_never_past_the_context() -> None:
    from xllama_remote.api.errors import ContextBudgetError, ContextLengthError

    # The 2026-11-25 console case: 656 prompt tokens, n_ctx 2048, 512 was not enough.
    room = 2048 - 656 - models.BUDGET_MARGIN
    assert models.request_budget(512, reasoning=True, n_ctx=2048, prompt_tokens=656) == room
    assert models.request_budget(512, reasoning=False, n_ctx=2048, prompt_tokens=656) == 512
    # At n_ctx 8192 "the rest" was ~6000 tokens and 7 minutes on the console.
    capped = models.request_budget(512, reasoning=True, n_ctx=8192, prompt_tokens=900)
    assert capped == models.REASONING_REPLY_TOKENS
    assert models.request_budget(4000, reasoning=True, n_ctx=8192, prompt_tokens=900) == 4000
    # Less room than the server's reserve: an estimate leaves it to the server...
    assert models.request_budget(512, reasoning=True, n_ctx=2048, prompt_tokens=1900) == 512
    # ...a count grounded in the server's own refuses before sending.
    try:
        models.request_budget(512, reasoning=True, n_ctx=2048, prompt_tokens=1900, exact=True)
    except ContextBudgetError as exc:
        assert isinstance(exc, ContextLengthError) and exc.needed == 513
        assert "1900" in str(exc) and "148" in str(exc)
    else:
        raise AssertionError("expected ContextBudgetError")
    assert "reasoning" in models.empty_reply_note(1360, reasoning=True)
    assert "1360" in models.empty_reply_note(1360, reasoning=True)
    assert "reasoning" not in models.empty_reply_note(256, reasoning=False)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"tools": "false"}, "tools must be true or false"),
        ({"languages": "en"}, "languages must be a list"),
        ({"n_ctx": "4k"}, "n_ctx must be a whole number"),
        ({"max_tools": 0}, "max_tools must be a whole number >= 1"),
        ({"temperature": 3}, "temperature must be a number from 0 to 2"),
        ({"ctx": 4096}, "has no setting 'ctx'"),
    ],
)
def test_overrides_are_type_checked(raw: dict[str, object], message: str) -> None:
    from xllama_remote.api.errors import ConfigError

    with pytest.raises(ConfigError, match=message):
        models.resolve("m", backend="openai", overrides=raw, database={})


def test_valid_overrides_still_win() -> None:
    raw = {"n_ctx": 16384, "tools": False, "languages": ["EN"], "temperature": 0.2}
    prof = models.resolve("m", backend="openai", overrides=raw, database={})
    assert prof.n_ctx == 16384 and prof.tools is False and prof.languages == ("en",)
    assert prof.sources["n_ctx"] == "override"


def test_display_comes_from_the_server_then_the_catalogue_then_models_dev() -> None:
    from xllama_remote.harness.models import resolve

    reported = {"id": "lfm25-8b-a1b", "display": "LFM2.5 8B-A1B (GGUF · GPU)"}
    assert (
        resolve("lfm25-8b-a1b", backend="xllama", entry=reported, overrides={}).display
        == "LFM2.5 8B-A1B (GGUF · GPU)"
    )
    assert resolve("lfm25-8b-a1b", backend="xllama", overrides={}).display == "LFM2.5 8B-A1B MoE"
    database = {"p": {"models": {"m1": {"name": "Model One"}}}}
    assert resolve("m1", backend="openai", overrides={}, database=database).display == "Model One"
    assert resolve("m2", backend="openai", overrides={}, database={}).display is None
    named = resolve("m2", backend="openai", overrides={"display": "Mine"}, database={})
    assert named.display == "Mine"


TRAINED = {
    "id": "personalized",
    "display": "Personalized (from your feedback)",
    "kind": "gguf",
    "origin": "trained",
    "trained": {"base": "lfm25-350m", "base_source": "catalogue", "samples": 12},
    "capabilities": {"tools": True},
}


def test_a_trained_model_falls_back_to_its_bases_catalogue_entry() -> None:
    """xllama #1072: what the server does not report about a trained model is
    its base's; what it reports still wins."""
    prof = models.resolve("personalized", backend="xllama", entry=TRAINED, overrides={})
    assert prof.n_ctx == 2048 and prof.sources["n_ctx"] == "xllama (base lfm25-350m)"
    assert prof.languages is not None and prof.languages[:2] == ("en", "ar")
    assert prof.sources["languages"] == "xllama (base lfm25-350m)"
    assert prof.display == "Personalized (from your feedback)"
    assert prof.sources["display"] == "backend" and prof.sources["tools"] == "backend"
    reported = models.resolve(
        "personalized", backend="xllama", entry={**TRAINED, "n_ctx": 4096}, overrides={}
    )
    assert reported.n_ctx == 4096 and reported.sources["n_ctx"] == "backend"
    # Without a display of its own it never takes the base's name.
    nameless = {k: v for k, v in TRAINED.items() if k != "display"}
    prof = models.resolve("personalized", backend="xllama", entry=nameless, overrides={})
    assert prof.sources.get("display") != "xllama (base lfm25-350m)"
    assert prof.display is None or "350M" not in prof.display


def test_a_trained_model_without_a_known_base_keeps_its_own_lookup() -> None:
    for trained in ({"base": None, "base_source": "custom"}, {"base": "not-a-catalogue-id"}):
        entry = {**TRAINED, "trained": trained}
        prof = models.resolve("personalized", backend="xllama", entry=entry, overrides={})
        assert prof.languages is None and prof.sources["n_ctx"] == "xllama"
    # A console before #1072 does not say: the base is never guessed.
    old = {k: v for k, v in TRAINED.items() if k not in ("origin", "trained")}
    prof = models.resolve("personalized", backend="xllama", entry=old, overrides={})
    assert prof.languages is None and prof.sources["n_ctx"] == "xllama"


@respx.mock
def test_reasoning_budget_requires_both_console_capabilities() -> None:
    respx.get(f"{ORIGIN}/health").respond(json={"capabilities": {"reasoning_budget": True}})
    entry = {"capabilities": {"reasoning": True, "reasoning_budget": True}}
    with XllamaClient(BASE_URL) as client:
        for backend, metadata, enabled in [
            ("xllama", entry, True),
            ("openai", entry, False),
            ("xllama", {"capabilities": {"reasoning": True}}, False),
            ("xllama", {"capabilities": {"reasoning_budget": True, "reasoning": False}}, False),
        ]:
            prof = models.resolve(
                "m", backend=backend, entry=metadata, client=client, database={}, overrides={}
            )
            assert prof.reasoning_budget is enabled
    assert not models.resolve("m", backend="xllama", entry=entry, overrides={}).reasoning_budget
    assert models.thinking_limit(1536, True) == 1024
    assert models.thinking_limit(480, True) == 240
    assert models.thinking_limit(1536, False) is None
    assert models.thinking_limit(1, True) is None
    assert models.thinking_limit(50000, True) == 32768

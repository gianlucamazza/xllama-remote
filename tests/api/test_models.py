"""`xlr model ls` lists GET /v1/models and highlights the `active` entry."""

from __future__ import annotations

import httpx
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL
from xllama_remote.api.wire import ModelInfo, TrainedInfo, parse_model
from xllama_remote.cli import app, format_model_lines

MODELS_BODY = {
    "object": "list",
    "data": [
        {
            "id": "lfm25-230m",
            "object": "model",
            "created": 1,
            "owned_by": "xllama",
        },
        {
            "id": "lfm25-350m",
            "object": "model",
            "created": 1,
            "owned_by": "xllama",
            "active": True,
        },
    ],
}


def test_parse_model_treats_missing_active_as_false() -> None:
    info = parse_model({"id": "lfm25-230m", "object": "model", "owned_by": "xllama"})
    assert info == ModelInfo(
        id="lfm25-230m", object="model", owned_by="xllama", created=None, active=False
    )


def test_model_lines_put_status_in_a_column_before_the_name() -> None:
    loaded = ModelInfo(id="lfm25-350m", active=True)
    other = ModelInfo(id="lfm25-230m", active=False)
    embed = ModelInfo(id="embed-x", raw={"role": "embedding"})
    lines = format_model_lines([loaded, other, embed], default="lfm25-230m")
    assert lines[0].startswith("lfm25-350m  loaded   ")
    assert lines[1].startswith("lfm25-230m  default  ")
    assert lines[2].startswith("embed-x     embedding")
    # The status column starts at the same place on every row.
    words = ("loaded", "default", "embedding")
    assert len({line.index(word) for line, word in zip(lines, words, strict=True)}) == 1
    assert format_model_lines([ModelInfo(id="custom-x")]) == ["custom-x"]


@respx.mock
def test_models_command_highlights_active_entry(runner: CliRunner, configured_env: str) -> None:
    route = respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json=MODELS_BODY))
    result = runner.invoke(app, ["model", "ls"], catch_exceptions=False)
    assert result.exit_code == 0
    assert route.called
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert "lfm25-230m" in result.output
    loaded_lines = [line for line in lines if "loaded" in line]
    assert len(loaded_lines) == 1 and loaded_lines[0].startswith("lfm25-350m  loaded · default")


def test_parse_model_reads_origin_and_trained_when_present() -> None:
    """xllama #1072, read when present: never an error, unknown values dropped."""
    entry = {
        "id": "personalized",
        "origin": "trained",
        "trained": {
            "base": "lfm25-350m",
            "base_source": "catalogue",
            "method": "partial_ft",
            "created": "2026-12-01T21:00:00Z",
            "samples": 12,
        },
    }
    info = parse_model(entry)
    assert info.origin == "trained" and info.is_trained
    assert info.trained == TrainedInfo(
        "lfm25-350m", "catalogue", "partial_ft", "2026-12-01T21:00:00Z", 12
    )
    # xllama #1076: a LoRA adapter on its base; a non-boolean is "not said".
    entry["trained"]["adapter"] = True
    assert parse_model(entry).trained.adapter is True
    entry["trained"]["adapter"] = "yes"
    assert parse_model(entry).trained.adapter is None
    assert parse_model({"id": "a", "origin": "catalogue"}).trained is None
    # Older consoles omit both; an unknown origin is "not said".
    old = parse_model({"id": "a"})
    assert old.origin is None and old.trained is None and not old.is_trained
    assert parse_model({"id": "a", "origin": "elsewhere"}).origin is None
    # Malformed trained fields are dropped, not raised.
    odd = parse_model(
        {"id": "p", "origin": "trained", "trained": {"base": 3, "samples": "12", "created": ""}}
    )
    assert odd.trained == TrainedInfo()
    assert parse_model({"id": "p", "origin": "trained", "trained": []}).trained == TrainedInfo()
    assert parse_model({"id": "p", "origin": "trained", "trained": {"samples": -1}}).trained == (
        TrainedInfo()
    )


def test_model_lines_mark_a_trained_model_and_its_base() -> None:
    trained = parse_model(
        {
            "id": "personalized",
            "display": "Personalized",
            "origin": "trained",
            "trained": {"base": "lfm25-350m"},
        }
    )
    lines = format_model_lines([ModelInfo(id="lfm25-350m", active=True), trained])
    assert lines[1].split() == [
        "personalized",
        "trained",
        "Personalized",
        "·",
        "base",
        "lfm25-350m",
    ]
    nobase = parse_model({"id": "own", "origin": "trained", "trained": {"base": None}})
    assert format_model_lines([nobase])[0].split() == ["own", "trained"]
    lora = parse_model(
        {
            "id": "coach",
            "origin": "trained",
            "trained": {"base": "qwen25-coder-0.5b", "adapter": True},
        }
    )
    assert format_model_lines([lora])[0].split() == [
        "coach",
        "trained",
        "LoRA",
        "on",
        "qwen25-coder-0.5b",
    ]


def test_origin_lines_say_an_adapter_loads_on_its_base() -> None:
    from xllama_remote.cli.model import origin_lines

    lines = origin_lines(
        "trained", {"base": "qwen25-coder-0.5b", "base_source": "host", "adapter": True}
    )
    assert lines == [
        "origin: trained on the console",
        "base: qwen25-coder-0.5b (host)",
        "weights: LoRA adapter applied to qwen25-coder-0.5b at load",
    ]
    assert not any("LoRA" in x for x in origin_lines("trained", {"base": "b", "adapter": False}))

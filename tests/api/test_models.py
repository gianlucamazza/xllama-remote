"""`xlr model ls` lists GET /v1/models and highlights the `active` entry."""

from __future__ import annotations

import httpx
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL
from xllama_remote.api.wire import ModelInfo, parse_model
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

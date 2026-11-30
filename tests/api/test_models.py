"""`xlr model ls` lists GET /v1/models and highlights the `active` entry."""

from __future__ import annotations

import httpx
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL
from xllama_remote.api.wire import ModelInfo, parse_model
from xllama_remote.cli import app, format_model_line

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


def test_format_model_line_marks_only_the_loaded_model() -> None:
    loaded = ModelInfo(id="lfm25-350m", active=True)
    other = ModelInfo(id="lfm25-230m", active=False)
    assert format_model_line(loaded) == "lfm25-350m  [active]"
    assert format_model_line(other) == "lfm25-230m"
    assert "[active]" not in format_model_line(other)


@respx.mock
def test_models_command_highlights_active_entry(runner: CliRunner, configured_env: str) -> None:
    route = respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json=MODELS_BODY))
    result = runner.invoke(app, ["model", "ls"], catch_exceptions=False)
    assert result.exit_code == 0
    assert route.called
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert "lfm25-230m" in result.output
    assert "lfm25-350m  [active, default]" in result.output
    active_lines = [line for line in lines if "[active" in line]
    assert active_lines == ["lfm25-350m  [active, default]"]

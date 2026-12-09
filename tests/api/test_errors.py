"""Error mapping: unreachable, 503 busy, 404 missing model, SSE error events."""

from __future__ import annotations

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import (
    BUSY_HINT,
    MODEL_MISSING_HINT,
    REDIRECT_REFUSED,
    UNREACHABLE_HINT,
    ApiBusyError,
    ApiError,
    ApiUnreachableError,
    ModelNotFoundError,
    map_error_payload,
    map_httpx_error,
)
from xllama_remote.cli import app

MODELS_URL = f"{BASE_URL}/models"
CHAT_URL = f"{BASE_URL}/chat/completions"

BUSY_JSON = {"error": {"message": "busy", "type": "xllama_error"}}
MISSING_JSON = {
    "error": {
        "message": "model 'missing-id' is not on this console; see GET /v1/models",
        "type": "xllama_error",
    }
}


def test_a_transcription_timeout_is_not_busy() -> None:
    # A 503 that waiting would not fix (xllama #1059): no busy retry.
    payload = {"message": "transcription timed out", "code": "transcription_timeout"}
    err = map_error_payload(payload, status_code=503)
    assert not isinstance(err, ApiBusyError) and err.code == "transcription_timeout"
    assert "try again, or a shorter clip" in str(err)


def test_map_busy_payload() -> None:
    err = map_error_payload({"message": "busy", "type": "xllama_error"}, status_code=503)
    assert isinstance(err, ApiBusyError)
    assert str(err) == BUSY_HINT


def test_map_model_missing_payload() -> None:
    err = map_error_payload(MISSING_JSON["error"], status_code=404)
    assert isinstance(err, ModelNotFoundError)
    assert "missing-id" in str(err)
    assert "xlr model ls" in str(err)
    assert MODEL_MISSING_HINT in str(err)


def test_map_connect_error() -> None:
    err = map_httpx_error(httpx.ConnectError("Connection refused"))
    assert isinstance(err, ApiUnreachableError)
    assert str(err) == UNREACHABLE_HINT


@respx.mock
def test_cli_connection_refused(runner: CliRunner, configured_env: str) -> None:
    respx.get(MODELS_URL).mock(side_effect=httpx.ConnectError("Connection refused"))
    result = runner.invoke(app, ["model", "ls"], catch_exceptions=False)
    assert result.exit_code == 3
    text = cli_output(result)
    assert "foreground" in text.lower()
    assert "LAN API" in text


@respx.mock
def test_cli_busy_503(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(503, json=BUSY_JSON))
    result = runner.invoke(app, ["run", "-t", "none", "ping"], catch_exceptions=False)
    assert result.exit_code == 4
    text = cli_output(result)
    assert "busy" in text.lower()
    assert "503" in text


@respx.mock
def test_cli_model_missing_404(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(404, json=MISSING_JSON))
    result = runner.invoke(
        app, ["run", "-t", "none", "--model", "missing-id", "ping"], catch_exceptions=False
    )
    assert result.exit_code == 1
    text = cli_output(result)
    assert "missing-id" in text
    assert "xlr model ls" in text


@respx.mock
def test_client_busy_and_missing_raise_typed_errors(configured_env: str) -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(503, json=BUSY_JSON))
    with XllamaClient(BASE_URL) as client, pytest.raises(ApiBusyError, match="503"):
        client.complete([{"role": "user", "content": "ping"}])

    respx.post(CHAT_URL).mock(return_value=httpx.Response(404, json=MISSING_JSON))
    with XllamaClient(BASE_URL) as client, pytest.raises(ModelNotFoundError, match="missing-id"):
        client.complete([{"role": "user", "content": "ping"}], model="missing-id")


@respx.mock
def test_sse_error_event(configured_env: str) -> None:
    body = (
        'data: {"error":{"message":"generation failed","type":"xllama_error"}}\n\ndata: [DONE]\n\n'
    )
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )
    )
    with XllamaClient(BASE_URL) as client, pytest.raises(ApiError, match="generation failed"):
        list(client.stream([{"role": "user", "content": "ping"}]))


def test_httpx_client_does_not_follow_redirects() -> None:
    with XllamaClient(BASE_URL) as client:
        assert client._client.follow_redirects is False


@respx.mock
def test_redirect_is_refused(configured_env: str) -> None:
    respx.get(MODELS_URL).mock(
        return_value=httpx.Response(
            302,
            headers={"location": "http://other.invalid/v1/models"},
        )
    )
    with XllamaClient(BASE_URL) as client, pytest.raises(ApiError) as exc:
        client.list_models()
    assert str(exc.value) == REDIRECT_REFUSED

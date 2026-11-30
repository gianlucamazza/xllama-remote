"""Chat: non-stream JSON and SSE `chat.completion.chunk` until `data: [DONE]`."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.errors import STREAM_CLOSED_WITHOUT_DONE, StreamTruncatedError
from xllama_remote.api.sse import delta_content, iter_sse_data, message_content
from xllama_remote.cli import app

CHAT_URL = f"{BASE_URL}/chat/completions"

COMPLETION = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "model": "lfm25-350m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from the console."},
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
}


def _sse_frame(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def sse_body(*contents: str, done: bool = True) -> str:
    frames = [
        _sse_frame(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "lfm25-350m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": contents[0]}}],
            }
        )
    ]
    for piece in contents[1:]:
        frames.append(
            _sse_frame(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "model": "lfm25-350m",
                    "choices": [{"index": 0, "delta": {"content": piece}}],
                }
            )
        )
    frames.append(
        _sse_frame(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "lfm25-350m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
    )
    if done:
        frames.append("data: [DONE]\n\n")
    return "".join(frames)


def test_sse_parser_stops_at_done_and_reads_delta_content() -> None:
    body = sse_body("Hel", "lo")
    payloads = [json.loads(item) for item in iter_sse_data(body.splitlines())]
    assert [delta_content(item) for item in payloads] == ["Hel", "lo", ""]
    assert payloads[0]["object"] == "chat.completion.chunk"


def test_message_content_from_completion() -> None:
    assert message_content(COMPLETION) == "Hello from the console."


@respx.mock
def test_chat_non_stream(runner: CliRunner, configured_env: str) -> None:
    def _check(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["content"].startswith("<environment_context>")
        assert body["messages"][2:] == [{"role": "user", "content": "Say hi"}]
        assert body["max_tokens"] == 512
        # The REPL's path: the request streams; without a terminal the answer
        # is printed once, when it is complete.
        assert body["stream"] is True
        assert body["model"] == "lfm25-350m"  # always explicit: model-agnostic
        return httpx.Response(200, json=COMPLETION)

    respx.post(CHAT_URL).mock(side_effect=_check)
    result = runner.invoke(app, ["run", "-t", "none", "Say hi"], catch_exceptions=False)
    assert result.exit_code == 0
    assert result.output.count("Hello from the console.") == 1


@respx.mock
def test_chat_non_stream_sends_options(configured_env: str) -> None:
    def _check(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "lfm25-350m"
        assert body["max_tokens"] == 64
        assert body["temperature"] == 0
        assert body["messages"][0] == {"role": "system", "content": "Be brief."}
        assert body["messages"][1] == {"role": "user", "content": "Ping"}
        return httpx.Response(200, json=COMPLETION)

    respx.post(CHAT_URL).mock(side_effect=_check)
    with XllamaClient(BASE_URL) as client:
        result = client.chat(
            "Ping",
            model="lfm25-350m",
            max_tokens=64,
            temperature=0,
            system="Be brief.",
        )
    assert result.content == "Hello from the console."
    assert result.finish_reason == "stop"


@respx.mock
def test_chat_sse_stream(runner: CliRunner, configured_env: str) -> None:
    def _check(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body("Hel", "lo", "!"),
        )

    respx.post(CHAT_URL).mock(side_effect=_check)
    result = runner.invoke(app, ["run", "-t", "none", "--stream", "Count"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "Hello!" in result.output


@respx.mock
def test_chat_stream_json_body_uses_content_type(
    configured_env: str,
) -> None:
    """xllama 1.7.0.0 streamed tool proposals as one JSON completion, not SSE."""
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json=COMPLETION,
        )
    )
    with XllamaClient(BASE_URL) as client:
        pieces = list(client.iter_chat("Ping"))
    assert [piece.content for piece in pieces] == ["Hello from the console."]


def test_sse_parser_errors_when_stream_omits_done() -> None:
    body = sse_body("Hel", "lo", done=False)
    with pytest.raises(StreamTruncatedError, match="data: \\[DONE\\]"):
        list(iter_sse_data(body.splitlines()))


@respx.mock
def test_chat_stream_without_done_is_an_error(runner: CliRunner, configured_env: str) -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body("Hel", "lo", done=False),
        )
    )
    result = runner.invoke(app, ["run", "-t", "none", "--stream", "Count"], catch_exceptions=False)
    assert result.exit_code != 0
    text = cli_output(result)
    assert STREAM_CLOSED_WITHOUT_DONE in text or "data: [DONE]" in text

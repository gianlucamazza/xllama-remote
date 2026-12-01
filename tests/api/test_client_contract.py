# SPDX-License-Identifier: MIT
"""Client contract: 404 kinds, truncated streams, busy retry, framing, endpoints."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from tests.support.sse import CHAT_URL, _chunk, _sse
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.errors import (
    ApiBusyError,
    ApiError,
    ContextLengthError,
    EndpointNotFoundError,
    ModelNotFoundError,
    StreamTruncatedError,
)

ORIGIN = "http://xbox.invalid:11434"
BUSY = {"error": {"message": "busy", "type": "xllama_error"}}
USER = [{"role": "user", "content": "hi"}]


def _no_sleep_policy(enabled: bool = True) -> RetryPolicy:
    clock = iter(float(i) for i in range(1000))
    return RetryPolicy(enabled=enabled, sleep=lambda _s: None, clock=lambda: next(clock))


@respx.mock
def test_route_404_is_endpoint_not_found_not_missing_model() -> None:
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(404, json={"error": {"message": "no such endpoint"}})
    )
    with XllamaClient(BASE_URL) as client, pytest.raises(EndpointNotFoundError, match="/v1"):
        client.list_models()


@respx.mock
def test_model_404_is_model_not_found() -> None:
    body = {"error": {"message": "model 'x' is not on this console; see GET /v1/models"}}
    respx.post(CHAT_URL).mock(return_value=httpx.Response(404, json=body))
    with XllamaClient(BASE_URL) as client, pytest.raises(ModelNotFoundError):
        client.complete(USER, model="x")


@respx.mock
def test_context_length_error_carries_param() -> None:
    body = {
        "error": {
            "message": "prompt too long: the request needs 3000 tokens plus 512 for the reply",
            "type": "xllama_error",
            "code": "context_length_exceeded",
            "param": "tools",
        }
    }
    respx.post(CHAT_URL).mock(return_value=httpx.Response(400, json=body))
    with XllamaClient(BASE_URL) as client, pytest.raises(ContextLengthError) as exc:
        client.complete(USER)
    assert exc.value.param == "tools"


@respx.mock
def test_stream_without_done_is_truncated_with_partial() -> None:
    respx.post(CHAT_URL).mock(return_value=_sse(_chunk({"content": "Hel"})))
    with XllamaClient(BASE_URL) as client, pytest.raises(StreamTruncatedError) as exc:
        list(client.stream(USER))
    assert exc.value.partial == "Hel"
    assert exc.value.exit_code == 5


@respx.mock
def test_stream_final_event_has_finish_and_usage() -> None:
    final = "data: " + json.dumps(
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 8},
        }
    )
    respx.post(CHAT_URL).mock(
        return_value=_sse(_chunk({"content": "ab"}), final + "\n\n", "data: [DONE]\n\n")
    )
    with XllamaClient(BASE_URL) as client:
        events = list(client.stream(USER))
    assert "".join(e.text for e in events) == "ab"
    assert events[-1].finish_reason == "length"
    assert events[-1].usage["completion_tokens"] == 8


@respx.mock
def test_stream_assembles_indexed_tool_call_deltas() -> None:
    respx.post(CHAT_URL).mock(
        return_value=_sse(
            _chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_9",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":'},
                        }
                    ]
                }
            ),
            _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}),
            _chunk({}, finish="tool_calls"),
            "data: [DONE]\n\n",
        )
    )
    with XllamaClient(BASE_URL) as client:
        last = list(client.stream(USER))[-1]
    assert last.finish_reason == "tool_calls"
    assert [(c.id, c.name, c.arguments) for c in last.tool_calls] == [
        ("call_9", "get_weather", '{"city":"Paris"}')
    ]


@respx.mock
def test_busy_is_retried_then_succeeds() -> None:
    ok = {"choices": [{"message": {"role": "assistant", "content": "yo"}, "finish_reason": "stop"}]}
    route = respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(503, json=BUSY),
            httpx.Response(503, json=BUSY),
            httpx.Response(200, json=ok),
        ]
    )
    with XllamaClient(BASE_URL, retry=_no_sleep_policy()) as client:
        assert client.complete(USER).content == "yo"
    assert route.call_count == 3


@respx.mock
def test_busy_without_retry_fails_once() -> None:
    route = respx.post(CHAT_URL).mock(return_value=httpx.Response(503, json=BUSY))
    with (
        XllamaClient(BASE_URL, retry=_no_sleep_policy(enabled=False)) as client,
        pytest.raises(ApiBusyError) as exc,
    ):
        client.complete(USER)
    assert route.call_count == 1
    assert exc.value.exit_code == 4


@respx.mock
def test_request_has_content_length_and_no_transfer_encoding() -> None:
    seen: dict[str, str] = {}

    def _check(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "k"}}]})

    respx.post(CHAT_URL).mock(side_effect=_check)
    with XllamaClient(BASE_URL) as client:
        client.complete(USER, tools=[{"type": "function", "function": {"name": "f"}}])
    assert int(seen["content-length"]) > 0
    assert "transfer-encoding" not in seen


@respx.mock
def test_complete_parses_tool_calls_and_fills_missing_ids() -> None:
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "ls", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }

    def _check(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        assert sent["tool_choice"] == "auto"
        assert sent["tools"][0]["function"]["name"] == "ls"
        return httpx.Response(200, json=body)

    respx.post(CHAT_URL).mock(side_effect=_check)
    with XllamaClient(BASE_URL) as client:
        done = client.complete(
            USER, tools=[{"type": "function", "function": {"name": "ls"}}], tool_choice="auto"
        )
    assert done.content is None
    assert done.tool_calls[0].id == "call_1"
    assert done.as_message()["tool_calls"][0]["function"]["name"] == "ls"


@respx.mock
def test_health_uses_origin_not_v1() -> None:
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    with XllamaClient(BASE_URL) as client:
        assert client.health()["service"] == "xllama"


@respx.mock
def test_pull_streams_ndjson_and_raises_on_error_record() -> None:
    ok = '{"status":"downloading","completed":1,"total":2}\n{"status":"success"}\n'
    respx.post(f"{ORIGIN}/api/pull").mock(
        side_effect=[
            httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=ok),
            httpx.Response(200, content='{"status":"downloading"}\n{"error":"disk full"}\n'),
        ]
    )
    with XllamaClient(BASE_URL) as client:
        assert [r["status"] for r in client.pull("lfm25-350m")] == ["downloading", "success"]
        with pytest.raises(ApiError, match="disk full"):
            list(client.pull("lfm25-350m"))


@respx.mock
def test_other_endpoints_hit_their_paths() -> None:
    respx.post(f"{BASE_URL}/embeddings").mock(
        return_value=httpx.Response(200, json={"data": [{"embedding": [0.1], "index": 0}]})
    )
    respx.post(f"{BASE_URL}/images/generations").mock(
        return_value=httpx.Response(200, json={"data": [{"b64_json": "AA=="}]})
    )
    respx.post(f"{BASE_URL}/preferences").mock(
        return_value=httpx.Response(200, json={"ok": True, "label": "like"})
    )
    respx.get(f"{BASE_URL}/training/status").mock(
        return_value=httpx.Response(200, json={"state": "idle", "usable_samples": 0})
    )
    with XllamaClient(BASE_URL) as client:
        assert client.embed("x", model="embed-bge-m3")["data"][0]["index"] == 0
        assert client.image("cat", steps=1)["data"][0]["b64_json"] == "AA=="
        assert client.preference("like", USER)["ok"] is True
        assert client.training_status()["state"] == "idle"
        with pytest.raises(Exception, match="steps"):
            client.image("cat", steps=9)


@respx.mock
def test_pull_without_success_is_an_error() -> None:
    respx.post(f"{ORIGIN}/api/pull").mock(
        return_value=httpx.Response(200, content='{"status":"downloading"}\n')
    )
    with XllamaClient(BASE_URL) as client, pytest.raises(ApiError, match="before the console"):
        list(client.pull("lfm25-350m"))


def test_missing_ids_count_only_empty_calls() -> None:
    from xllama_remote.api.wire import parse_tool_calls

    calls = parse_tool_calls(
        [
            {"id": "x", "function": {"name": "a", "arguments": "{}"}},
            {"function": {"name": "b", "arguments": "{}"}},
        ]
    )
    assert [c.id for c in calls] == ["x", "call_1"]


@respx.mock
def test_stream_asks_for_usage_and_reads_the_empty_choices_chunk() -> None:
    """OpenAI/vLLM send usage only with stream_options.include_usage, in a last
    chunk whose choices are empty."""
    usage_chunk = "data: " + json.dumps(
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
    )
    route = respx.post(CHAT_URL).mock(
        return_value=_sse(_chunk({"content": "hi"}), usage_chunk + "\n\n", "data: [DONE]\n\n")
    )
    with XllamaClient(BASE_URL) as client:
        events = list(client.stream(USER))
        body = json.loads(route.calls[0].request.content)
        assert body["stream_options"] == {"include_usage": True}
        assert events[-1].usage == {"prompt_tokens": 7, "completion_tokens": 2}
        respx.post(CHAT_URL).mock(
            return_value=httpx.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": "x"}}]}
            )
        )
        client.complete(USER)
        assert "stream_options" not in json.loads(respx.calls.last.request.content)


@respx.mock
def test_usage_details_are_flattened() -> None:
    """OpenAI-style nested details (xllama #595 cached_tokens, #585 reasoning_tokens)."""
    usage = {
        "prompt_tokens": 85,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 69},
        "completion_tokens_details": {"reasoning_tokens": 12},
    }
    msg = {"role": "assistant", "content": "ok"}
    respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200, json={"choices": [{"message": msg, "finish_reason": "stop"}], "usage": usage}
            ),
            _sse(
                "data: "
                + json.dumps(
                    {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": usage,
                    }
                )
                + "\n\n",
                "data: [DONE]\n\n",
            ),
        ]
    )
    with XllamaClient(BASE_URL) as client:
        done = client.complete(USER)
        streamed = list(client.stream(USER))[-1]
    for got in (done.usage, streamed.usage):
        assert got == {
            "prompt_tokens": 85,
            "completion_tokens": 20,
            "cached_tokens": 69,
            "reasoning_tokens": 12,
        }


@respx.mock
def test_completion_reports_effective_retry_after_and_waiting() -> None:
    from xllama_remote.api.client import RequestProgress

    slept: list[float] = []
    policy = _no_sleep_policy()
    policy.sleep = slept.append
    respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(503, json=BUSY),
            httpx.Response(429, headers={"retry-after": "3"}, json=BUSY),
            _sse(_chunk({"content": "ok"}), "data: [DONE]\n\n"),
        ]
    )
    progress: list[RequestProgress] = []
    with XllamaClient(BASE_URL, retry=policy) as client:
        assert next(iter(client.stream(USER, on_progress=progress.append))).text == "ok"
    assert [item.phase for item in progress] == [
        "sending",
        "retry",
        "sending",
        "retry",
        "sending",
        "waiting",
        "receiving",
    ]
    assert [item.status_code for item in progress if item.phase == "retry"] == [503, 429]
    assert [item.delay for item in progress if item.phase == "retry"] == slept
    assert slept[-1] == 3


@respx.mock
def test_stream_completion_accepts_json_with_reasoning_and_usage() -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "effective-model",
                "choices": [
                    {
                        "message": {"content": "answer", "reasoning_content": "thought"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 3},
            },
        )
    )
    from xllama_remote.api.wire import StreamEvent

    deltas: list[StreamEvent] = []
    with XllamaClient(BASE_URL) as client:
        result = client.stream_completion(USER, on_delta=deltas.append)
    assert result.content == "answer" and result.reasoning == "thought"
    assert result.finish_reason == "stop" and result.usage == {"completion_tokens": 3}
    assert result.model == "effective-model"
    assert len(deltas) == 1 and deltas[0].reasoning == "thought"


class _CutStream(httpx.SyncByteStream):
    """SSE bytes, then a read timeout (a server that stalls mid-reply)."""

    def __init__(self, *frames: str) -> None:
        self.frames = frames

    def __iter__(self):
        for frame in self.frames:
            yield frame.encode()
        raise httpx.ReadTimeout("stalled")


def _stalled(*frames: str) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutStream(*frames)
    )


@respx.mock
def test_a_read_timeout_mid_stream_keeps_the_partial_reply() -> None:
    respx.post(CHAT_URL).mock(return_value=_stalled(_chunk({"content": "Hel"})))
    with XllamaClient(BASE_URL) as client, pytest.raises(StreamTruncatedError) as exc:
        list(client.stream(USER))
    assert exc.value.partial == "Hel"


@respx.mock
def test_a_read_timeout_before_any_text_is_a_timeout() -> None:
    respx.post(CHAT_URL).mock(return_value=_stalled(": keepalive\n\n"))
    with XllamaClient(BASE_URL) as client, pytest.raises(ApiError, match="timed out"):
        list(client.stream(USER))


@respx.mock
def test_sse_keepalive_comments_are_ignored() -> None:
    """xllama #588 sends ': keepalive' during a long prefill."""
    respx.post(CHAT_URL).mock(
        return_value=_sse(": keepalive\n\n", _chunk({"content": "ok"}), "data: [DONE]\n\n")
    )
    with XllamaClient(BASE_URL) as client:
        assert "".join(e.text for e in client.stream(USER)) == "ok"


@respx.mock
def test_complete_streams_where_xllama_streams_every_reply() -> None:
    """A JSON reply sends nothing until the end: past timeout_s the client gives
    up while the console keeps generating. A stream has keepalives, and leaving
    it frees the slot (xllama: an SSE write failure aborts the decode)."""
    route = respx.post(CHAT_URL).mock(
        return_value=_sse(
            _chunk({"content": "hi"}),
            "data: "
            + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            + "\n\n",
            "data: [DONE]\n\n",
        )
    )
    health = respx.get(f"{ORIGIN}/health")
    health.mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "service": "xllama", "capabilities": {"tools_stream": True}}
        )
    )
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        done = client.complete(USER, max_tokens=8)
    assert json.loads(route.calls[0].request.content)["stream"] is True
    assert done.content == "hi" and done.finish_reason == "stop"


@respx.mock
def test_complete_stays_json_elsewhere() -> None:
    msg = {"role": "assistant", "content": "x"}
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": msg}]})
    )
    health = respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"capabilities": {"tools_stream": False}})
    )
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        client.complete(USER)
    with XllamaClient(BASE_URL) as client:  # not xllama: its /health is not asked
        client.complete(USER)
    assert all(json.loads(c.request.content)["stream"] is False for c in route.calls)
    assert health.call_count == 1


@respx.mock
def test_streamed_complete_returns_what_the_json_reply_would() -> None:
    """The evals and the agent read usage details, finish_reason, reasoning and
    tool calls from complete(): streaming it on xllama must not change them."""
    usage = {
        "prompt_tokens": 85,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 69},
        "completion_tokens_details": {"reasoning_tokens": 12},
    }
    call = {
        "id": "call_9",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
    }
    message = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Read it first.",
        "tool_calls": [call],
    }
    as_json = httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": usage}
    )
    as_sse = _sse(
        _chunk({"reasoning_content": "Read it first."}),
        _chunk({"tool_calls": [{"index": 0, **call}]}),
        "data: "
        + json.dumps(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": usage}
        )
        + "\n\n",
        "data: [DONE]\n\n",
    )
    respx.post(CHAT_URL).mock(side_effect=[as_json, as_sse])
    streams = iter([False, True])
    respx.get(f"{ORIGIN}/health").mock(
        side_effect=lambda _r: httpx.Response(
            200, json={"capabilities": {"tools_stream": next(streams)}}
        )
    )
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        plain = client.complete(USER)
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        streamed = client.complete(USER)
    assert [
        json.loads(c.request.content)["stream"] for c in respx.calls if c.request.method == "POST"
    ] == [False, True]
    for done in (plain, streamed):
        assert done.finish_reason == "tool_calls"
        assert done.reasoning == "Read it first."
        assert [(c.id, c.name, c.arguments) for c in done.tool_calls] == [
            ("call_9", "read_file", '{"path": "notes.txt"}')
        ]
    assert streamed.usage == plain.usage
    assert plain.usage["cached_tokens"] == 69 and plain.usage["reasoning_tokens"] == 12


@respx.mock
def test_training_status_passes_the_result_through() -> None:
    """xllama #896: a retention gate's readings and refusal come inside
    ``result`` as the job wrote it; the client changes nothing."""
    result = {
        "error": "retention: the trained model drifted from the base (2.1 > 1.5 nats/token)",
        "retention_loss_base": 0.9,
        "retention_loss_trained": 2.1,
    }
    respx.get(f"{BASE_URL}/training/status").mock(
        return_value=httpx.Response(
            200, json={"state": "fail", "usable_samples": 12, "result": result}
        )
    )
    with XllamaClient(BASE_URL) as client:
        body = client.training_status()
    assert body["state"] == "fail" and body["result"] == result


@respx.mock
def test_catalog_reads_the_consoles_downloadable_catalogue() -> None:
    """xllama 1.11 GET /api/catalog: only when /health reports capabilities.catalog."""
    origin = BASE_URL.removesuffix("/v1")
    health = respx.get(f"{origin}/health").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "service": "xllama", "capabilities": {"catalog": True}}
        )
    )
    respx.get(f"{origin}/api/catalog").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "lfm25-1.2b-instruct",
                        "display": "LFM2.5 1.2B Instruct (GGUF · GPU · balanced · QAD)",
                        "kind": "gguf",
                        "role": "",
                        "n_ctx": 2048,
                        "size_bytes": 695766084,
                        "installed": False,
                        "pullable": True,
                        "capabilities": {"reasoning": False, "embedding": False},
                    },
                    {"id": "embed-bge-m3", "role": "embedding", "installed": True},
                    {"display": "no id"},
                ],
            },
        )
    )
    with XllamaClient(BASE_URL) as client:
        items = client.catalog()
    assert items is not None and [i.id for i in items] == ["lfm25-1.2b-instruct", "embed-bge-m3"]
    first, embedder = items
    assert first.size_bytes == 695766084 and first.pullable and not first.installed and first.chat
    assert embedder.installed and not embedder.chat and not embedder.pullable
    health.mock(return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"}))
    with XllamaClient(BASE_URL) as client:
        assert client.catalog() is None  # an older console: the route does not exist

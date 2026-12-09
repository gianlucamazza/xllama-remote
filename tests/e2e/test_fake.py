# SPDX-License-Identifier: MIT
"""The fake xllama keeps the parts of the contract the e2e tests rely on."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from tests.fakes.xllama import FakeXllama
from xllama_remote.api.audio import wav_bytes
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.errors import (
    ApiBusyError,
    ApiError,
    EndpointNotFoundError,
    ModelNotFoundError,
)
from xllama_remote.api.sampling import accepted_from_health
from xllama_remote.harness.agent import Agent, Protocol
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import get_tools

USER = [{"role": "user", "content": "ciao"}]
NO_RETRY = RetryPolicy(enabled=False)


def test_a_second_request_while_one_runs_is_busy() -> None:
    with FakeXllama(keepalive_s=0.1) as fake:
        client = XllamaClient(fake.url, retry=NO_RETRY)
        slow = client.stream([{"role": "user", "content": "[slow] x"}])
        first = next(slow)  # the role delta: the slot is now held
        assert first is not None
        with pytest.raises(ApiBusyError):
            XllamaClient(fake.url, retry=NO_RETRY).complete(USER)
        slow.close()
        assert fake.busy == 1 and fake.peak == 1


def test_errors_take_the_consoles_shapes() -> None:
    with FakeXllama() as fake:
        client = XllamaClient(fake.url, retry=NO_RETRY)
        with pytest.raises(ModelNotFoundError):
            client.complete(USER, model="nope")
        with pytest.raises(EndpointNotFoundError):
            client.get_json("nope")
        with pytest.raises(ApiError, match="fake generation failure"):
            list(client.stream([{"role": "user", "content": "[error]"}]))


def test_a_chunked_body_is_refused_and_every_response_closes() -> None:
    with FakeXllama() as fake:
        body = iter([b'{"messages": []}'])
        reply = httpx.post(fake.url + "/chat/completions", content=body, trust_env=False)
        assert reply.status_code == 411
        assert reply.headers["connection"] == "close"


def test_a_tool_proposal_carries_content_and_calls_in_one_delta() -> None:
    tools = [{"type": "function", "function": {"name": "run_shell", "parameters": {}}}]
    with FakeXllama() as fake:
        events = list(
            XllamaClient(fake.url).stream([{"role": "user", "content": "[shell ls]"}], tools=tools)
        )
        assert "".join(e.text for e in events) == "Let me use a tool."
        assert events[-1].finish_reason == "tool_calls"
        assert events[-1].tool_calls[0].name == "run_shell"


def test_health_lists_the_sampling_fields() -> None:
    with FakeXllama() as fake:
        health = XllamaClient(fake.url).health()
        assert accepted_from_health(health) and "top_k" in (accepted_from_health(health) or ())


def test_reuse_needs_the_previous_prompt_and_reply_repeated() -> None:
    with FakeXllama() as fake:
        client = XllamaClient(fake.url)
        first = client.complete(USER)
        reply = {"role": "assistant", "content": first.content}
        follow = client.complete([*USER, reply, {"role": "user", "content": "e poi?"}])
        assert follow.usage["cached_tokens"] > 0
        other = client.complete([{"role": "user", "content": "un'altra conversazione"}])
        assert other.usage["cached_tokens"] == 0


def test_stop_without_start_returns() -> None:
    fake = FakeXllama()
    started = time.monotonic()
    done = threading.Thread(target=fake.stop)
    done.start()
    done.join(5)
    assert not done.is_alive() and time.monotonic() - started < 5
    with pytest.raises(OSError):
        socket.create_connection(fake.address, timeout=1)


# -- the turn protocol over real sockets (ADR 0003) ---------------------------


def _protocol_agent(fake: FakeXllama, root: Path, protocol: Protocol, *, stream: bool) -> Agent:
    from xllama_remote.harness import models

    client = XllamaClient(fake.url, retry=NO_RETRY)
    entry = next(e for e in client.get_json("models")["data"] if e["id"] == fake.models[0])
    profile = models.resolve(fake.models[0], backend="xllama", entry=entry, overrides={})
    agent = Agent(
        client,
        tools=get_tools("read"),
        permissions=Permissions(cwd=root),
        model=fake.models[0],
        profile=profile,
        protocol=protocol,
    )
    if stream:
        agent.on_delta = lambda _event: None
    return agent


@pytest.mark.parametrize("stream", [True, False])
def test_the_protocol_ends_on_finish_over_sse_and_json(tmp_path: Path, stream: bool) -> None:
    (tmp_path / "notes.txt").write_text("hello\n")
    with FakeXllama() as fake:
        result = _protocol_agent(fake, tmp_path, "after-call", stream=stream).run(
            "[read notes.txt]"
        )
        choices = [body.get("tool_choice") for body in fake.requests]
    assert result.stopped == "done" and result.final.startswith("done: ")
    assert choices == ["auto", "required"]
    assert result.new_messages[-1] == {"role": "assistant", "content": result.final}


@pytest.mark.parametrize(
    ("task", "stopped"),
    [("[ask Which one?]", "asked"), ("[invalid]", "invalid_reply"), ("[length]", "truncated")],
)
def test_the_protocols_other_endings(tmp_path: Path, task: str, stopped: str) -> None:
    with FakeXllama() as fake:
        result = _protocol_agent(fake, tmp_path, "required", stream=True).run(task)
    assert result.stopped == stopped
    if stopped == "asked":
        assert result.final == "Which one?"


def test_finish_beside_a_call_is_answered_with_an_error(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello\n")
    with FakeXllama() as fake:
        result = _protocol_agent(fake, tmp_path, "required", stream=True).run("[both]")
        sent = fake.requests[1]["messages"]
    tools = [m["content"] for m in sent if m["role"] == "tool"]
    assert tools[1] == "error: finish must be the only call in its reply"  # sent back
    saved = [m for m in result.new_messages if m["role"] == "tool"]
    assert len(saved) == 1  # the read_file result; the control call is never saved
    assert result.stopped == "done"  # the next reply, after the tool result, is a finish


def test_models_carry_their_origin_and_a_trained_models_base() -> None:
    """xllama #1072, as the fake lists it: ``origin`` on every entry."""
    trained = {"base": "lfm25-350m", "base_source": "catalogue", "samples": 3}
    with FakeXllama(models=("m", "personalized"), trained={"personalized": trained}) as fake:
        listed = {m.id: m for m in XllamaClient(fake.url).list_models()}
    assert listed["m"].origin == "catalogue" and listed["m"].trained is None
    assert listed["personalized"].is_trained
    assert listed["personalized"].trained is not None
    assert listed["personalized"].trained.base == "lfm25-350m"


def test_a_transcription_uploads_the_wav_and_maps_the_consoles_errors() -> None:
    with FakeXllama() as fake:
        client = XllamaClient(fake.url, retry=NO_RETRY)
        clip = wav_bytes(b"\0\0" * 16_000 * 2)
        text = client.transcribe(clip, model="fake-whisper", language="it", prompt="xlr")
        assert text == "heard 2.0 s in it"  # stripped of Whisper's leading space
        assert fake.transcriptions == [
            {"model": "fake-whisper", "response_format": "json", "language": "it", "prompt": "xlr"}
        ]
        with pytest.raises(ApiError) as wrong_model:
            client.transcribe(clip, model="fake-chat")
        assert wrong_model.value.status_code == 400 and wrong_model.value.param == "model"
        with pytest.raises(ApiError) as not_wav:
            client.transcribe(b"ID3 mp3", model="fake-whisper")
        assert not_wav.value.code == "unsupported_audio_format"

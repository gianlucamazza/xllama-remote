# SPDX-License-Identifier: MIT
"""A /health that failed once is read again: one timeout must not turn the
server's capabilities off for the life of a client (the daemon keeps one)."""

from __future__ import annotations

import threading

import httpx
import pytest

from tests.conftest import BASE_URL
from xllama_remote.api import client as client_mod
from xllama_remote.api.client import XllamaClient, origin_of

HEALTH = {"status": "ok", "service": "xllama", "capabilities": {"tools_stream": True}}


def _client(answers: list[httpx.Response | Exception]) -> tuple[XllamaClient, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{origin_of(BASE_URL)}/health"
        calls.append(1)
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    transport = httpx.MockTransport(handler)
    return XllamaClient(BASE_URL, transport=transport, negotiate_sampling=True), calls


def test_a_failed_health_is_read_again_after_the_retry_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr(client_mod.time, "monotonic", lambda: now[0])
    client, calls = _client([httpx.ReadTimeout("slow"), httpx.Response(200, json=HEALTH)])
    assert client.server_info() == {}
    assert not client.streams_replies()
    assert len(calls) == 1
    now[0] += client_mod.HEALTH_RETRY_S - 1
    assert client.server_info() == {}  # not hammered while the console is away
    assert len(calls) == 1
    now[0] += 2
    assert client.server_info() == HEALTH
    assert client.streams_replies()
    client.server_info()
    assert len(calls) == 2  # a success is kept


def test_threads_share_one_read() -> None:
    gate = threading.Event()
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        gate.wait(5)
        return httpx.Response(200, json=HEALTH)

    client = XllamaClient(BASE_URL, transport=httpx.MockTransport(handler))
    seen: list[dict[str, object]] = []
    workers = [threading.Thread(target=lambda: seen.append(client.server_info())) for _ in range(4)]
    for w in workers:
        w.start()
    gate.set()
    for w in workers:
        w.join(5)
    assert seen == [HEALTH] * 4
    assert len(calls) == 1

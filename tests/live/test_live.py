# SPDX-License-Identifier: MIT
"""Live contract tests against a real console.

Skipped unless ``XLR_LIVE_BASE_URL`` is set, e.g.::

    XLR_LIVE_BASE_URL=http://$XBOX_IP:11434/v1 uv run pytest tests/live -v

Keep xllama in the foreground with the LAN API on, and nothing else using
the console: these tests occupy the single inference slot.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import httpx
import pytest

from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.errors import ApiBusyError
from xllama_remote.api.sampling import Sampling
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.cancel import CancelToken
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.tools import get_tools

BASE = os.environ.get("XLR_LIVE_BASE_URL", "")
MODEL = os.environ.get("XLR_LIVE_MODEL", "lfm25-350m")
TOOLS_MODEL = os.environ.get("XLR_LIVE_TOOLS_MODEL", MODEL)

pytestmark = pytest.mark.skipif(not BASE, reason="set XLR_LIVE_BASE_URL to run live tests")

NO_RETRY = RetryPolicy(enabled=False)
USER = [{"role": "user", "content": "Reply with one word: hello."}]


@pytest.fixture
def client() -> XllamaClient:
    return XllamaClient(BASE, retry=RetryPolicy(budget_s=60))


def test_health_and_models(client: XllamaClient) -> None:
    health = client.health()
    assert health["status"] == "ok" and health["service"] == "xllama"
    if health.get("capabilities", {}).get("catalog"):
        assert client.catalog()
    models = client.list_models()
    assert models, "no servable models on the console"
    assert sum(m.active for m in models) <= 1


def test_chat_json_and_stream(client: XllamaClient) -> None:
    done = client.complete(USER, model=MODEL, max_tokens=8, sampling=Sampling(temperature=0))
    assert done.content and done.finish_reason in {"stop", "length"}
    assert done.usage.get("completion_tokens", 0) >= 1
    events = list(client.stream(USER, model=MODEL, max_tokens=8, sampling=Sampling(temperature=0)))
    assert "".join(e.text for e in events).strip()
    assert events[-1].finish_reason in {"stop", "length"}  # [DONE] seen, else truncated


def test_excess_requests_are_busy_while_streaming() -> None:
    started = threading.Event()
    cancel = CancelToken()
    timeout = httpx.Timeout(25, connect=5)
    long_ask = [{"role": "user", "content": "Count from 1 to 200, one number per line."}]

    def hold() -> None:
        with XllamaClient(BASE, retry=NO_RETRY, timeout=timeout) as c:
            for _ in c.stream(long_ask, model=MODEL, max_tokens=256, check=cancel.check):
                started.set()

    # Current consoles queue up to three waiters. Older ones reject immediately.
    def contender() -> str:
        with XllamaClient(BASE, retry=NO_RETRY, timeout=timeout) as other:
            try:
                reply = other.complete(USER, model=MODEL, max_tokens=4, check=cancel.check)
            except ApiBusyError:
                return "busy"
            assert reply.finish_reason in {"stop", "length"}
            return "admitted"

    with ThreadPoolExecutor(max_workers=5) as pool:
        stream = pool.submit(hold)
        try:
            assert started.wait(30)
            requests = [pool.submit(contender) for _ in range(4)]
            _, pending = wait([stream, *requests], timeout=55)
            assert not pending, "console admission did not finish"
            stream.result()
            outcomes = [request.result() for request in requests]
        finally:
            # Stop on the next SSE line, including keepalives, before pool shutdown.
            cancel.cancel()
    assert "busy" in outcomes


def test_agent_round_trip(tmp_path: Path, client: XllamaClient) -> None:
    (tmp_path / "secret-number.txt").write_text("The secret number is 7341.\n")
    agent = Agent(
        client,
        tools=get_tools("read"),
        permissions=Permissions(cwd=tmp_path),
        model=TOOLS_MODEL,
        max_steps=4,
        sampling=Sampling(temperature=0),
    )
    result = agent.run("Read secret-number.txt and tell me the secret number.")
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert tool_msgs, f"model proposed no tool call: {result.final!r}"
    assert result.stopped in {"done", "max_steps", "doom_loop"}
    print(f"\nagent ({TOOLS_MODEL}): {result.stopped} in {result.steps} steps → {result.final!r}")

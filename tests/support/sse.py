"""SSE frames and the chat URL the tests' fake backends answer on."""

from __future__ import annotations

import json

import httpx

from tests.conftest import BASE_URL

ORIGIN = "http://xbox.invalid:11434"
CHAT_URL = f"{BASE_URL}/chat/completions"
BUSY = {"error": {"message": "busy", "type": "xllama_error"}}
USER = [{"role": "user", "content": "hi"}]


CHAT_URL = f"{BASE_URL}/chat/completions"


def _chunk(delta: dict[str, object], finish: str | None = None) -> str:
    choice: dict[str, object] = {"index": 0, "delta": delta}
    if finish:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"object": "chat.completion.chunk", "choices": [choice]}) + "\n\n"


def _sse(*frames: str) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content="".join(frames)
    )

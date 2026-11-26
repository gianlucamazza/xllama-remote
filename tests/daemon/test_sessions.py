# SPDX-License-Identifier: MIT
"""Sessions and turns over the daemon's HTTP API (#41), against a scripted console."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient  # noqa: E402

from tests.api.test_client_contract import _chunk, _sse  # noqa: E402
from tests.conftest import BASE_URL  # noqa: E402
from xllama_remote.api.client import XllamaClient  # noqa: E402
from xllama_remote.daemon import app as app_mod  # noqa: E402
from xllama_remote.daemon.service import Service  # noqa: E402
from xllama_remote.harness.agent import Agent  # noqa: E402
from xllama_remote.harness.permissions import Permissions  # noqa: E402
from xllama_remote.harness.runtime import ConversationState, SessionRuntime  # noqa: E402
from xllama_remote.harness.sessions import Session, SessionStore  # noqa: E402
from xllama_remote.harness.tools import get_tools  # noqa: E402

PORT = 8434
TOKEN = "t" * 43
Handler = Callable[[httpx.Request], httpx.Response]


def _reply(text: str) -> httpx.Response:
    return _sse(_chunk({"content": text}, finish="stop"), "data: [DONE]\n\n")


class Console:
    """A scripted console; ``gate`` holds a reply until the test releases it."""

    def __init__(self, handler: Handler | None = None) -> None:
        self.handler = handler or (lambda _r: _reply("hello"))
        self.gate: threading.Event | None = None
        self.requests: list[dict[str, Any]] = []
        self.entered = threading.Event()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        return self.handler(request)


def _setup(
    tmp_path: Path, console: Console, *, trusted: bool = True
) -> tuple[TestClient, Service, SessionStore, list[list[str]]]:
    store = SessionStore(tmp_path / "sessions")
    client = XllamaClient(BASE_URL, transport=httpx.MockTransport(console))
    closed: list[str] = []

    def open_runtime(
        session: Session,
    ) -> tuple[SessionRuntime[ConversationState], Callable[[], None]]:
        cwd = Path(session.cwd) if session.cwd else None

        def factory(s: ConversationState) -> Agent:
            return Agent(
                client,
                tools=get_tools(s.tools),
                permissions=Permissions(cwd or tmp_path),
                model=s.model,
            )

        state = ConversationState(model="m", tools=session.tools or "none", cwd=cwd)
        runtime = SessionRuntime(client, state, session=session, agent_factory=factory)
        return runtime, lambda: closed.append(session.id)

    published: list[list[str]] = []
    service = Service(store, open_runtime, trusted=lambda _p: trusted, on_open=published.append)
    asgi = app_mod.build(
        token=TOKEN,
        bind="127.0.0.1",
        port=PORT,
        allowed_hosts=app_mod.loopback_hosts(PORT),
        service=service,
    )
    http = TestClient(
        asgi,
        base_url=f"http://127.0.0.1:{PORT}",
        headers={"authorization": f"Bearer {TOKEN}"},
    )
    return http, service, store, published


def _events(http: TestClient, sid: str, **headers: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    with http.stream("GET", f"/v1/sessions/{sid}/events", headers=headers) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        event_id = ""
        for line in response.iter_lines():
            if line.startswith("id: "):
                event_id = line[4:]
            elif line.startswith("data: "):
                out.append((event_id, json.loads(line[6:])))
    return out


def _wait_idle(service: Service, sid: str) -> None:
    for _ in range(200):
        current = service.sessions.get(sid)
        if current is None or not current.running:
            return
        time.sleep(0.01)
    raise AssertionError("turn did not end")


def test_create_list_read_and_delete(tmp_path: Path) -> None:
    http, _, store, _ = _setup(tmp_path, Console())
    created = http.post("/v1/sessions", json={"tools": "none"})
    assert created.status_code == 201
    sid = created.json()["id"]
    assert [s["id"] for s in http.get("/v1/sessions").json()["sessions"]] == [sid]
    one = http.get(f"/v1/sessions/{sid}").json()
    assert one["messages"] == [] and one["turn"] is None and one["tools"] == "none"
    assert http.get("/v1/sessions/nope").status_code == 404
    assert http.delete(f"/v1/sessions/{sid}").status_code == 204
    assert store.list() == []
    assert http.delete(f"/v1/sessions/{sid}").json()["error"]["code"] == "not_found"


def test_a_tool_session_needs_a_trusted_absolute_folder(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console(), trusted=False)
    assert http.post("/v1/sessions", json={"tools": "read"}).status_code == 400
    relative = http.post("/v1/sessions", json={"tools": "read", "cwd": "."})
    assert "absolute" in relative.json()["error"]["message"]
    untrusted = http.post("/v1/sessions", json={"tools": "read", "cwd": str(tmp_path)})
    assert "not a trusted folder" in untrusted.json()["error"]["message"]
    assert http.post("/v1/sessions", json={"tools": "nope"}).status_code == 400
    assert http.post("/v1/sessions", content=b"[1]").status_code == 400


def test_a_turn_streams_its_events_and_is_saved(tmp_path: Path) -> None:
    console = Console(
        lambda _r: _sse(
            _chunk({"content": "Ciao"}),
            _chunk({"content": " mondo"}, finish="stop"),
            "data: [DONE]\n\n",
        )
    )
    http, service, store, published = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    posted = http.post(f"/v1/sessions/{sid}/messages", json={"content": "ciao"})
    assert posted.status_code == 202 and posted.json() == {
        "turn": 1,
        "events": f"/v1/sessions/{sid}/events",
    }
    events = _events(http, sid)
    kinds = [e["type"] for _, e in events]
    assert kinds == ["turn", "text", "text", "done"]
    assert [i for i, _ in events] == ["1-0", "1-1", "1-2", "1-3"]
    assert events[-1][1]["final"] == "Ciao mondo"
    assert store.load(sid).messages[-1] == {"role": "assistant", "content": "Ciao mondo"}
    assert published == [[sid]]  # the state file lists the open session
    assert http.get(f"/v1/sessions/{sid}").json()["turn"] == {"number": 1, "running": False}
    # Replay from Last-Event-ID: only what came after it.
    again = _events(http, sid, **{"last-event-id": "1-1"})
    assert [i for i, _ in again] == ["1-2", "1-3"]
    stale = _events(http, sid, **{"last-event-id": "0-5"})  # another turn: from the start
    assert [i for i, _ in stale][0] == "1-0"
    _wait_idle(service, sid)


def test_events_before_any_turn_end_at_once(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert _events(http, sid) == []
    assert http.get("/v1/sessions/nope/events").status_code == 404


def test_one_turn_at_a_time_per_session_and_in_the_process(tmp_path: Path) -> None:
    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console)
    first = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{first}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5)
    same = http.post(f"/v1/sessions/{first}/messages", json={"content": "b"})
    assert same.status_code == 409 and same.json()["error"]["code"] == "turn_running"
    other = http.post(f"/v1/sessions/{second}/messages", json={"content": "c"})
    assert other.status_code == 503 and other.headers["retry-after"] == "2"
    assert other.json()["error"] == {
        "code": "busy",
        "message": other.json()["error"]["message"],
        "busy_session": first,
    }
    deleting = http.delete(f"/v1/sessions/{first}")
    assert deleting.status_code == 409
    console.gate.set()
    _wait_idle(service, first)
    assert len(console.requests) == 1  # never a second console request in flight
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "c"}).status_code == 202
    _wait_idle(service, second)


def test_an_empty_or_huge_message_is_refused(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    for body in ({}, {"content": "  "}, {"content": 3}):
        assert http.post(f"/v1/sessions/{sid}/messages", json=body).status_code == 400
    big = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x" * 300_000})
    assert big.status_code == 400  # the 200 000-character message limit
    assert http.post(f"/v1/sessions/{sid}/messages", content=b"x" * 1_000_001).status_code == 400


def _slow_stream(stop: threading.Event) -> httpx.Response:
    def body() -> Iterator[bytes]:
        yield _chunk({"content": "partial"}).encode()
        while not stop.wait(0.02):  # a long prefill: keepalives only
            yield b": keepalive\n\n"
        yield _chunk({"content": "late"}, finish="stop").encode() + b"data: [DONE]\n\n"

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())


def test_cancel_stops_at_the_next_line_and_saves_nothing(tmp_path: Path) -> None:
    stop = threading.Event()
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{sid}/cancel").status_code == 409  # nothing running
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    for _ in range(200):
        log = service.log_of(sid)
        if log and any(e["type"] == "text" for e in log.events):
            break
        time.sleep(0.01)
    assert http.post(f"/v1/sessions/{sid}/cancel").status_code == 202
    _wait_idle(service, sid)
    stop.set()
    kinds = [e["type"] for _, e in _events(http, sid)]
    assert kinds[-1] == "cancelled" and "done" not in kinds
    assert store.load(sid).messages == []
    assert service.busy is None


def test_an_agent_turn_runs_tools_and_denies_what_needs_asking(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("42\n")
    replies = iter(
        [
            _sse(
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps({"path": "x.txt", "content": "no"}),
                                },
                            }
                        ]
                    },
                    finish="tool_calls",
                ),
                "data: [DONE]\n\n",
            ),
            _reply("could not write"),
        ]
    )
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: next(replies)))
    sid = http.post("/v1/sessions", json={"tools": "edit", "cwd": str(work)}).json()["id"]
    assert store.load(sid).cwd == str(work.resolve())
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "write x.txt"})
    events = [e for _, e in _events(http, sid)]
    kinds = [e["type"] for e in events]
    assert "denied" in kinds and kinds[-1] == "done"
    assert not (work / "x.txt").exists()
    tool = [m for m in store.load(sid).messages if m["role"] == "tool"][0]
    assert "no interactive terminal" in tool["content"]
    _wait_idle(service, sid)


def test_a_failed_turn_reports_an_error_and_frees_the_slot(tmp_path: Path) -> None:
    bad = Console(lambda _r: httpx.Response(400, json={"error": {"message": "nope"}}))
    http, service, store, _ = _setup(tmp_path, bad)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    events = [e for _, e in _events(http, sid)]
    assert events[-1]["type"] == "error" and "nope" in events[-1]["message"]
    _wait_idle(service, sid)
    assert service.busy is None and store.load(sid).messages == []


def test_shutdown_cancels_running_turns_and_closes_sessions(tmp_path: Path) -> None:
    stop = threading.Event()
    http, service, store, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    for _ in range(200):
        log = service.log_of(sid)
        if log and log.events:
            break
        time.sleep(0.01)
    service.shutdown(timeout=5)
    stop.set()
    assert service.sessions == {} and store.load(sid).messages == []


def test_a_session_list_from_another_process_still_works(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    _events(http, sid)
    _wait_idle(service, sid)
    # What `xlr sessions ls` does, without the daemon and without its lock.
    listed = SessionStore(tmp_path / "sessions").list()
    assert [(s.id, s.messages) for s in listed] == [(sid, 3)]  # environment, user, reply


def test_endpoints_need_the_token(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    assert http.get("/v1/sessions", headers={"authorization": ""}).status_code == 401

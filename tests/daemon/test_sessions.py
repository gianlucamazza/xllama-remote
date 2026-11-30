# SPDX-License-Identifier: MIT
"""Sessions and turns over the daemon's HTTP API (#41), against a scripted console."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient  # noqa: E402

from tests.api.test_client_contract import _chunk, _sse  # noqa: E402
from tests.conftest import BASE_URL  # noqa: E402
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.wire import ModelInfo
from xllama_remote.daemon import app as app_mod  # noqa: E402
from xllama_remote.daemon.service import Service  # noqa: E402
from xllama_remote.harness import model_choice  # noqa: E402
from xllama_remote.harness.agent import Agent  # noqa: E402
from xllama_remote.harness.hooks import HookSpec  # noqa: E402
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
    tmp_path: Path,
    console: Console,
    *,
    trusted: bool | Callable[[Path], bool] = True,
    on_open_runtime: Callable[[Session], None] | None = None,
    models: Sequence[ModelInfo] | None = None,
    hooks: list[HookSpec] | None = None,
    backend_kind: str = "openai",
) -> tuple[TestClient, Service, SessionStore, list[list[str]]]:
    """``models``: what the backend lists, wired as ``xlr daemon start`` does
    (the runtimes' switch checks and ``GET /v1/models``); None lists nothing."""
    store = SessionStore(tmp_path / "sessions")
    client = XllamaClient(BASE_URL, transport=httpx.MockTransport(console))
    closed: list[str] = []

    def open_runtime(
        session: Session,
    ) -> tuple[SessionRuntime[ConversationState], Callable[[], None]]:
        if on_open_runtime is not None:
            on_open_runtime(session)
        cwd = Path(session.cwd) if session.cwd else None

        def factory(s: ConversationState) -> Agent:
            return Agent(
                client,
                tools=get_tools(s.tools),
                permissions=Permissions(cwd or tmp_path),
                model=s.model,
                hooks=hooks,
            )

        state = ConversationState(model="m", tools=session.tools or "none", cwd=cwd)
        runtime = SessionRuntime(client, state, session=session, agent_factory=factory)
        if models is not None:
            runtime.list_models = lambda: list(models)
        runtime.backend_kind = backend_kind
        return runtime, lambda: closed.append(session.id)

    published: list[list[str]] = []
    check = trusted if callable(trusted) else (lambda _p: trusted)
    service = Service(
        store,
        open_runtime,
        trusted=check,
        on_open=published.append,
        model_choices=(
            None if models is None else lambda: model_choice.choices(list(models), backend_kind)
        ),
    )
    client.compute_gate = service.gate.hold  # as `xlr daemon start` wires it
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


def _wait_idle(service: Service, sid: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout  # generous: CI and busy hosts are slow
    while time.monotonic() < deadline:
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
    epoch = service.epoch
    assert [i for i, _ in events] == [f"{epoch}.1-{n}" for n in range(4)]
    assert events[-1][1]["final"] == "Ciao mondo"
    assert store.load(sid).messages[-1] == {"role": "assistant", "content": "Ciao mondo"}
    assert published == [[sid]]  # the state file lists the open session
    assert http.get(f"/v1/sessions/{sid}").json()["turn"] == {"number": 1, "running": False}
    # Replay from Last-Event-ID: only what came after it.
    again = _events(http, sid, **{"last-event-id": f"{epoch}.1-1"})
    assert [i for i, _ in again] == [f"{epoch}.1-2", f"{epoch}.1-3"]
    # Another turn, or an id from before a restart (same turn number): all of it.
    for stale in (f"{epoch}.0-5", "abcdef.1-1", "1-1", "junk"):
        replay = _events(http, sid, **{"last-event-id": stale})
        assert replay[0][0] == f"{epoch}.1-0"
    _wait_idle(service, sid)


def test_events_before_any_turn_end_at_once(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert _events(http, sid) == []
    assert http.get("/v1/sessions/nope/events").status_code == 404


def test_a_turn_waits_for_its_own_warm_up_and_others_are_told_busy(tmp_path: Path) -> None:
    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console, backend_kind="xllama")
    first = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    second = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    assert http.post(f"/v1/sessions/{first}/warm").status_code == 202
    assert console.entered.wait(5) and service.busy == first  # the warm-up holds the slot
    other = http.post(f"/v1/sessions/{second}/messages", json={"content": "c"})
    assert other.status_code == 503 and other.json()["error"]["busy_session"] == first
    own = http.post(f"/v1/sessions/{first}/messages", json={"content": "a"})
    assert own.status_code == 202  # queued behind its warm-up, not refused
    console.gate.set()
    _wait_idle(service, first)
    warm, turn = console.requests
    assert warm["max_tokens"] == 1 and warm["stream"] is False
    assert warm["messages"] == turn["messages"][:-1]
    assert turn["messages"][-1] == {"role": "user", "content": "a"}
    # Skipped while another request holds the console: nothing is queued for it.
    console.gate = threading.Event()
    console.entered.clear()
    assert http.post(f"/v1/sessions/{second}/messages", json={"content": "b"}).status_code == 202
    assert console.entered.wait(5)
    assert http.post(f"/v1/sessions/{first}/warm").status_code == 202
    service.sessions[first].runtime._await_warm(None)  # it has decided before the slot frees
    console.gate.set()
    _wait_idle(service, second)
    assert [r["max_tokens"] == 1 for r in console.requests] == [True, False, False]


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


def test_a_post_right_after_done_is_never_refused(tmp_path: Path) -> None:
    http, service, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    for n in range(30):
        posted = http.post(f"/v1/sessions/{sid}/messages", json={"content": f"m{n}"})
        assert posted.status_code == 202, posted.json()
        assert _events(http, sid)[-1][1]["type"] == "done"
        # The slot is free once "done" is visible, not a moment later.
        assert service.busy is None
        assert http.get(f"/v1/sessions/{sid}").json()["turn"]["running"] is False


def test_event_readers_wait_on_the_loop_not_on_threads() -> None:
    import asyncio

    from xllama_remote.daemon.turnlog import TurnLog

    turn = TurnLog("e", 1)

    async def main() -> list[int]:
        readers = [asyncio.create_task(turn.next(0, 10)) for _ in range(100)]
        await asyncio.sleep(0.05)
        threads = threading.active_count()
        threading.Thread(target=lambda: turn.add({"type": "text", "text": "x"})).start()
        results = await asyncio.wait_for(asyncio.gather(*readers), 5)
        assert threading.active_count() <= threads + 1
        return [len(events) for events, _ in results]

    assert asyncio.run(main()) == [1] * 100


def test_shutdown_wakes_event_streams_at_once(tmp_path: Path) -> None:
    import asyncio

    stop = threading.Event()
    http, service, _, _ = _setup(tmp_path, Console(lambda _r: _slow_stream(stop)))
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "go"})
    turn = service.log_of(sid)
    assert turn is not None

    async def wait_quiet() -> float:
        start = time.monotonic()
        index = len(turn.events) + 1000  # nothing will reach it: only a wake helps
        await turn.next(index, 10)
        return time.monotonic() - start

    async def main() -> float:
        reader = asyncio.create_task(wait_quiet())
        await asyncio.sleep(0.05)
        await asyncio.to_thread(service.begin_shutdown)
        return await reader

    assert asyncio.run(main()) < 2
    stop.set()
    _wait_idle(service, sid)
    assert service.closing
    refused = http.post(f"/v1/sessions/{sid}/messages", json={"content": "more"})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "shutting_down"


def test_unknown_or_invalid_ids_are_404_in_json(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    for method, path in (
        ("GET", "/v1/sessions/a..b"),
        ("POST", "/v1/sessions/a..b/messages"),
        ("POST", "/v1/sessions/nope/cancel"),
        ("POST", "/v1/sessions/nope/close"),
        ("DELETE", "/v1/sessions/a..b"),
    ):
        reply = http.request(method, path, json={"content": "x"})
        assert reply.status_code == 404, (method, path, reply.text)
        assert reply.json()["error"]["code"] == "not_found"


def test_a_config_error_while_opening_is_a_json_error(tmp_path: Path) -> None:
    from xllama_remote.api.errors import ConfigError

    def broken(_session: Session) -> None:
        raise ConfigError("No model to use: pass -m ID.")

    http, service, _, _ = _setup(tmp_path, Console(), on_open_runtime=broken)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    assert reply.status_code == 500
    assert reply.json()["error"] == {
        "code": "config_error",
        "message": "No model to use: pass -m ID.",
    }
    assert service.sessions == {} and service.busy is None


def test_a_session_deleted_while_it_opens_is_not_left_open(tmp_path: Path) -> None:
    closed: list[str] = []

    def delete_meanwhile(session: Session) -> None:
        session.path.unlink()  # what DELETE does while the MCP servers start
        closed.append(session.id)

    http, service, _, published = _setup(tmp_path, Console(), on_open_runtime=delete_meanwhile)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    reply = http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    assert reply.status_code == 404
    assert service.sessions == {} and published == [] and closed == [sid]


def test_trust_and_the_folder_are_checked_again_on_every_turn(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    trust = {"ok": True}
    http, service, _, _ = _setup(tmp_path, Console(), trusted=lambda _p: trust["ok"])
    sid = http.post("/v1/sessions", json={"tools": "read", "cwd": str(work)}).json()["id"]
    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "a"}).status_code == 202
    _events(http, sid)
    _wait_idle(service, sid)
    trust["ok"] = False  # `xlr untrust`, or the folder removed from the config
    untrusted = http.post(f"/v1/sessions/{sid}/messages", json={"content": "b"})
    assert untrusted.status_code == 409 and untrusted.json()["error"]["code"] == "untrusted_cwd"
    trust["ok"] = True
    work.rename(tmp_path / "moved")
    (tmp_path / "elsewhere").mkdir()
    work.symlink_to(tmp_path / "elsewhere")  # the stored folder now points elsewhere
    moved = http.post(f"/v1/sessions/{sid}/messages", json={"content": "c"})
    assert moved.status_code == 409 and moved.json()["error"]["code"] == "cwd_moved"


def test_a_session_changed_on_disk_is_reopened_by_the_next_message(tmp_path: Path) -> None:
    http, service, store, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "one"})
    _events(http, sid)
    _wait_idle(service, sid)
    store.load(sid).extend([{"role": "user", "content": "from the REPL"}])  # another writer
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "two"})
    last = _events(http, sid)[-1][1]
    assert last["type"] == "error" and last["code"] == "session_changed"
    _wait_idle(service, sid)
    assert sid not in service.sessions
    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "three"}).status_code == 202
    assert _events(http, sid)[-1][1]["type"] == "done"
    contents = [m.get("content") for m in store.load(sid).messages]
    assert "from the REPL" in contents and contents[-1] == "hello"


def test_close_forgets_the_open_session_but_keeps_the_file(tmp_path: Path) -> None:
    http, service, store, published = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    http.post(f"/v1/sessions/{sid}/messages", json={"content": "x"})
    _events(http, sid)
    _wait_idle(service, sid)
    assert http.post(f"/v1/sessions/{sid}/close").status_code == 204
    assert sid not in service.sessions and published[-1] == []
    assert store.load(sid).messages  # still saved


def test_a_body_without_a_length_is_still_capped(tmp_path: Path) -> None:
    http, _, _, _ = _setup(tmp_path, Console())
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]

    def chunks() -> Iterator[bytes]:
        for _ in range(20):
            yield b"x" * 100_000

    reply = http.post(f"/v1/sessions/{sid}/messages", content=chunks())
    assert reply.status_code == 400 and "limited" in reply.json()["error"]["message"]


def test_dead_cli_cannot_authorize_a_new_folder_access(tmp_path: Path) -> None:
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from xllama_remote.daemon import folder_grant

    # Use the same isolated config root as the parent. Exit without unwinding
    # the context manager, leaving its database behind as a crashed CLI would.
    script = """
import os, sys
from pathlib import Path
from xllama_remote.daemon import auth, folder_grant
root = Path(sys.argv[1])
auth.default_path = lambda: root / "daemon-token"
with folder_grant.hold("client", "sid", root):
    print("ready", flush=True)
    sys.stdin.readline()
    os._exit(0)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as cli:
        assert cli.stdout is not None and cli.stdin is not None
        assert cli.stdout.readline().strip() == "ready"
        try:
            assert folder_grant.active("client", "sid", tmp_path)
        finally:
            cli.stdin.close()
            cli.wait(timeout=5)
    with ThreadPoolExecutor(max_workers=4) as readers:
        checks = [readers.submit(folder_grant.active, "client", "sid", tmp_path) for _ in range(12)]
    assert not any(check.result() for check in checks)


def test_a_refused_update_does_not_keep_the_session(tmp_path: Path) -> None:
    """A PATCH refused as session_busy or turn_running gives the lease it took
    back, so another client is not locked out for the reconnect grace."""
    from xllama_remote.daemon.service import Conflict

    console = Console()
    console.gate = threading.Event()
    http, service, _, _ = _setup(tmp_path, console)
    sid = http.post("/v1/sessions", json={"tools": "none"}).json()["id"]
    service.leases.pop(sid, None)  # nobody controls it: the grace ran out

    service._updating.add(sid)
    with pytest.raises(Conflict, match="being updated"):
        service.update(sid, "phone", {"language": "it"})
    service._updating.discard(sid)
    assert sid not in service.leases

    assert http.post(f"/v1/sessions/{sid}/messages", json={"content": "a"}).status_code == 202
    assert console.entered.wait(5)
    service.leases.pop(sid, None)  # the turn goes on with its client gone
    with pytest.raises(Conflict, match="turn is running"):
        service.update(sid, "phone", {"language": "it"})
    assert sid not in service.leases
    console.gate.set()
    _wait_idle(service, sid)
    service.update(sid, "laptop", {"language": "it"})  # another client can take it


def test_listing_sessions_reads_the_files_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every session file is read: on the loop it would stall all SSE streams."""
    http, service, _, _ = _setup(tmp_path, Console())
    on_loop: list[bool] = []
    real = service.list_sessions

    def spy() -> list[dict[str, Any]]:
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real()

    monkeypatch.setattr(service, "list_sessions", spy)
    assert http.get("/v1/sessions").status_code == 200
    assert on_loop == [False]

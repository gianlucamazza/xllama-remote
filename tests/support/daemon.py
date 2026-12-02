"""A daemon service on a fake console, and helpers to drive its turns and approvals."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")
from starlette.testclient import TestClient

from tests.conftest import BASE_URL
from tests.support.sse import _chunk, _sse
from tests.support.token import token_file
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.wire import CatalogItem, ModelInfo
from xllama_remote.daemon import app as app_mod
from xllama_remote.daemon.service import Service
from xllama_remote.harness import model_choice
from xllama_remote.harness.agent import Agent
from xllama_remote.harness.hooks import HookSpec
from xllama_remote.harness.permissions import Permissions
from xllama_remote.harness.runtime import ConversationState, SessionRuntime
from xllama_remote.harness.sandbox import SandboxMode
from xllama_remote.harness.sessions import Session, SessionStore
from xllama_remote.harness.tools import get_tools

PORT = 8434
TOKEN = "t" * 43
Handler = Callable[[httpx.Request], httpx.Response]


def _reply(text: str) -> httpx.Response:
    return _sse(_chunk({"content": text}, finish="stop"), "data: [DONE]\n\n")


class Console:
    """A scripted console; ``gate`` holds a reply until the test releases it.
    ``peak``: the most requests it had in flight at once (the console allows 1)."""

    def __init__(self, handler: Handler | None = None) -> None:
        self.handler = handler or (lambda _r: _reply("hello"))
        self.gate: threading.Event | None = None
        self.requests: list[dict[str, Any]] = []
        self.entered = threading.Event()
        self.inflight = 0
        self.peak = 0
        self._count = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._count:
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        try:
            self.requests.append(json.loads(request.content))
            self.entered.set()
            if self.gate is not None:
                self.gate.wait(5)
            return self.handler(request)
        finally:
            with self._count:
                self.inflight -= 1


def _setup(
    tmp_path: Path,
    console: Console,
    *,
    trusted: bool | Callable[[Path], bool] = True,
    on_open_runtime: Callable[[Session], None] | None = None,
    models: Sequence[ModelInfo] | None = None,
    hooks: list[HookSpec] | None = None,
    backend_kind: str = "openai",
    downloadable: Sequence[CatalogItem] | None = None,
    sandbox_mode: SandboxMode = "auto",
) -> tuple[TestClient, Service, SessionStore, list[list[str]]]:
    """``models``: what the backend lists, wired as ``xlr daemon start`` does
    (the runtimes' switch checks and ``GET /v1/models``); None lists nothing.
    ``downloadable``: the console's ``/api/catalog`` (None: it has none).
    ``sandbox_mode``: ``[agent] sandbox`` for the agents and the state."""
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
                permissions=Permissions(cwd or tmp_path, sandbox=sandbox_mode),
                model=s.model,
                hooks=hooks,
            )

        state = ConversationState(model="m", tools=session.tools or "none", cwd=cwd)
        runtime = SessionRuntime(client, state, session=session, agent_factory=factory)
        if models is not None:
            runtime.list_models = lambda: list(models)
        runtime.list_catalog = lambda: downloadable
        runtime.backend_kind = backend_kind
        runtime.sandbox_mode = lambda: sandbox_mode
        return runtime, lambda: closed.append(session.id)

    published: list[list[str]] = []
    check = trusted if callable(trusted) else (lambda _p: trusted)
    service = Service(
        store,
        open_runtime,
        trusted=check,
        on_open=published.append,
        model_choices=(
            None
            if models is None
            else lambda: model_choice.choices(list(models), backend_kind, downloadable)
        ),
    )
    client.compute_gate = service.gate.hold  # as `xlr daemon start` wires it
    asgi = app_mod.build(
        token=token_file(TOKEN),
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


def _slow_stream(stop: threading.Event) -> httpx.Response:
    def body() -> Iterator[bytes]:
        yield _chunk({"content": "partial"}).encode()
        while not stop.wait(0.02):  # a long prefill: keepalives only
            yield b": keepalive\n\n"
        yield _chunk({"content": "late"}, finish="stop").encode() + b"data: [DONE]\n\n"

    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())


def _propose(name: str, args: dict[str, Any]) -> httpx.Response:
    call = {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    return _sse(_chunk({"tool_calls": [call]}, finish="tool_calls"), "data: [DONE]\n\n")


def _write_then_answer() -> Console:
    replies = iter([_propose("write_file", {"path": "x.txt", "content": "yes"}), _reply("ok")])
    return Console(lambda _r: next(replies))


def _wait_pending(service: Service, sid: str) -> str:
    for _ in range(500):
        current = service.sessions.get(sid)
        if current is not None and current.pending is not None:
            return current.pending.id
        time.sleep(0.01)
    raise AssertionError("no approval was asked")


def _session(http: Any, work: Path) -> str:
    return str(http.post("/v1/sessions", json={"tools": "edit", "cwd": str(work)}).json()["id"])


class Reader:
    """An event stream held open on a thread, as a connected client does."""

    def __init__(self, http: Any, sid: str, **headers: str) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.thread = threading.Thread(target=self._read, args=(http, sid, headers), daemon=True)
        self.thread.start()

    def _read(self, http: Any, sid: str, headers: dict[str, str]) -> None:
        self.events = _events(http, sid, **headers)

    def join(self) -> list[tuple[str, dict[str, Any]]]:
        self.thread.join(10)
        assert not self.thread.is_alive()
        return self.events

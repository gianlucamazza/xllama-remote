# SPDX-License-Identifier: MIT
"""A long-lived daemon keeps a bounded number of finished turns, and stops in
one timeout however many turns ignore their cancel."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from xllama_remote.daemon import service as service_mod  # noqa: E402
from xllama_remote.daemon.service import OpenSession, Service  # noqa: E402
from xllama_remote.daemon.turnlog import TurnLog  # noqa: E402
from xllama_remote.harness.sessions import SessionStore  # noqa: E402


def _service(tmp_path: Path) -> Service:
    def no_runtime(_session: Any) -> Any:
        raise AssertionError("not opened in these tests")

    return Service(SessionStore(tmp_path / "sessions"), no_runtime, lambda _p: True)


def _open(service: Service, sid: str, **kw: Any) -> OpenSession:
    current = OpenSession(sid, runtime=None, close=lambda: None, **kw)  # type: ignore[arg-type]
    service.sessions[sid] = current
    return current


def test_only_the_most_recent_last_turns_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_mod, "LAST_LOGS", 3)
    service = _service(tmp_path)
    for i in range(5):
        current = _open(service, f"s{i}", log=TurnLog("e", i))
        with service._lock:
            service._forget(current, publish=False)
    assert list(service.last_logs) == ["s2", "s3", "s4"]
    again = _open(service, "s2", log=TurnLog("e", 9))  # closed again: now the newest
    with service._lock:
        service._forget(again, publish=False)
    assert list(service.last_logs) == ["s3", "s4", "s2"]
    assert service.last_logs["s2"].prefix == "e.9"


def test_shutdown_waits_one_timeout_for_all_stuck_turns(tmp_path: Path) -> None:
    service = _service(tmp_path)
    release = threading.Event()
    for i in range(4):
        worker = threading.Thread(target=release.wait, args=(30,), daemon=True)
        worker.start()
        _open(service, f"s{i}", worker=worker, running=True)
    started = time.monotonic()
    service.shutdown(timeout=0.5)
    elapsed = time.monotonic() - started
    release.set()
    assert elapsed < 1.5  # was 4 × 0.5 s
    assert set(service.sessions) == {"s0", "s1", "s2", "s3"}  # still running: kept open

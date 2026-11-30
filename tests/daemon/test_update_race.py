# SPDX-License-Identifier: MIT
"""While an update rewrites a session's header, nothing else may hold it."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from tests.daemon.test_sessions import Console, _setup
from xllama_remote.daemon import codes
from xllama_remote.daemon.service import Conflict
from xllama_remote.harness.sessions import Session


def test_clear_waits_out_an_update_that_rewrites_the_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _client, service, _store, _closed = _setup(tmp_path, Console())
    sid = service.create(model="m", tools="read", cwd=str(tmp_path))["id"]
    service.clear(sid, "me")  # open it, as a client would
    rewriting, release = threading.Event(), threading.Event()
    original = Session.set_header

    def slow_header(self: Session, **kw: Any) -> bool:
        rewriting.set()
        release.wait(5)
        return original(self, **kw)

    monkeypatch.setattr(Session, "set_header", slow_header)
    updater = threading.Thread(target=lambda: service.update(sid, "me", {"mode": "accept-edits"}))
    updater.start()
    assert rewriting.wait(5)
    try:
        with pytest.raises(Conflict) as refused:
            service.clear(sid, "me")
        assert refused.value.code == codes.SESSION_BUSY
    finally:
        release.set()
        updater.join(5)
    assert service.clear(sid, "me")  # once the update is done, it works again

# SPDX-License-Identifier: MIT
"""Every error the daemon answers is JSON in the API's shape, also Starlette's
own (no such route, wrong method) and a bug in a handler."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("starlette", reason="the [daemon] extra")

from starlette.testclient import TestClient

from tests.support.daemon import TOKEN, Console, _setup
from xllama_remote.daemon import codes


def _error(response: object) -> tuple[int, str]:
    body = response.json()
    return response.status_code, body["error"]["code"]


def test_unknown_routes_and_methods_answer_json(tmp_path: Path) -> None:
    http, _service, _store, _published = _setup(tmp_path, Console())
    assert _error(http.get("/v1/nothing-here")) == (404, codes.NOT_FOUND)
    assert _error(http.delete("/health")) == (405, codes.METHOD_NOT_ALLOWED)


def test_a_bug_in_a_handler_answers_json_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http, service, _store, _published = _setup(tmp_path, Console())

    def broken() -> list[str]:
        raise KeyError("model")

    monkeypatch.setattr(service, "list_sessions", broken)
    safe = TestClient(
        http.app,
        base_url=str(http.base_url),
        headers=dict(http.headers),
        raise_server_exceptions=False,
    )
    response = safe.get("/v1/sessions")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == codes.INTERNAL_ERROR
    assert TOKEN not in response.text

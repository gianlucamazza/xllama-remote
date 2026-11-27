# SPDX-License-Identifier: MIT
"""The fake xllama listens on loopback: never reach it through a proxy the
developer's environment sets (the client honours HTTP(S)_PROXY)."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _loopback_without_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

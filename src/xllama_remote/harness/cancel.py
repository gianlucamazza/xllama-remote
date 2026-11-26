# SPDX-License-Identifier: MIT
"""Cooperative cancellation of a turn running on another thread.

A turn checks its :class:`CancelToken` between agent steps, before each tool
call, and on every line a streamed reply sends (xllama sends an SSE keepalive
every few seconds even during a prefill). So a cancel takes effect at the next
byte from the server. A non-streamed request is not interrupted; it is
checked when it returns. Nothing of a cancelled turn is saved."""

from __future__ import annotations

import threading

from xllama_remote.api.errors import XlrError


class TurnCancelled(XlrError):
    def __init__(self) -> None:
        super().__init__("The turn was cancelled.")


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise TurnCancelled()

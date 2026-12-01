# SPDX-License-Identifier: MIT
"""The ``code`` of every error the daemon's API answers with, in one place.

The service raises them (``daemon/service.py``, ``daemon/app.py``), the
terminal client branches on them (``daemon/remote.py``) and the web client
does too (``static/app.js``, by value: keep the strings stable)."""

from __future__ import annotations

BAD_REQUEST = "bad_request"
NOT_FOUND = "not_found"
BUSY = "busy"  # the console is held and its queue is full (or queue_wait_s = 0)
QUEUE_TIMEOUT = "queue_timeout"  # a new turn waited queue_wait_s for the console
NOT_COMPACTED = "not_compacted"
SHUTTING_DOWN = "shutting_down"
TURN_RUNNING = "turn_running"
SESSION_BUSY = "session_busy"  # an update is rewriting the session
SESSION_CLOSED = "session_closed"
SESSION_CHANGED = "session_changed"  # another process wrote the session file
NO_TURN = "no_turn"
APPROVAL_RESOLVED = "approval_resolved"
DUPLICATE_HEADER = "duplicate_header"
FORBIDDEN_HOST = "forbidden_host"
CONFIG_ERROR = "config_error"
METHOD_NOT_ALLOWED = "method_not_allowed"
INTERNAL_ERROR = "internal_error"  # a bug in the daemon; the traceback is in its log
BACKEND_ERROR = "backend_error"  # the console answered with an error
CONTROLLER_ATTACHED = "controller_attached"  # another client controls the session

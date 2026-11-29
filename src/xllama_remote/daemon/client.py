# SPDX-License-Identifier: MIT
"""A client of the local daemon's API (the CLI side of auto-attach, #43).

It finds the daemon through its state file and reads the bearer token from
the ``0600`` file the state file names. Every request carries this
process's random ``X-Xlr-Client`` id, so the daemon treats the CLI as one
controller (ADR 0001)."""

from __future__ import annotations

import json
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from xllama_remote.api.errors import XlrError
from xllama_remote.daemon import auth
from xllama_remote.daemon import state as state_mod


class DaemonError(XlrError):
    """An error the daemon answered with (``{"error": {"code", "message"}}``)."""

    def __init__(self, status: int, code: str, message: str, fields: dict[str, Any]) -> None:
        super().__init__(message)
        self.status, self.code, self.fields = status, code, fields


class DaemonClient:
    session_folder_grants = True

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        client_id: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url
        self.client_id = client_id or f"cli-{secrets.token_hex(6)}"
        self._http = httpx.Client(
            base_url=base_url,
            headers={"authorization": f"Bearer {token}", "x-xlr-client": self.client_id},
            # read=None: an event stream is quiet while a person decides.
            timeout=httpx.Timeout(30.0, read=None),
            transport=transport,
            trust_env=False,  # loopback: never through a proxy
        )

    @classmethod
    def over(cls, http: httpx.Client, base_url: str = "") -> DaemonClient:
        """Over an existing HTTP client that already carries the token and a
        client id (tests drive an in-process daemon this way)."""
        self = cls.__new__(cls)
        self.base_url = base_url or str(http.base_url)
        self.client_id = http.headers.get("x-xlr-client", "")
        self._http = http
        return self

    @classmethod
    def discover(cls, directory: Path | None = None) -> DaemonClient | None:
        """The running daemon, or None when none holds its lock."""
        running = state_mod.read(directory)
        if running is None:
            return None
        try:
            token = auth.read(Path(running.token_path))
        except OSError as exc:  # gone or unreadable while the daemon runs
            raise XlrError(f"Cannot read the daemon token {running.token_path}: {exc}") from exc
        client = cls(running.url, token)
        client.session_folder_grants = running.session_folder_grants
        return client

    def close(self) -> None:
        self._http.close()

    # -- requests -------------------------------------------------------------

    def _call(self, method: str, path: str, body: object | None = None) -> Any:
        try:
            response = self._http.request(method, path, json=body)
        except httpx.HTTPError as exc:
            raise XlrError(f"The local daemon did not answer: {exc}") from exc
        if response.status_code == 204:
            return None
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.is_error:
            error = data.get("error") if isinstance(data, dict) else None
            error = error if isinstance(error, dict) else {}
            message = str(error.get("message") or f"daemon answered {response.status_code}")
            extra = {k: v for k, v in error.items() if k not in ("code", "message")}
            raise DaemonError(response.status_code, str(error.get("code", "")), message, extra)
        return data

    def create(
        self, *, model: str | None, tools: str, cwd: str | None, mode: str = "default"
    ) -> dict[str, Any]:
        body = {"model": model, "tools": tools, "cwd": cwd, "mode": mode}
        return dict(self._call("POST", "/v1/sessions", body))

    def get(self, session_id: str) -> dict[str, Any]:
        return dict(self._call("GET", f"/v1/sessions/{session_id}"))

    def state(self, session_id: str) -> dict[str, Any]:
        return dict(self._call("GET", f"/v1/sessions/{session_id}/state"))

    def update(self, session_id: str, **changes: Any) -> dict[str, Any]:
        return dict(self._call("PATCH", f"/v1/sessions/{session_id}", changes))

    def post(self, session_id: str, content: str, **limits: int | float) -> int:
        """Start a turn; ``limits`` (max_steps, max_tokens, temperature) are its own."""
        body: dict[str, Any] = {"content": content, **limits}
        reply = self._call("POST", f"/v1/sessions/{session_id}/messages", body)
        return int(reply["turn"])

    def answer(
        self, session_id: str, approval_id: str, allow: bool, reason: str | None = None
    ) -> None:
        body: dict[str, Any] = {"allow": allow}
        if reason:
            body["reason"] = reason
        self._call("POST", f"/v1/sessions/{session_id}/approvals/{approval_id}", body)

    def warm(self, session_id: str) -> None:
        self._call("POST", f"/v1/sessions/{session_id}/warm")

    def cancel(self, session_id: str) -> None:
        self._call("POST", f"/v1/sessions/{session_id}/cancel")

    def clear(self, session_id: str) -> dict[str, Any]:
        return dict(self._call("POST", f"/v1/sessions/{session_id}/clear"))

    def compact(self, session_id: str, *, trim: bool) -> dict[str, Any]:
        return dict(self._call("POST", f"/v1/sessions/{session_id}/compact", {"trim": trim}))

    def delete(self, session_id: str) -> None:
        self._call("DELETE", f"/v1/sessions/{session_id}")

    def close_session(self, session_id: str) -> None:
        """Let the daemon stop the session's MCP servers; the file stays."""
        self._call("POST", f"/v1/sessions/{session_id}/close")

    def events(
        self, session_id: str, last_event_id: str | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """The current turn's events as ``(id, event)``, until the turn ends."""
        headers = {"last-event-id": last_event_id} if last_event_id else {}
        try:
            with self._http.stream(
                "GET", f"/v1/sessions/{session_id}/events", headers=headers
            ) as response:
                if response.is_error:
                    response.read()
                    try:
                        error = response.json().get("error") or {}
                    except ValueError:
                        error = {}
                    raise DaemonError(
                        response.status_code,
                        str(error.get("code", "")),
                        str(error.get("message") or f"daemon answered {response.status_code}"),
                        {},
                    )
                event_id = ""
                for line in response.iter_lines():
                    if line.startswith("id: "):
                        event_id = line[4:]
                    elif line.startswith("data: "):
                        yield event_id, json.loads(line[6:])
        except httpx.HTTPError as exc:
            raise StreamLost(str(exc)) from exc


class StreamLost(XlrError):
    """The event stream broke off; reconnecting with Last-Event-ID resumes it."""

# SPDX-License-Identifier: MIT
"""User-facing errors for the xllama LAN API.

Every error carries an ``exit_code`` so the CLI maps failures to stable,
scriptable process exit statuses (see ``docs/ARCHITECTURE.md``).
"""

from __future__ import annotations

from typing import Any

import httpx

UNREACHABLE_HINT = (
    "Cannot reach the xllama LAN API. Keep xllama in the foreground on the "
    "console and enable Settings → LAN API. The listener is opt-in, default "
    "off, and not a background service. Run `xlr doctor` for a step-by-step check."
)

BUSY_HINT = (
    "The console is busy (HTTP 503). Another LAN request, chat turn, image "
    "generation, or training job is using the single inference slot. Retry "
    "when it finishes."
)

MODEL_MISSING_HINT = "That model is not on this console. Run `xlr model ls` to list servable ids."

ENDPOINT_MISSING_HINT = (
    "The console does not serve this endpoint (HTTP 404). Check that the base URL "
    "ends in /v1 (e.g. http://<console-ip>:11434/v1) and that xllama is recent enough."
)

STREAM_CLOSED_WITHOUT_DONE = (
    "The SSE stream closed without data: [DONE]. The console may have dropped "
    "the connection before the reply finished (did the app leave the foreground?)."
)

REDIRECT_REFUSED = (
    "The LAN API returned a redirect. xlr does not follow redirects, so a prompt "
    "is never sent to another host."
)

EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 3
EXIT_BUSY = 4
EXIT_TRUNCATED = 5


class XlrError(Exception):
    """Base error raised by the xlr client and CLI."""

    exit_code: int = EXIT_ERROR


class ConfigError(XlrError):
    """Base URL or profile is missing or invalid."""

    exit_code = EXIT_USAGE


class ApiUnreachableError(XlrError):
    """Connection failed: the app is not in the foreground, or the API is off."""

    exit_code = EXIT_UNREACHABLE


class ApiBusyError(XlrError):
    """HTTP 503 ``busy``: the process-wide inference slot is occupied."""

    exit_code = EXIT_BUSY


class ModelNotFoundError(XlrError):
    """HTTP 404: the requested model is not servable on the console."""


class EndpointNotFoundError(XlrError):
    """HTTP 404 on the route itself: wrong base URL or an older server."""


class ApiError(XlrError):
    """Any other HTTP or stream error from the LAN API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.param = param


class ContextLengthError(ApiError):
    """HTTP 400 ``context_length_exceeded``; ``param`` is ``tools``, ``messages`` or None."""


class ContextBudgetError(ContextLengthError):
    """The prompt leaves less room than the reply needs, found before sending.

    A ``ContextLengthError`` the client raises itself, so the same recovery
    (fewer tools, then compaction) runs as for the server's own; when nothing
    is left to drop, it reaches the user with how much is missing."""

    def __init__(self, *, prompt: int, n_ctx: int, needed: int, param: str = "messages") -> None:
        room = n_ctx - prompt
        hint = (
            "Offer fewer tools (-t read or -t none), use /compact,"
            " or use a model with more context."
            if param == "tools"
            else "Use /compact or /clear, ask for less, or use a model with more context."
        )
        super().__init__(
            f"The conversation needs ~{prompt} of the model's {n_ctx} tokens, leaving {room}"
            f" for a reply that needs {needed}. {hint}",
            status_code=None,
            code="context_length_exceeded",
            param=param,
        )
        self.prompt, self.n_ctx, self.needed = prompt, n_ctx, needed


class StreamTruncatedError(XlrError):
    """The SSE stream ended without ``data: [DONE]``; ``partial`` holds what arrived."""

    exit_code = EXIT_TRUNCATED

    def __init__(self, partial: str = "") -> None:
        super().__init__(STREAM_CLOSED_WITHOUT_DONE)
        self.partial = partial


def _error_fields(payload: object) -> tuple[str, str | None, str | None]:
    if isinstance(payload, dict):
        message = payload.get("message")
        code = payload.get("code")
        param = payload.get("param")
        text = str(message) if message else "request failed"
        code_s = code if isinstance(code, str) and code else None
        param_s = param if isinstance(param, str) and param else None
        return text, code_s, param_s
    if isinstance(payload, str) and payload:
        return payload, None, None
    return "request failed", None, None


TRANSCRIPTION_TIMEOUT = (
    "The transcription ran past the console's time budget and was ended; "
    "try again, or a shorter clip."
)


def map_error_payload(payload: object, *, status_code: int | None = None) -> XlrError:
    """Map an OpenAI- or Ollama-style ``error`` value (and HTTP status) to an XlrError."""
    message, code, param = _error_fields(payload)
    lowered = message.strip().lower()
    if code == "transcription_timeout":  # a 503 that waiting would not fix
        return ApiError(TRANSCRIPTION_TIMEOUT, status_code=status_code, code=code)
    if lowered == "busy" or (status_code == 503 and lowered != "server stopped"):
        return ApiBusyError(BUSY_HINT)
    if status_code == 429:
        return ApiBusyError(f"Rate limited by the backend (HTTP 429): {message}")
    if "is not on this console" in lowered:
        detail = message if MODEL_MISSING_HINT in message else f"{message}\n{MODEL_MISSING_HINT}"
        return ModelNotFoundError(detail)
    if status_code == 404 and lowered in ("no such endpoint", "request failed", "http 404"):
        return EndpointNotFoundError(f"{message}\n{ENDPOINT_MISSING_HINT}")
    if status_code == 404 and "catalogue" in lowered:
        return ModelNotFoundError(f"{message}. Catalogue ids: `xlr model show ID`, `xlr model ls`.")
    if code == "context_length_exceeded" or lowered.startswith("prompt too long"):
        return ContextLengthError(message, status_code=status_code, code=code, param=param)
    return ApiError(message, status_code=status_code, code=code, param=param)


def map_response_error(response: httpx.Response) -> XlrError:
    """Map a failed HTTP response to an XlrError."""
    payload: Any
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip() or f"HTTP {response.status_code}"
        return map_error_payload(text, status_code=response.status_code)
    payload = body["error"] if isinstance(body, dict) and "error" in body else body
    return map_error_payload(payload, status_code=response.status_code)


def map_httpx_error(exc: BaseException) -> XlrError:
    """Map transport failures; connect failures become ApiUnreachableError."""
    if isinstance(exc, XlrError):
        return exc
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
        return ApiUnreachableError(UNREACHABLE_HINT)
    if isinstance(exc, httpx.TimeoutException):
        return ApiError(
            "The request timed out waiting for the backend. A long prompt on a slow model "
            "can stay silent longer than the limit: raise it with XLR_TIMEOUT or timeout_s "
            "in config.toml (seconds, default 300)."
        )
    return ApiError(str(exc) or exc.__class__.__name__)

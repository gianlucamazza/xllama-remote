"""User-facing errors for the xllama LAN API."""

from __future__ import annotations

from typing import Any

import httpx

UNREACHABLE_HINT = (
    "Cannot reach the xllama LAN API. Keep xllama in the foreground on the "
    "console and enable Settings → LAN API. The listener is opt-in, default "
    "off, and not a background service."
)

BUSY_HINT = (
    "The console is busy (HTTP 503). Another LAN request, chat turn, image "
    "generation, or training job is using the single inference slot. Retry "
    "when it finishes."
)

MODEL_MISSING_HINT = "That model is not on this console. Run `xlr models` to list servable ids."

STREAM_CLOSED_WITHOUT_DONE = (
    "The SSE stream closed without data: [DONE]. The console may have dropped "
    "the connection before the reply finished."
)

REDIRECT_REFUSED = (
    "The LAN API returned a redirect. xlr does not follow redirects, so a prompt "
    "is never sent to another host."
)


class XlrError(Exception):
    """Base error raised by the xlr client and CLI."""


class ConfigError(XlrError):
    """Base URL is missing or invalid."""


class ApiUnreachableError(XlrError):
    """Connection failed: the app is not in the foreground, or the API is off."""


class ApiBusyError(XlrError):
    """HTTP 503: the process-wide inference slot is occupied."""


class ModelNotFoundError(XlrError):
    """HTTP 404: the requested model is not servable on the console."""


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


def _error_fields(payload: object) -> tuple[str, str | None, str | None]:
    if isinstance(payload, dict):
        message = payload.get("message")
        code = payload.get("code")
        param = payload.get("param")
        text = str(message) if message else "request failed"
        code_s = str(code) if isinstance(code, str) and code else None
        param_s = str(param) if isinstance(param, str) and param else None
        return text, code_s, param_s
    if isinstance(payload, str) and payload:
        return payload, None, None
    return "request failed", None, None


def map_error_payload(payload: object, *, status_code: int | None = None) -> XlrError:
    """Map an OpenAI-style `error` object (and optional HTTP status) to an XlrError."""
    message, code, param = _error_fields(payload)
    lowered = message.strip().lower()
    if status_code == 503 or lowered == "busy":
        return ApiBusyError(BUSY_HINT)
    if status_code == 404 or "is not on this console" in lowered:
        detail = message if message != "request failed" else MODEL_MISSING_HINT
        if "xlr models" not in detail:
            detail = f"{detail}\n{MODEL_MISSING_HINT}"
        return ModelNotFoundError(detail)
    return ApiError(message, status_code=status_code, code=code, param=param)


def map_response_error(response: httpx.Response) -> XlrError:
    """Map a failed HTTP response to an XlrError."""
    payload: Any
    try:
        body = response.json()
    except ValueError:
        text = response.text.strip() or f"HTTP {response.status_code}"
        return map_error_payload(text, status_code=response.status_code)
    if isinstance(body, dict) and "error" in body:
        payload = body["error"]
    else:
        payload = body
    return map_error_payload(payload, status_code=response.status_code)


def map_httpx_error(exc: BaseException) -> XlrError:
    """Map transport failures to ApiUnreachableError when the console cannot be reached."""
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
        return ApiUnreachableError(UNREACHABLE_HINT)
    if isinstance(exc, XlrError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ApiError("The request timed out waiting for the console.")
    return ApiError(str(exc) or exc.__class__.__name__)

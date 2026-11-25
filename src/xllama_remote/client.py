"""Typed HTTP client for the xllama OpenAI-compatible LAN API (`/v1`)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self

import httpx

from xllama_remote import __version__
from xllama_remote.errors import (
    REDIRECT_REFUSED,
    ApiError,
    XlrError,
    map_httpx_error,
    map_response_error,
)
from xllama_remote.sse import delta_content, iter_sse_data, message_content, parse_json_object


@dataclass(frozen=True)
class ModelInfo:
    """One entry from `GET /v1/models`.

    xllama adds a non-standard `active` field only on the currently loaded
    model. Absent `active` means the model is servable but not resident.
    """

    id: str
    object: str = "model"
    owned_by: str | None = None
    created: int | None = None
    active: bool = False


@dataclass(frozen=True)
class ChatResult:
    """Assistant text from a chat completion (streamed or not)."""

    content: str
    model: str | None = None
    finish_reason: str | None = None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def parse_model(entry: dict[str, Any]) -> ModelInfo:
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id:
        msg = "model entry is missing an id"
        raise ValueError(msg)
    owned_by = entry.get("owned_by")
    obj = entry.get("object")
    return ModelInfo(
        id=model_id,
        object=obj if isinstance(obj, str) else "model",
        owned_by=owned_by if isinstance(owned_by, str) else None,
        created=_as_int(entry.get("created")),
        active=entry.get("active") is True,
    )


class XllamaClient:
    """Synchronous httpx client for xllama's LAN API.

    `base_url` is the OpenAI-compatible root, typically
    `http://<console-ip>:11434/v1`. Paths are relative so `/v1` is preserved.
    There is no authentication header: the API is unauthenticated HTTP.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout or httpx.Timeout(300.0, connect=5.0, write=30.0, pool=5.0),
            headers={"user-agent": f"xlr/{__version__}"},
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc
        _reject_redirect(response)
        if response.is_error:
            raise map_response_error(response)
        return response

    def list_models(self) -> list[ModelInfo]:
        """GET /v1/models — every servable on-device model."""
        response = self._request("GET", "models")
        try:
            body = response.json()
        except ValueError as exc:
            raise map_response_error(response) from exc
        if not isinstance(body, dict):
            raise ApiError("GET /v1/models did not return a JSON object.")
        data = body.get("data") or []
        if not isinstance(data, list):
            raise ApiError("GET /v1/models is missing a data array.")
        models: list[ModelInfo] = []
        for entry in data:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]:
                models.append(parse_model(entry))
        return models

    def chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        system: str | None = None,
        stream: bool = False,
    ) -> ChatResult:
        """POST /v1/chat/completions. Collect streamed deltas into one result."""
        if stream:
            pieces: list[str] = []
            last_model: str | None = None
            last_finish: str | None = None
            for event in self.iter_chat(
                prompt,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
            ):
                pieces.append(event.content)
                last_model = event.model or last_model
                last_finish = event.finish_reason or last_finish
            return ChatResult("".join(pieces), model=last_model, finish_reason=last_finish)

        payload = self._chat_body(
            prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            stream=False,
        )
        response = self._request("POST", "chat/completions", json=payload)
        body = parse_json_object(response.text)
        return ChatResult(
            message_content(body),
            model=body.get("model") if isinstance(body.get("model"), str) else None,
            finish_reason=_finish_reason(body),
        )

    def iter_chat(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_tokens: int = 512,
        temperature: float | None = None,
        system: str | None = None,
    ) -> Iterator[ChatResult]:
        """Yield text pieces from a streamed completion.

        Parser selection keys off Content-Type, matching xllama 1.7.0.0 vs
        1.8.0.0 streamed tool-proposal behaviour: `text/event-stream` is SSE
        `chat.completion.chunk` frames until `data: [DONE]`; a JSON body is
        treated as a single `chat.completion`.
        """
        payload = self._chat_body(
            prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            stream=True,
        )
        try:
            with self._client.stream("POST", "chat/completions", json=payload) as response:
                _reject_redirect(response)
                if response.is_error:
                    # Read the body so JSON error mapping can see it.
                    response.read()
                    raise map_response_error(response)
                yield from self._iter_stream_body(response)
        except XlrError:
            raise
        except httpx.HTTPError as exc:
            raise map_httpx_error(exc) from exc

    def _iter_stream_body(self, response: httpx.Response) -> Iterator[ChatResult]:
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type == "text/event-stream":
            yield from self._iter_sse(response)
            return
        # xllama 1.7.0.0 returned one JSON completion for streamed tool proposals.
        body = parse_json_object(response.read().decode("utf-8"))
        text = message_content(body)
        if text:
            yield ChatResult(
                text,
                model=body.get("model") if isinstance(body.get("model"), str) else None,
                finish_reason=_finish_reason(body),
            )

    def _iter_sse(self, response: httpx.Response) -> Iterator[ChatResult]:
        for data in iter_sse_data(response.iter_lines()):
            payload = parse_json_object(data)
            text = delta_content(payload)
            choices = payload.get("choices") or []
            finish = None
            if choices and isinstance(choices[0], dict):
                raw_finish = choices[0].get("finish_reason")
                finish = raw_finish if isinstance(raw_finish, str) else None
            model = payload.get("model") if isinstance(payload.get("model"), str) else None
            if text or finish:
                yield ChatResult(text, model=model, finish_reason=finish)

    def _chat_body(
        self,
        prompt: str,
        *,
        model: str | None,
        max_tokens: int,
        temperature: float | None,
        system: str | None,
        stream: bool,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if model:
            body["model"] = model
        if temperature is not None:
            body["temperature"] = temperature
        return body


def _reject_redirect(response: httpx.Response) -> None:
    if response.is_redirect:
        raise ApiError(REDIRECT_REFUSED)


def _finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    raw = choices[0].get("finish_reason")
    return raw if isinstance(raw, str) else None

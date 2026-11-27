# SPDX-License-Identifier: MIT
"""Sampling settings and which of them a server takes (ADR 0002, decision 5)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from tests.conftest import BASE_URL
from xllama_remote.api.client import XllamaClient
from xllama_remote.api.sampling import STANDARD, Sampling, accepted_from_health

CHAT_URL = f"{BASE_URL}/chat/completions"
HEALTH_URL = "http://xbox.invalid:11434/health"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
CARD = Sampling(temperature=0.2, top_k=80, repetition_penalty=1.05)
XLLAMA_609 = ["temperature", "top_p", "top_k", "repetition_penalty", "seed"]


def _sent(route: respx.Route) -> list[dict[str, Any]]:
    return [json.loads(call.request.content) for call in route.calls]


def test_split_keeps_only_set_and_accepted_fields() -> None:
    sent, dropped = CARD.split(STANDARD)
    assert sent == {"temperature": 0.2}
    assert dropped == {"top_k": 80, "repetition_penalty": 1.05}
    assert Sampling().values() == {}


def test_health_list_is_read_only_when_well_formed() -> None:
    assert accepted_from_health({"sampling": XLLAMA_609}) == frozenset(XLLAMA_609)
    assert accepted_from_health({"status": "ok"}) is None  # an xllama before #609
    assert accepted_from_health({"sampling": "top_k"}) is None
    assert accepted_from_health({"sampling": [1, 2]}) is None


@respx.mock
def test_xllama_that_lists_them_gets_top_k_and_repetition_penalty() -> None:
    health = respx.get(HEALTH_URL).mock(
        return_value=httpx.Response(200, json={"status": "ok", "sampling": XLLAMA_609})
    )
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=REPLY))
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        client.complete([{"role": "user", "content": "hi"}], sampling=CARD, seed=3)
        client.complete([{"role": "user", "content": "again"}], sampling=CARD)
    first = _sent(chat)[0]
    assert (first["temperature"], first["top_k"], first["repetition_penalty"]) == (0.2, 80, 1.05)
    assert first["seed"] == 3
    assert health.call_count == 1  # read once, kept for the client's life


@respx.mock
def test_older_xllama_gets_only_the_openai_fields() -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json={"status": "ok"}))
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=REPLY))
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        client.complete([{"role": "user", "content": "hi"}], sampling=CARD)
    body = _sent(chat)[0]
    assert body["temperature"] == 0.2 and "top_k" not in body and "repetition_penalty" not in body


@respx.mock
def test_unreadable_health_falls_back_to_the_openai_fields() -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(404, text="not found"))
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=REPLY))
    with XllamaClient(BASE_URL, negotiate_sampling=True) as client:
        client.complete([{"role": "user", "content": "hi"}], sampling=CARD)
    assert "top_k" not in _sent(chat)[0]


@respx.mock
def test_other_backends_are_never_asked_and_never_sent_extra_fields() -> None:
    health = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json={"sampling": []}))
    chat = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=REPLY))
    with XllamaClient(BASE_URL) as client:  # an OpenAI-compatible backend
        client.complete([{"role": "user", "content": "hi"}], sampling=CARD)
    assert health.call_count == 0  # its /health, if any, is not this contract
    assert set(_sent(chat)[0]) >= {"temperature"} and "top_k" not in _sent(chat)[0]


@respx.mock
def test_a_known_health_body_is_not_fetched_again() -> None:
    health = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json={}))
    with XllamaClient(
        BASE_URL, negotiate_sampling=True, server_info={"sampling": ["top_k"]}
    ) as client:
        assert client.sampling_fields() == frozenset({"top_k"})
    assert health.call_count == 0


def test_profile_overrides_are_checked_and_become_one_sampling_value() -> None:
    from xllama_remote.api.errors import ConfigError
    from xllama_remote.harness import models

    prof = models.resolve(
        "m", backend="openai", overrides={"top_k": 40, "repetition_penalty": 1.1}, database={}
    )
    assert prof.sampling == Sampling(top_k=40, repetition_penalty=1.1)
    assert prof.sources["top_k"] == "override"
    for bad in ({"top_k": 1.5}, {"top_k": -1}, {"repetition_penalty": 3}, {"top_p": 2}):
        with pytest.raises(ConfigError):
            models.resolve("m", backend="openai", overrides=bad, database={})


@respx.mock
def test_model_show_says_which_sampling_values_the_backend_ignores(
    runner: Any, configured_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xllama_remote.api import config as cfgmod
    from xllama_remote.cli import app

    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json={"service": "xllama"}))
    respx.get(f"{BASE_URL}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lfm25-350m", "active": True}]})
    )
    monkeypatch.setattr(cfgmod, "model_overrides", lambda _id: {"top_k": 50})
    shown = json.loads(runner.invoke(app, ["model", "show", "lfm25-350m", "--json"]).stdout)
    assert shown["top_k"] == 50 and shown["sources"]["top_k"] == "override"
    assert shown["sampling_ignored"] == ["top_k"]  # an xllama before #609 does not list it


V111_ENTRY = {
    "id": "lfm25-1.2b-instruct",
    "kind": "gguf",
    "sampling": {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.05,
        "source": {
            "temperature": "model",
            "top_p": "default",
            "top_k": "model",
            "repetition_penalty": "model",
        },
    },
}


def _client(health: dict[str, Any]) -> XllamaClient:
    return XllamaClient(BASE_URL, negotiate_sampling=True, server_info=health)


def test_a_console_that_applies_model_sampling_gets_only_overrides() -> None:
    from xllama_remote.harness import models

    health = {"capabilities": {"model_sampling": True}, "sampling": XLLAMA_609}
    with _client(health) as client:
        prof = models.resolve(
            "lfm25-1.2b-instruct",
            backend="xllama",
            client=client,
            entry=V111_ENTRY,
            overrides={"top_k": 20},
        )
    assert prof.server_sampling
    # Shown as the server reports them, with where each value comes from.
    assert (prof.temperature, prof.top_p, prof.top_k, prof.repetition_penalty) == (
        0.1,
        0.9,
        20,
        1.05,
    )
    assert prof.sources["temperature"] == "backend (model)"
    assert prof.sources["top_p"] == "backend (default)"
    assert prof.sources["top_k"] == "override"
    # Sent: the user's override only; the server fills the rest from its manifest.
    assert prof.sampling == Sampling(top_k=20)


def test_a_1_10_console_keeps_the_catalogue_fallback() -> None:
    from xllama_remote.harness import models

    with _client({"service": "xllama", "sampling": XLLAMA_609}) as client:  # no model_sampling
        prof = models.resolve(
            "lfm25-1.2b-instruct",
            backend="xllama",
            client=client,
            entry={"id": "lfm25-1.2b-instruct"},
            overrides={},
        )
    assert not prof.server_sampling
    assert prof.sampling == Sampling(temperature=0.1) and prof.sources["temperature"] == "xllama"


@respx.mock
def test_other_backends_never_read_health_for_model_sampling() -> None:
    from xllama_remote.harness import models

    health = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200, json={}))
    with XllamaClient(BASE_URL) as client:
        prof = models.resolve(
            "some-model",
            backend="openai",
            client=client,
            entry={"id": "some-model"},
            overrides={"top_k": 5},
            database={},
        )
    assert not prof.server_sampling and prof.sampling == Sampling(top_k=5)
    assert health.call_count == 0


def test_explicit_overrides_are_sent_on_every_backend() -> None:
    from xllama_remote.harness import models

    health = {"capabilities": {"model_sampling": True}, "sampling": XLLAMA_609}
    with _client(health) as client:
        prof = models.resolve(
            "lfm25-1.2b-instruct",
            backend="xllama",
            client=client,
            entry=V111_ENTRY,
            overrides={},
        )
    assert prof.sampling == Sampling()  # the server applies its model values
    chosen = prof.with_overrides(temperature=0.3, top_k=20)
    assert chosen.sampling == Sampling(temperature=0.3, top_k=20)
    assert chosen.sources["temperature"] == chosen.sources["top_k"] == "override"
    assert chosen.sources["repetition_penalty"] == "backend (model)"  # untouched
    assert prof.sampling == Sampling()  # the original is not changed

    old = models.resolve("m", backend="openai", overrides={}, database={})
    assert old.with_overrides(temperature=0.3).sampling == Sampling(temperature=0.3)
    with pytest.raises(ValueError, match="not sampling fields: seed"):
        prof.with_overrides(seed=1)

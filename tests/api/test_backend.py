# SPDX-License-Identifier: MIT
"""Backend kinds, API keys, capabilities and rate limits."""

from __future__ import annotations

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.api.backend import UnsupportedError, require, supports
from xllama_remote.api.client import RetryPolicy, XllamaClient
from xllama_remote.api.config import resolve
from xllama_remote.cli import app

ORIGIN = "http://xbox.invalid:11434"


def test_capabilities() -> None:
    assert supports("xllama", "pull") and not supports("openai", "pull")
    with pytest.raises(UnsupportedError, match="needs an xllama console") as exc:
        require("openai", "image", "xlr image")
    assert exc.value.exit_code == 2


def test_api_key_from_named_env(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from xllama_remote.api.config import save_profile

    path = tmp_path / "c.toml"
    save_profile(
        "cloud",
        "https://api.example.invalid/v1",
        backend="openai",
        api_key_env="MY_KEY",
        make_default=True,
        config_path=path,
    )
    cfg = resolve(config_path=path, environ={"MY_KEY": "sk-test"})
    assert (cfg.backend, cfg.api_key) == ("openai", "sk-test")
    assert "sk-test" not in repr(cfg)


@respx.mock
def test_bearer_header_and_429_retry_after() -> None:
    seen: list[str] = []
    replies = iter(
        [
            httpx.Response(
                429, headers={"retry-after": "2"}, json={"error": {"message": "slow down"}}
            ),
            httpx.Response(200, json={"data": [{"id": "m"}]}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization", ""))
        return next(replies)

    respx.get(f"{BASE_URL}/models").mock(side_effect=handler)
    slept: list[float] = []
    clock = iter(float(i) for i in range(100))
    policy = RetryPolicy(sleep=slept.append, clock=lambda: next(clock))
    with XllamaClient(BASE_URL, api_key="sk-x", retry=policy) as client:
        assert [m.id for m in client.list_models()] == ["m"]
    assert seen == ["Bearer sk-x", "Bearer sk-x"] and slept[0] >= 2.0


@respx.mock
def test_auto_backend_and_gated_commands(runner: CliRunner, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    monkeypatch.setenv("XLR_BACKEND", "auto")
    respx.get(f"{ORIGIN}/health").mock(return_value=httpx.Response(404, json={"error": "nope"}))
    r = runner.invoke(app, ["model", "pull", "lfm25-350m"])
    assert r.exit_code == 2 and "needs an xllama console" in cli_output(r)


def test_health_capabilities_from_xllama_572() -> None:
    from xllama_remote.api.backend import from_health

    body = {
        "status": "ok",
        "service": "xllama",
        "version": "1.8.1.1805",
        "api": 1,
        "capabilities": {
            "tools": True,
            "embeddings": True,
            "images": False,
            "pull": True,
            "preferences": True,
            "training_status": True,
            "reasoning_content": True,
        },
    }
    caps = from_health(body)
    assert caps is not None and {"pull", "train", "prefs", "embeddings"} <= caps
    assert "image" not in caps
    assert from_health({"status": "ok", "service": "xllama"}) is None  # older server


@respx.mock
def test_command_gated_by_reported_capability(runner: CliRunner, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("XLR_BASE_URL", BASE_URL)
    monkeypatch.setenv("XLR_BACKEND", "auto")
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(
            200, json={"status": "ok", "service": "xllama", "capabilities": {"images": False}}
        )
    )
    r = runner.invoke(app, ["image", "a cat"])
    assert r.exit_code == 2 and "does not report the 'image' capability" in " ".join(
        cli_output(r).split()
    )

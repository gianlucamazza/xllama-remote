"""The default model: saved by /model and `xlr model use`, read at the next start."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from tests.conftest import BASE_URL, cli_output
from xllama_remote.api.config import (
    load_file,
    resolve,
    save_default_model,
    save_profile,
    write_base_url,
)
from xllama_remote.api.errors import ConfigError
from xllama_remote.cli import app

ORIGIN = BASE_URL.removesuffix("/v1")
MODELS = [
    {"id": "lfm25-350m", "active": True},
    {"id": "gemma4-e2b"},
    {"id": "embed-small", "kind": "embedding", "role": "embedding"},
]


def _backend(models: list[dict[str, Any]] = MODELS) -> respx.Route:
    respx.get(f"{ORIGIN}/health").mock(
        return_value=httpx.Response(200, json={"status": "ok", "service": "xllama"})
    )
    respx.get(f"{BASE_URL}/models").mock(return_value=httpx.Response(200, json={"data": models}))
    reply = {
        "model": "x",
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    return respx.post(f"{BASE_URL}/chat/completions").mock(
        return_value=httpx.Response(200, json=reply)
    )


@pytest.fixture
def profile(isolated_config: Path) -> Path:
    save_profile("xbox", ORIGIN, model="lfm25-350m", make_default=True, config_path=isolated_config)
    return isolated_config


def test_saved_in_the_profile_or_at_the_top(isolated_config: Path) -> None:
    write_base_url(ORIGIN, config_path=isolated_config)
    save_default_model("gemma4-e2b", profile=None, config_path=isolated_config)
    assert resolve(config_path=isolated_config, environ={}).model == "gemma4-e2b"

    save_profile("xbox", ORIGIN, make_default=True, config_path=isolated_config)
    # A profile's URL never takes the top-level model.
    assert resolve(config_path=isolated_config, environ={}).model is None
    save_default_model("lfm25-350m", profile="xbox", config_path=isolated_config)
    data = load_file(isolated_config)
    assert data["profiles"]["xbox"]["model"] == "lfm25-350m"
    assert data["model"] == "gemma4-e2b" and data["profiles"]["xbox"]["base_url"]
    assert resolve(config_path=isolated_config, environ={}).model == "lfm25-350m"

    save_default_model(None, profile="xbox", config_path=isolated_config)
    assert "model" not in load_file(isolated_config)["profiles"]["xbox"]
    with pytest.raises(ConfigError, match="Unknown profile"):
        save_default_model("x", profile="nope", config_path=isolated_config)


@respx.mock
def test_repl_model_switch_becomes_the_default(runner: CliRunner, profile: Path) -> None:
    _backend()
    result = runner.invoke(app, ["-t", "none", "--no-save"], input="/model GEMMA4-E2B\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "default model for profile xbox: gemma4-e2b" in cli_output(result)
    assert load_file(profile)["profiles"]["xbox"]["model"] == "gemma4-e2b"

    again = runner.invoke(app, ["-t", "none", "--no-save"], input="/status\n/exit\n")
    assert again.exit_code == 0, cli_output(again)
    assert "Model: gemma4-e2b" in again.stdout
    # The same model again: nothing to save, nothing said.
    same = runner.invoke(app, ["-t", "none", "--no-save"], input="/model gemma4-e2b\n/exit\n")
    assert "default model for" not in cli_output(same)


@respx.mock
def test_m_flag_is_for_one_run(runner: CliRunner, profile: Path) -> None:
    _backend()
    result = runner.invoke(app, ["-t", "none", "--no-save", "-m", "gemma4-e2b"], input="/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert load_file(profile)["profiles"]["xbox"]["model"] == "lfm25-350m"


@respx.mock
def test_a_url_from_the_environment_keeps_no_default(
    runner: CliRunner, configured_env: str, isolated_config: Path
) -> None:
    _backend()
    result = runner.invoke(app, ["-t", "none", "--no-save"], input="/model gemma4-e2b\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "default model for" not in cli_output(result)
    assert not isolated_config.exists()

    use = runner.invoke(app, ["model", "use", "gemma4-e2b"])
    assert use.exit_code != 0 and "XLR_BASE_URL" in cli_output(use)


@respx.mock
def test_model_use_checks_saves_shows_and_clears(runner: CliRunner, profile: Path) -> None:
    _backend()
    shown = runner.invoke(app, ["model", "use"])
    assert shown.exit_code == 0 and "default model: lfm25-350m" in shown.stdout

    saved = runner.invoke(app, ["model", "use", "Gemma4-E2B"])
    assert saved.exit_code == 0, cli_output(saved)
    assert "default model for profile xbox: gemma4-e2b" in saved.stdout
    assert load_file(profile)["profiles"]["xbox"]["model"] == "gemma4-e2b"
    listed = runner.invoke(app, ["model", "ls"])
    assert any(
        line.startswith("gemma4-e2b") and "default" in line for line in listed.stdout.splitlines()
    )

    for refused, why in (("embed-small", "not a chat model"), ("gemma4-e2", "did you mean")):
        bad = runner.invoke(app, ["model", "use", refused])
        assert bad.exit_code != 0 and why in cli_output(bad)
    assert load_file(profile)["profiles"]["xbox"]["model"] == "gemma4-e2b"

    both = runner.invoke(app, ["model", "use", "x", "--unset"])
    assert both.exit_code != 0
    cleared = runner.invoke(app, ["model", "use", "--unset"])
    assert cleared.exit_code == 0 and "no default model for profile xbox" in cleared.stdout
    assert "model" not in load_file(profile)["profiles"]["xbox"]


@respx.mock
def test_xlr_model_env_overrides_and_is_said(
    runner: CliRunner, profile: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _backend()
    monkeypatch.setenv("XLR_MODEL", "lfm25-350m")
    saved = runner.invoke(app, ["model", "use", "gemma4-e2b"])
    assert saved.exit_code == 0, cli_output(saved)
    assert "XLR_MODEL=lfm25-350m overrides it while set" in " ".join(saved.stdout.split())


@respx.mock
def test_a_saved_default_that_is_gone_falls_back(runner: CliRunner, profile: Path) -> None:
    _backend()
    save_default_model("gone-model", profile="xbox", config_path=profile)
    result = runner.invoke(app, ["-t", "none", "--no-save"], input="/status\n/exit\n")
    assert result.exit_code == 0, cli_output(result)
    assert "the default model: gone-model is not on this console" in cli_output(result)
    assert "Model: lfm25-350m" in result.stdout


@respx.mock
def test_a_refused_xlr_model_is_still_an_error(
    runner: CliRunner, profile: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _backend()
    monkeypatch.setenv("XLR_MODEL", "gone-model")
    result = runner.invoke(app, ["-t", "none", "--no-save"], input="/exit\n")
    assert result.exit_code != 0 and "gone-model is not on this console" in cli_output(result)
